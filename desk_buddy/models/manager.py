"""Reference-counted, on-demand model loading for Desk Buddy.

The manager exists so the Pi never holds a model that no feature is using.
A feature requests a model and receives a :class:`ModelLease`::

    with get_model_manager().lease(MODEL_DEIMV2, "camera detection") as lease:
        value = lease.value

The first lease loads the model; further leases reuse it.  When the last lease
is released the manager calls the model's unloader, drops every reference and
runs the garbage collector.  Leases are counted, so a model can never be
unloaded in the middle of an active task.

Status snapshots are exposed for the UI: which models are loaded, why, how
many tasks hold them and the last load error.
"""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger

MODEL_DEIMV2 = "deimv2"
MODEL_YOLO26 = "yolo26n"
MODEL_GROUNDING_DINO = "grounding_dino"
MODEL_FACE = "face_recognition"
MODEL_LLM = "llm"

# When free system RAM falls below this (MB), the manager unloads idle models
# before allowing another heavy model to load.  0 disables the guard.
RAM_LOW_WATERMARK_MB = 500


def _free_ram_mb() -> float:
    """Free system RAM in MB (Linux /proc/meminfo; 0 when unavailable).

    Uses MemAvailable, which counts reclaimable caches, so it reflects RAM the
    system can actually hand to a new model without swapping.
    """
    try:
        with open("/proc/meminfo", "r") as handle:
            mem_available = None
            for line in handle:
                if line.startswith("MemAvailable:"):
                    mem_available = int(line.split()[1]) / 1024.0
                    break
            if mem_available is None:
                return 0.0
            return mem_available
    except Exception:
        return 0.0


def _rss_mb() -> float:
    """Process resident memory in MB (Linux /proc; 0 when unavailable)."""
    try:
        with open("/proc/self/status", "r") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded; callers must report this honestly."""


@dataclass
class ModelSpec:
    """Description and lifecycle hooks for one model."""

    name: str
    description: str
    loader: Callable[[], Any]
    unloader: Optional[Callable[[Any], None]] = None
    # After a failed load, wait this long before trying again automatically.
    retry_cooldown_sec: float = 30.0
    # Keep the model resident for this long after the last lease is released.
    # 0 unloads immediately.  A grace period is useful for the Ollama chat
    # model, where a cold reload costs 15-25 s on a Pi.
    idle_unload_sec: float = 0.0


@dataclass
class _ModelState:
    spec: ModelSpec
    value: Any = None
    refcount: int = 0
    reasons: Dict[str, int] = field(default_factory=dict)
    state: str = "unloaded"  # unloaded | loading | active | failed
    error: str = ""
    loaded_at: float = 0.0
    last_used_at: float = 0.0
    retry_after: float = 0.0
    memory_mb: float = 0.0

    # Serializes load/unload for this model only.
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Pending idle unload (only used when idle_unload_sec > 0).
    unload_timer: Optional[threading.Timer] = None

    def reason_summary(self) -> str:
        parts = [
            f"{reason} ({count})" if count > 1 else reason
            for reason, count in sorted(self.reasons.items())
            if count > 0
        ]
        return ", ".join(parts)


class ModelLease:
    """A counted claim on a loaded model.

    Always release a lease (or use it as a context manager).  Releasing is
    idempotent, so an error path can safely call it twice.
    """

    __slots__ = ("_manager", "_name", "_reason", "_released", "_value")

    def __init__(self, manager: "ModelManager", name: str, reason: str,
                 value: Any):
        self._manager = manager
        self._name = name
        self._reason = reason
        self._released = False
        self._value = value

    @property
    def name(self) -> str:
        return self._name

    @property
    def value(self) -> Any:
        return self._value

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._value = None
        self._manager._release(self._name, self._reason)

    def __enter__(self) -> "ModelLease":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()


class ModelManager:
    """Owns every heavy model and unloads it when idle."""

    def __init__(self):
        self._lock = threading.RLock()
        self._models: Dict[str, _ModelState] = {}
        # Serialises heavyweight loads (DEIMv2/face) so two models do not
        # fight for the same CPU cores and peak memory at startup.
        self._load_lock = threading.Lock()

    # -------------------------------------------------------------- registry
    def register(
        self,
        name: str,
        loader: Callable[[], Any],
        unloader: Optional[Callable[[Any], None]] = None,
        description: str = "",
        retry_cooldown_sec: float = 30.0,
        idle_unload_sec: float = 0.0,
    ) -> None:
        """Register (or replace) a model lifecycle."""
        with self._lock:
            existing = self._models.get(name)
            if existing is not None and existing.value is not None:
                logger.debug(
                    "Re-registering loaded model %s; keeping its current value",
                    name,
                )
                existing.spec = ModelSpec(
                    name=name,
                    description=description or existing.spec.description,
                    loader=loader,
                    unloader=unloader,
                    retry_cooldown_sec=retry_cooldown_sec,
                    idle_unload_sec=idle_unload_sec,
                )
                return
            self._models[name] = _ModelState(
                spec=ModelSpec(
                    name=name,
                    description=description or name,
                    loader=loader,
                    unloader=unloader,
                    retry_cooldown_sec=retry_cooldown_sec,
                    idle_unload_sec=idle_unload_sec,
                )
            )

    def is_registered(self, name: str) -> bool:
        with self._lock:
            return name in self._models

    # ----------------------------------------------------------------- lease
    def acquire(self, name: str, reason: str = "task") -> ModelLease:
        """Load ``name`` if needed and return a counted lease.

        Raises :class:`ModelLoadError` when the model cannot be loaded.  The
        lease is only returned after a successful load, so every caller gets
        the same loaded object.
        """
        with self._lock:
            state = self._models.get(name)
            if state is None:
                raise ModelLoadError(f"Model '{name}' is not registered.")

        with state.lock:
            # A failed load should not be retried on every camera frame.
            now = time.monotonic()
            if state.state == "failed" and now < state.retry_after:
                raise ModelLoadError(state.error or f"{name} failed to load.")

            state.refcount += 1
            state.reasons[reason] = state.reasons.get(reason, 0) + 1
            state.last_used_at = now
            # A new user cancels a pending idle unload.
            if state.unload_timer is not None:
                try:
                    state.unload_timer.cancel()
                except Exception:
                    pass
                state.unload_timer = None

            if state.value is not None:
                return ModelLease(self, name, reason, state.value)

            # Make room before loading a heavy model: unload idle models when
            # free RAM is low.  This never unloads a model in active use and
            # never unloads ``name`` itself.
            try:
                self.ensure_ram_for(name)
            except Exception as exc:
                logger.debug("RAM guard check for %s failed: %s", name, exc)

            state.state = "loading"
            state.error = ""
            logger.info("Loading model %s (%s)...", name, reason)
            started = time.monotonic()
            try:
                # Only one heavyweight model loads at a time. A model that is
                # already loaded never waits on this lock.
                with self._load_lock:
                    value = state.spec.loader()
            except Exception as exc:
                value = None
                state.error = str(exc) or exc.__class__.__name__
                logger.error("Model %s failed to load: %s", name, state.error)

            if value is None:
                state.refcount = max(0, state.refcount - 1)
                self._decrement_reason(state, reason)
                state.state = "failed"
                state.retry_after = (
                    time.monotonic() + state.spec.retry_cooldown_sec
                )
                if not state.error:
                    state.error = f"{name} is not available."
                raise ModelLoadError(state.error)

            state.value = value
            state.state = "active"
            state.loaded_at = time.monotonic()
            # Process-resident memory right after load.  This is process-wide
            # (shared libraries and the interpreter are not charged to any one
            # model), so it over-attributes shared state, but it honestly
            # reflects the RAM pressure a loaded model contributes.  Summing it
            # across models in memory_status() is therefore an approximate
            # upper bound, useful for the UI and the RAM guard.
            state.memory_mb = _rss_mb()
            state.retry_after = 0.0
            logger.info(
                "Model %s ready in %.1fs (%.0f MB process RSS)",
                name, time.monotonic() - started, state.memory_mb,
            )
            return ModelLease(self, name, reason, value)

    def lease(self, name: str, reason: str = "task") -> ModelLease:
        """Alias for :meth:`acquire` for readable ``with`` blocks."""
        return self.acquire(name, reason)

    def _decrement_reason(self, state: _ModelState, reason: str) -> None:
        count = state.reasons.get(reason, 0) - 1
        if count > 0:
            state.reasons[reason] = count
        else:
            state.reasons.pop(reason, None)

    def _release(self, name: str, reason: str) -> None:
        with self._lock:
            state = self._models.get(name)
        if state is None:
            return
        should_unload = False
        idle_sec = 0.0
        with state.lock:
            if state.refcount > 0:
                state.refcount -= 1
            self._decrement_reason(state, reason)
            if state.refcount == 0 and state.value is not None:
                idle_sec = float(state.spec.idle_unload_sec or 0.0)
                if idle_sec > 0:
                    if state.unload_timer is not None:
                        try:
                            state.unload_timer.cancel()
                        except Exception:
                            pass
                    timer = threading.Timer(
                        idle_sec, self._idle_unload, args=(name,)
                    )
                    timer.daemon = True
                    state.unload_timer = timer
                    timer.start()
                else:
                    should_unload = True
        if should_unload:
            self.unload(name)

    def _idle_unload(self, name: str) -> None:
        """Timer callback: unload only if nothing acquired the model again."""
        with self._lock:
            state = self._models.get(name)
        if state is None:
            return
        with state.lock:
            state.unload_timer = None
            if state.refcount > 0 or state.value is None:
                return
        self.unload(name)

    # ---------------------------------------------------------------- unload
    def unload(self, name: str, force: bool = False) -> bool:
        """Unload a model when no task is using it.

        ``force`` is for application shutdown only: it unloads even while a
        lease is active, so callers must ensure no inference is running.
        """
        with self._lock:
            state = self._models.get(name)
        if state is None:
            return False

        with state.lock:
            if state.refcount > 0 and not force:
                return False
            if state.unload_timer is not None:
                try:
                    state.unload_timer.cancel()
                except Exception:
                    pass
                state.unload_timer = None
            if state.value is None:
                state.state = "unloaded"
                state.refcount = 0 if force else state.refcount
                return False

            value = state.value
            state.value = None
            if force:
                state.refcount = 0
            state.reasons.clear()
            state.state = "unloaded"
            state.loaded_at = 0.0
            state.last_used_at = time.monotonic()
            unloader = state.spec.unloader

        try:
            if unloader is not None:
                unloader(value)
        except Exception as exc:
            logger.debug("Model %s unload hook failed: %s", name, exc)
        finally:
            # Drop our own local reference, then let Python release the tensors.
            del value
            gc.collect()
            # glibc keeps freed arenas mapped, so RSS can stay high after a
            # large torch model is released. Ask it to return free pages.
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
            logger.info("Unloaded model %s (%.0f MB process RSS)", name, _rss_mb())
        return True

    def unload_all(self, force: bool = True) -> None:
        """Unload every model (application shutdown)."""
        names = list(self._models)
        for name in names:
            try:
                self.unload(name, force=force)
            except Exception as exc:
                logger.debug("Could not unload %s: %s", name, exc)

    # ---------------------------------------------------------------- status
    def is_loaded(self, name: str) -> bool:
        with self._lock:
            state = self._models.get(name)
            return bool(state is not None and state.value is not None)

    def status(self) -> List[dict]:
        """Snapshot for the UI; never blocks on a model load."""
        with self._lock:
            states = list(self._models.values())
        result: List[dict] = []
        for state in states:
            result.append({
                "name": state.spec.name,
                "description": state.spec.description,
                "state": state.state,
                "loaded": state.value is not None,
                "leases": state.refcount,
                "reasons": state.reason_summary(),
                "error": state.error,
                "loaded_seconds": (
                    max(0.0, time.monotonic() - state.loaded_at)
                    if state.loaded_at else 0.0
                ),
            })
        result.sort(key=lambda item: item["name"])
        return result

    def status_text(self) -> str:
        """One short line per model, suitable for a GUI label."""
        lines = []
        for item in self.status():
            if item["state"] == "active":
                detail = item["reasons"] or "active"
                state = f"loaded ({item['leases']} task{'s' if item['leases'] != 1 else ''}: {detail})"
            elif item["state"] == "loading":
                state = "loading..."
            elif item["state"] == "failed":
                state = f"failed: {item['error'] or 'unknown error'}"
            else:
                state = "unloaded"
            mem = f", {item['memory_mb']:.0f} MB RSS" if item["loaded"] else ""
            lines.append(f"{item['description'] or item['name']}: {state}{mem}")
        return "\n".join(lines) if lines else "No AI models registered"

    def loaded_names(self) -> List[str]:
        with self._lock:
            return [name for name, state in self._models.items()
                    if state.value is not None]

    # ---------------------------------------------------------------- memory
    def model_memory_mb(self, name: str) -> float:
        """Approximate resident memory tracked for a loaded model.

        Recorded right after a successful load (process RSS).  It is a
        process-wide snapshot, not a precise per-model allocation, but it is
        good enough for the UI and the RAM guard.
        """
        with self._lock:
            state = self._models.get(name)
        if state is None:
            return 0.0
        return float(getattr(state, "memory_mb", 0.0) or 0.0)

    def memory_status(self) -> dict:
        """System + process memory snapshot for the UI and the RAM guard."""
        return {
            "free_ram_mb": round(_free_ram_mb(), 1),
            "process_rss_mb": round(_rss_mb(), 1),
            "loaded_models_mb": round(
                sum(self.model_memory_mb(name) for name in self.loaded_names()),
                1,
            ),
            "low_watermark_mb": float(RAM_LOW_WATERMARK_MB),
        }

    def ensure_ram_for(self, name: str) -> List[str]:
        """Free RAM before loading ``name`` by unloading idle models.

        When free system RAM is below the low watermark, unloads idle
        (refcount == 0) models — least recently used first — until RAM is back
        above the watermark or nothing idle remains.  Never unloads ``name``
        itself and never unloads a model that is actively processing a task.

        Returns the list of model names that were unloaded.
        """
        if RAM_LOW_WATERMARK_MB <= 0:
            return []
        unloaded: List[str] = []
        if _free_ram_mb() >= RAM_LOW_WATERMARK_MB:
            return unloaded
        # Idle, loadable models sorted by oldest last use first.
        candidates: List[tuple[str, float]] = []
        with self._lock:
            states = list(self._models.values())
        for state in states:
            if state.spec.name == name:
                continue
            with state.lock:
                if state.value is not None and state.refcount == 0:
                    candidates.append((state.spec.name, state.last_used_at))
        candidates.sort(key=lambda item: item[1])
        for candidate_name, _ in candidates:
            if _free_ram_mb() >= RAM_LOW_WATERMARK_MB:
                break
            try:
                if self.unload(candidate_name):
                    unloaded.append(candidate_name)
                    logger.info(
                        "RAM guard: unloaded idle model %s to free memory "
                        "(%.0f MB free)", candidate_name, _free_ram_mb()
                    )
            except Exception as exc:
                logger.debug("RAM guard could not unload %s: %s", candidate_name, exc)
        return unloaded

    # ---------------------------------------------------------------- status
    def is_loaded(self, name: str) -> bool:
        with self._lock:
            state = self._models.get(name)
            return bool(state is not None and state.value is not None)

    def status(self) -> List[dict]:
        """Snapshot for the UI; never blocks on a model load."""
        with self._lock:
            states = list(self._models.values())
        result: List[dict] = []
        for state in states:
            result.append({
                "name": state.spec.name,
                "description": state.spec.description,
                "state": state.state,
                "loaded": state.value is not None,
                "memory_mb": round(float(getattr(state, "memory_mb", 0.0) or 0.0), 1),
                "leases": state.refcount,
                "reasons": state.reason_summary(),
                "error": state.error,
                "loaded_seconds": (
                    max(0.0, time.monotonic() - state.loaded_at)
                    if state.loaded_at else 0.0
                ),
            })
        result.sort(key=lambda item: item["name"])
        return result

_MANAGER: Optional[ModelManager] = None
_MANAGER_LOCK = threading.Lock()


def _load_deimv2():
    from desk_buddy.vision.object_detector import load_deimv2_model

    return load_deimv2_model()


def _unload_deimv2(value) -> None:
    from desk_buddy.vision.object_detector import unload_deimv2_model

    unload_deimv2_model(value)


def _load_grounding_dino():
    from desk_buddy.vision.grounding_dino import load_grounding_dino_model

    return load_grounding_dino_model()


def _unload_grounding_dino(value) -> None:
    from desk_buddy.vision.grounding_dino import unload_grounding_dino_model

    unload_grounding_dino_model(value)


def _load_yolo26():
    from desk_buddy.vision.yolo_detector import load_yolo_model

    return load_yolo_model()


def _unload_yolo26(value) -> None:
    from desk_buddy.vision.yolo_detector import unload_yolo_model

    unload_yolo_model(value)


def _load_face():
    from desk_buddy.vision.face_recognition import _load_shared_model_and_detector

    if not _load_shared_model_and_detector():
        raise RuntimeError("InsightFace model could not be loaded")
    return True


def _unload_face(_value) -> None:
    from desk_buddy.vision.face_recognition import unload_shared_model

    unload_shared_model()


def _load_llm():
    """Mark the conversation LLM as in use without warming it.

    Ollama owns the weights in a separate process.  This loader only checks
    that a provider is configured; the actual model loads on the first request
    and is kept per :data:`desk_buddy.utils.config` settings.
    """
    from desk_buddy.llm.engine import get_llm

    llm = get_llm()
    if not getattr(llm.provider_manager, "providers", None):
        raise RuntimeError("No LLM provider is configured.")
    return llm


def _unload_llm(value) -> None:
    unload = getattr(value, "unload_local_models", None)
    if callable(unload):
        unload()


def _build_manager() -> ModelManager:
    manager = ModelManager()
    manager.register(
        MODEL_DEIMV2,
        _load_deimv2,
        _unload_deimv2,
        "DEIMv2 DINOv3-X object detection (COCO)",
        retry_cooldown_sec=30.0,
    )
    manager.register(
        MODEL_YOLO26,
        _load_yolo26,
        _unload_yolo26,
        "YOLO26n object detection (COCO, primary)",
        retry_cooldown_sec=30.0,
    )
    manager.register(
        MODEL_GROUNDING_DINO,
        _load_grounding_dino,
        _unload_grounding_dino,
        "Grounding DINO open-vocabulary detection (on demand)",
        retry_cooldown_sec=60.0,
    )
    manager.register(
        MODEL_FACE,
        _load_face,
        _unload_face,
        "InsightFace face recognition",
        retry_cooldown_sec=30.0,
    )
    try:
        llm_idle = float(config.get("llm", "idle_unload_sec", 300))
    except (TypeError, ValueError):
        llm_idle = 300.0
    manager.register(
        MODEL_LLM,
        _load_llm,
        _unload_llm,
        "Conversation LLM (Ollama)",
        retry_cooldown_sec=10.0,
        idle_unload_sec=max(0.0, llm_idle),
    )
    return manager


def get_model_manager() -> ModelManager:
    """Return the process-wide model manager."""
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = _build_manager()
    return _MANAGER
