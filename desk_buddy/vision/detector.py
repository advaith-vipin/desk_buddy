"""Continuous object detection on the shared camera feed.

Detection uses :class:`desk_buddy.vision.object_detector.ObjectDetector`
(DEIMv2 DINOv3-S, COCO) on the shared :class:`CameraService` frame cache.  It
never calls Ollama, so the conversation model and camera detection cannot block
each other.

The loop keeps one model lease for as long as continuous detection is running.
When it stops, the lease is released and the model manager unloads DEIMv2
(unless another task, such as an LLM search, is still using it).

Boxes are smoothed over time: detections are matched to short-lived tracks
(IoU + label), track positions use exponential smoothing, and a box lingers
briefly when a single pass misses it.  The result is steady boxes instead of
the flicker a raw per-frame detector produces.

Every call is wrapped in try/except, so a missing model, bad frame or
out-of-memory condition can never crash the app or the voice loop.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from desk_buddy.camera_service import camera_service
from desk_buddy.models.manager import MODEL_DEIMV2, get_model_manager
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.vision.object_detector import MODEL_DISPLAY_NAME, ObjectDetector


def _iou(a: list, b: list) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _format_counts(detections: list[dict]) -> list[str]:
    """Turn raw boxes into short readouts like ``2 people``, ``bus``."""
    counts: dict[str, int] = {}
    for det in detections:
        label = str(det.get("label") or "").strip()
        if label:
            counts[label] = counts.get(label, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    _PLURALS = {"person": "people", "bus": "buses"}

    def _fmt(label: str, n: int) -> str:
        if n <= 1:
            return label
        plural = _PLURALS.get(label)
        if plural:
            return f"{n} {plural}"
        return f"{n} {label}" if label.endswith("s") else f"{n} {label}s"

    parts = [_fmt(label, n) for label, n in ordered[:4]]
    if len(ordered) > 4:
        parts.append(f"(+{len(ordered) - 4} more)")
    return parts


class _BoxTrack:
    """A short-lived smoothed detection (one object over several frames)."""

    __slots__ = ("label", "box", "score", "last_seen")

    def __init__(self, det: dict, now: float):
        self.label = det["label"]
        self.box = list(det["box"])
        self.score = float(det["score"])
        self.last_seen = now

    def update(self, det: dict, now: float):
        # Exponential smoothing keeps boxes from jumping between passes.
        self.box = [0.55 * old + 0.45 * new
                    for old, new in zip(self.box, det["box"])]
        self.score = 0.5 * self.score + 0.5 * float(det["score"])
        self.last_seen = now


class VisionDetector:
    """Background thread that continuously identifies what the camera sees."""

    def __init__(
        self,
        svc=None,
        on_detection: Optional[Callable[[dict], None]] = None,
    ):
        self.svc = svc or camera_service()
        self.on_detection = on_detection
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_result: Optional[dict] = None
        # Created lazily so startup never pays the DEIMv2 import cost.
        self._object_detector: Optional[ObjectDetector] = None
        self._model_lease = None
        self._model_error = ""
        # Smoothed object tracks: boxes persist briefly across missed passes.
        self._tracks: list[_BoxTrack] = []
        self._track_ttl_sec = 1.5
        self._track_match_iou = 0.25
        self._last_pass_monotonic = 0.0
        self._fps = 0.0

    # ------------------------------------------------------------------ config --
    @property
    def camera_enabled(self) -> bool:
        return bool(config.get("vision", "enabled", True))

    @property
    def detection_enabled(self) -> bool:
        return bool(config.get("vision", "detection_enabled", True))

    @property
    def backend(self) -> str:
        return str(config.get("vision", "detector", "deimv2")).strip().lower()

    @property
    def interval_sec(self) -> float:
        try:
            return max(0.05, float(config.get(
                "vision", "detection_interval_sec", 0.5)))
        except (TypeError, ValueError):
            return 0.5

    # ------------------------------------------------------------------ start --
    def start(self):
        """Start the detection loop.

        Opens the shared camera (when vision is enabled), acquires the model
        lease and begins detecting frames in a daemon thread. Safe to call
        more than once.
        """
        if self._running:
            return
        if self.camera_enabled:
            self.svc.start()
        self._model_lease = None
        self._model_error = ""
        try:
            self._model_lease = get_model_manager().acquire(
                MODEL_DEIMV2, "continuous camera detection"
            )
        except Exception as exc:
            self._model_error = str(exc)
            logger.error("Continuous detection model unavailable: %s", exc)
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="vision-detect", daemon=True
        )
        self._thread.start()
        logger.info("VisionDetector started (model=%s, interval %.2fs)",
                    MODEL_DISPLAY_NAME, self.interval_sec)

    def _loop(self):
        while self._running:
            t0 = time.monotonic()
            if self.detection_enabled and self.svc.is_open:
                frame = self.svc.get_frame()
                if frame is not None:
                    self._detect_once(frame)
            elapsed = time.monotonic() - t0
            deadline = time.monotonic() + max(0.0, self.interval_sec - elapsed)
            while self._running and time.monotonic() < deadline:
                time.sleep(0.02)

    # ---------------------------------------------------------------- detect --
    def _detect_once(self, frame):
        """Run one detection pass; never raises out of this thread."""
        try:
            result = self._detect_fast(frame)
        except Exception as exc:
            logger.error("Vision detection failed: %s", exc)
            result = {
                "ok": False,
                "consensus": None,
                "confidence": "low",
                "detections": [],
                "answers": {},
                "detail": f"Detection error: {exc}",
                "model": MODEL_DISPLAY_NAME,
            }

        with self._lock:
            self._last_result = result
        if self.on_detection is not None:
            try:
                self.on_detection(result)
            except Exception as exc:
                logger.debug("Vision detection callback failed: %s", exc)

    def _box_detector(self) -> ObjectDetector:
        if self._object_detector is None:
            self._object_detector = ObjectDetector()
        return self._object_detector

    def _update_tracks(self, raw: list[dict], now: float) -> None:
        """Match fresh boxes to tracks (same label + overlapping) and smooth."""
        used: set[int] = set()
        for det in raw:
            best_index = None
            best_iou = 0.0
            for i, track in enumerate(self._tracks):
                if i in used or track.label != det["label"]:
                    continue
                overlap = _iou(track.box, det["box"])
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = i
            if best_index is not None and best_iou >= self._track_match_iou:
                self._tracks[best_index].update(det, now)
                used.add(best_index)
            else:
                self._tracks.append(_BoxTrack(det, now))
        # Drop tracks that stopped being seen (a removed object disappears
        # within ~1.5 s, but a single missed pass does not flicker the box).
        self._tracks = [
            t for t in self._tracks if now - t.last_seen <= self._track_ttl_sec
        ]

    def _publish_tracks(self) -> list[dict]:
        ordered = sorted(self._tracks, key=lambda t: t.score, reverse=True)
        return [
            {"label": t.label, "score": round(t.score, 3), "box": [round(v, 4) for v in t.box]}
            for t in ordered
        ]

    def _detect_fast(self, frame) -> dict:
        """DEIMv2 boxes + labels (no Ollama, so chat stays responsive)."""
        if self._model_lease is None:
            raise RuntimeError(
                self._model_error or "DEIMv2 object detection is unavailable"
            )
        detector = self._box_detector()
        raw = detector.detect(frame)
        now = time.monotonic()
        if self._last_pass_monotonic:
            delta = max(1e-6, now - self._last_pass_monotonic)
            instant = 1.0 / delta
            self._fps = instant if not self._fps else (0.8 * self._fps + 0.2 * instant)
        self._last_pass_monotonic = now
        self._update_tracks(raw, now)
        detections = self._publish_tracks()
        summary = _format_counts(detections)
        consensus = ", ".join(summary) if summary else None
        return {
            "ok": True,
            "consensus": consensus,
            "confidence": "high" if detections else "low",
            "detections": detections,
            "answers": {},
            "detail": f"{len(detections)} object(s) detected",
            "model": MODEL_DISPLAY_NAME,
            "inference_ms": round(detector.last_inference_ms, 1),
            "fps": round(self._fps, 1),
            "object_count": len(detections),
            "detection_enabled": True,
            "model_loaded": detector.is_loaded,
        }

    # ------------------------------------------------------------------ result --
    @property
    def last_result(self) -> Optional[dict]:
        with self._lock:
            return self._last_result

    @property
    def detections(self) -> list[dict]:
        """Latest boxes (normalized coords) for the preview overlay."""
        with self._lock:
            result = self._last_result or {}
            return list(result.get("detections") or [])

    def latest_description(self) -> Optional[str]:
        """Human-readable one-line description of the last detection."""
        result = self.last_result
        if not result or not result.get("ok"):
            return None
        return result.get("consensus")

    # ------------------------------------------------------------------- stop --
    def stop(self):
        self._running = False
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)
        if self._object_detector is not None:
            try:
                self._object_detector.close()
            except Exception:
                pass
            self._object_detector = None
        if self._model_lease is not None:
            try:
                self._model_lease.release()
            except Exception:
                pass
            self._model_lease = None
        self.svc.stop()
        logger.info("VisionDetector stopped")
