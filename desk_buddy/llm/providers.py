"""Multi-provider configuration, health tracking and automatic failover.

Providers are ordered by an explicit priority list.  Each provider has a
health state (available / rate limited / quota exhausted / error / disabled)
with a cooldown.  The engine asks this manager for the next available provider
instead of hard-coding one endpoint, which is what makes automatic switching
possible.

API keys are resolved from environment variables first, then from a local
``data/ai_provider_keys.json`` file written with mode 0600 by the settings
panel.  Keys are never included in status snapshots, logs or error strings.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from desk_buddy.utils.config import PROJECT_ROOT, config, resolve_path
from desk_buddy.utils.logging import logger

PROVIDER_OVERRIDES_PATH = PROJECT_ROOT / "data" / "ai_providers.json"
PROVIDER_KEYS_PATH = PROJECT_ROOT / "data" / "ai_provider_keys.json"

_QUOTA_MARKERS = (
    "insufficient_quota",
    "quota",
    "out of credits",
    "credit balance",
    "credits",
    "billing",
    "payment required",
    "exceeded your current quota",
    "usage limit",
    "limit reached",
    "daily limit",
    "free tier",
    "no remaining",
)
_RATE_MARKERS = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "requests per",
    "temporarily throttled",
    "slow down",
)
_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "overloaded",
    "try again",
    "network",
)
_UNSUPPORTED_TOOL_MARKERS = (
    "tool",
    "function calling",
    "function_call",
    "tools are not supported",
    "does not support tools",
    "unsupported parameter",
)

# Model-name markers for multimodal (image input) chat models.  Used only as
# a heuristic default; providers can override ``supports_images`` explicitly
# in config.yaml or the Providers tab.  Sending an image to a text-only model
# would make the request fail, so the default is deliberately conservative.
_IMAGE_MODEL_MARKERS = (
    "vision", "-vl", "vl:", "llava", "bakllava", "moondream", "minicpm-v",
    "internvl", "idefics", "cogvlm", "glm-4v", "smolvlm", "pixtral",
    "gemma3", "gemma-3", "qwen2-vl", "qwen2.5-vl", "qwen25-vl",
    "qwen3-vl", "qwen35-vl", "qwen3.5-vl", "phi-3-vision",
    "phi-4-multimodal", "gpt-4o", "gpt-4.1", "gpt-5", "o3", "o4",
    "claude-3", "claude-4", "claude-sonnet", "claude-opus", "gemini",
    "llama-3.2-11b-vision", "llama-3.2-90b-vision",
)


def model_supports_images(model: Optional[str]) -> bool:
    """Best-effort check whether a model accepts image input."""
    if not model:
        return False
    name = str(model).strip().lower()
    # Gemma 3 is multimodal except for the 1B text-only variant.
    if "gemma3:1b" in name or "gemma-3-1b" in name:
        return False
    # Drop Ollama tags/quantisation suffixes (``:4b``, ``:latest``).
    base = name.split(":", 1)[0]
    return any(marker in name or marker in base
               for marker in _IMAGE_MODEL_MARKERS)


class ProviderRequestError(Exception):
    """A provider failure with enough detail to decide whether to switch."""

    def __init__(
        self,
        message: str,
        kind: str = "error",
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after

    def safe_message(self) -> str:
        return str(self)


def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(1.0, float(value))
    except (TypeError, ValueError):
        return None


def classify_http_error(
    status_code: int,
    body: str = "",
    retry_after: Optional[str] = None,
) -> ProviderRequestError:
    """Map an HTTP failure to a switch decision.

    * 402 / quota wording -> quota_exhausted (switch and disable for a while)
    * 429 -> rate_limited (switch; short cooldown)
    * 5xx / connection wording -> transient (retry with backoff, then switch)
    * 400/404/422 -> request_error (do NOT switch; the request itself is bad)
    * 401/403 -> auth_error (switch away from this provider)
    """
    text = f"{status_code} {body}".lower()
    retry = _retry_after_seconds(retry_after)

    if status_code == 402 or any(marker in text for marker in _QUOTA_MARKERS):
        return ProviderRequestError(
            "The provider reported that its quota or credits are exhausted.",
            kind="quota_exhausted",
            status_code=status_code,
            retry_after=retry,
        )
    if status_code == 429 or any(marker in text for marker in _RATE_MARKERS):
        return ProviderRequestError(
            "The provider is rate limiting requests.",
            kind="rate_limited",
            status_code=status_code,
            retry_after=retry,
        )
    if status_code in (401, 403):
        return ProviderRequestError(
            "The provider rejected the API key or access is forbidden.",
            kind="auth_error",
            status_code=status_code,
        )
    if status_code >= 500 or any(marker in text for marker in _TRANSIENT_MARKERS):
        return ProviderRequestError(
            "The provider had a temporary outage or network problem.",
            kind="transient",
            status_code=status_code,
            retry_after=retry,
        )
    if status_code in (400, 404, 405, 409, 422):
        if any(marker in text for marker in _UNSUPPORTED_TOOL_MARKERS):
            return ProviderRequestError(
                "This provider does not support the required tool calling feature.",
                kind="unsupported_feature",
                status_code=status_code,
            )
        return ProviderRequestError(
            "The provider rejected the request as invalid.",
            kind="request_error",
            status_code=status_code,
        )
    return ProviderRequestError(
        "The provider returned an unexpected error.",
        kind="error",
        status_code=status_code,
    )


def classify_exception(exc: BaseException) -> ProviderRequestError:
    if isinstance(exc, ProviderRequestError):
        return exc
    if isinstance(exc, urllib.error.HTTPError):
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        return classify_http_error(
            int(getattr(exc, "code", 0) or 0),
            body,
            exc.headers.get("Retry-After") if exc.headers else None,
        )
    if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError, OSError)):
        return ProviderRequestError(
            "The provider could not be reached (network or timeout).",
            kind="transient",
        )
    text = str(exc).lower()
    if any(marker in text for marker in _TRANSIENT_MARKERS):
        return ProviderRequestError(
            "The provider had a temporary outage or network problem.",
            kind="transient",
        )
    if any(marker in text for marker in _QUOTA_MARKERS):
        return ProviderRequestError(
            "The provider reported that its quota or credits are exhausted.",
            kind="quota_exhausted",
        )
    if any(marker in text for marker in _RATE_MARKERS):
        return ProviderRequestError(
            "The provider is rate limiting requests.",
            kind="rate_limited",
        )
    return ProviderRequestError(
        "The provider returned an unexpected error.",
        kind="error",
    )


@dataclass
class Provider:
    id: str
    name: str
    type: str = "openai_compatible"  # openai_compatible | ollama
    base_url: str = ""
    api_key_env: str = ""
    models: List[str] = field(default_factory=list)
    model: str = ""
    enabled: bool = True
    priority: int = 100
    supports_tools: bool = True
    supports_images: Optional[bool] = None
    api_key: str = field(default="", repr=False)
    status: str = "available"
    status_reason: str = ""
    disabled_until: float = 0.0
    failure_count: int = 0
    last_error: str = ""
    last_switch_reason: str = ""

    def __post_init__(self) -> None:
        if not self.models and self.model:
            self.models = [self.model]
        if not self.model and self.models:
            self.model = self.models[0]
        if self.type not in ("openai_compatible", "ollama"):
            self.type = "openai_compatible"
        if self.supports_images is not None:
            self.supports_images = bool(self.supports_images)

    def accepts_images(self, model: Optional[str] = None) -> bool:
        """Whether the given model on this provider accepts image input.

        An explicit ``supports_images`` setting wins; otherwise the model name
        is checked for known vision-model markers.
        """
        if self.supports_images is not None:
            return bool(self.supports_images)
        return model_supports_images(model or self.model)

    @property
    def available(self) -> bool:
        return self.enabled and self.is_available()

    def is_available(self, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return False
        now = now if now is not None else time.time()
        if self.disabled_until and now < self.disabled_until:
            return False
        if self.disabled_until and now >= self.disabled_until:
            # Cooldown elapsed: automatically resume this provider.
            self.disabled_until = 0.0
            self.status = "available"
            self.status_reason = ""
            self.failure_count = 0
        return True

    @property
    def masked_key(self) -> str:
        if not self.api_key:
            return "(not set)"
        if len(self.api_key) <= 4:
            return "••••"
        return "••••" + self.api_key[-4:]

    def status_dict(self) -> dict:
        remaining = max(0, int(self.disabled_until - time.time())) if self.disabled_until else 0
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "enabled": self.enabled,
            "priority": self.priority,
            "model": self.model,
            "models": list(self.models),
            "supports_tools": self.supports_tools,
            "supports_images": self.accepts_images(),
            "status": self.status,
            "status_reason": self.status_reason,
            "cooldown_seconds": remaining,
            "last_error": self.last_error,
            "masked_key": self.masked_key,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
        }

    def public_config(self) -> dict:
        """Configuration safe to persist; never includes the API key."""
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "models": list(self.models),
            "model": self.model,
            "enabled": self.enabled,
            "priority": self.priority,
            "supports_tools": self.supports_tools,
            "supports_images": self.supports_images,
        }


class ProviderManager:
    """Ordered provider pool with health state and secure key storage."""

    def __init__(
        self,
        providers: Sequence[Provider],
        priority: Optional[Sequence[str]] = None,
        preferred_provider: Optional[str] = None,
        overrides_path: Optional[Path] = None,
        keys_path: Optional[Path] = None,
    ):
        self._lock = threading.RLock()
        self.providers: Dict[str, Provider] = {p.id: p for p in providers}
        self.priority = list(priority or [p.id for p in providers])
        for provider in providers:
            if provider.id not in self.priority:
                self.priority.append(provider.id)
        self.preferred_provider = preferred_provider or ""
        self.overrides_path = Path(overrides_path or PROVIDER_OVERRIDES_PATH)
        self.keys_path = Path(keys_path or PROVIDER_KEYS_PATH)
        self.last_switch_reason = ""
        self.last_switch_from = ""
        self.last_switch_to = ""
        self.last_error_summary = ""
        self.quota_cooldown_sec = int(
            config.get("llm", "quota_cooldown_sec", 3600)
        )
        self.rate_limit_cooldown_sec = int(
            config.get("llm", "rate_limit_cooldown_sec", 60)
        )
        self.transient_base_sec = int(
            config.get("llm", "transient_backoff_sec", 5)
        )
        self._load_keys()

    # ------------------------------------------------------------- loading ---
    @classmethod
    def from_config(cls, llm_section: Optional[dict] = None) -> "ProviderManager":
        llm = dict(llm_section if llm_section is not None else config.get_section("llm"))
        raw = llm.get("providers")
        providers: List[Provider] = []

        if isinstance(raw, dict):
            entries = []
            for provider_id, entry in raw.items():
                if isinstance(entry, dict):
                    entries.append({"id": provider_id, **entry})
        elif isinstance(raw, list):
            entries = [entry for entry in raw if isinstance(entry, dict)]
        else:
            entries = []

        if entries:
            for entry in entries:
                provider_id = str(entry.get("id") or entry.get("name") or "").strip()
                if not provider_id:
                    continue
                models = entry.get("models") or []
                if isinstance(models, str):
                    models = [m.strip() for m in models.split(",") if m.strip()]
                model = str(entry.get("model") or (models[0] if models else "")).strip()
                providers.append(Provider(
                    id=provider_id,
                    name=str(entry.get("name") or provider_id),
                    type=str(entry.get("type") or "openai_compatible"),
                    base_url=str(entry.get("base_url") or "").rstrip("/"),
                    api_key_env=str(entry.get("api_key_env") or ""),
                    models=[str(m).strip() for m in models if str(m).strip()],
                    model=model,
                    enabled=bool(entry.get("enabled", True)),
                    priority=int(entry.get("priority", len(providers))),
                    supports_tools=bool(entry.get("supports_tools", True)),
                    supports_images=(
                        bool(entry["supports_images"])
                        if entry.get("supports_images") is not None else None
                    ),
                ))
        else:
            # Legacy local-only configuration: build the Ollama provider from
            # the flat model/host keys when no explicit provider list exists.
            host = str(llm.get("ollama_host") or "http://localhost:11434").rstrip("/")
            local_models = []
            for candidate in (
                llm.get("ollama_model"),
                *(llm.get("fallback_models") or []),
                llm.get("fast_model"),
            ):
                if candidate and str(candidate) not in local_models:
                    local_models.append(str(candidate))
            if local_models:
                providers.append(Provider(
                    id="ollama",
                    name="Local Ollama",
                    type="ollama",
                    base_url=host,
                    models=local_models,
                    model=local_models[0],
                    enabled=True,
                    priority=10,
                    supports_tools=True,
                ))

        priority = llm.get("provider_priority") or [p.id for p in providers]
        if isinstance(priority, str):
            priority = [item.strip() for item in priority.split(",") if item.strip()]
        preferred = str(llm.get("preferred_provider") or "")

        manager = cls(providers, priority=priority, preferred_provider=preferred)
        manager._apply_overrides()
        return manager

    @classmethod
    def from_legacy(
        cls,
        base_url: str,
        api_key: str,
        model: str,
        fallback_models: Optional[Sequence[str]] = None,
        ollama_host: Optional[str] = None,
        ollama_models: Optional[Sequence[str]] = None,
    ) -> "ProviderManager":
        """Build a manager for a caller that supplied explicit credentials."""
        providers = [
            Provider(
                id="router",
                name="Router",
                type="openai_compatible",
                base_url=base_url.rstrip("/"),
                models=[model, *(fallback_models or [])],
                model=model,
                api_key=api_key,
                priority=0,
                supports_tools=True,
            )
        ]
        if ollama_host and ollama_models:
            providers.append(Provider(
                id="ollama",
                name="Local Ollama",
                type="ollama",
                base_url=ollama_host.rstrip("/"),
                models=list(ollama_models),
                model=ollama_models[0],
                priority=10,
                supports_tools=True,
            ))
        return cls(providers, priority=[p.id for p in providers])

    def _apply_overrides(self) -> None:
        path = self.overrides_path
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            logger.warning("Could not read provider overrides: %s", exc)
            return
        if not isinstance(data, dict):
            return
        for entry in data.get("providers") or []:
            if not isinstance(entry, dict):
                continue
            provider = self.providers.get(str(entry.get("id") or ""))
            if provider is None:
                continue
            for key in (
                "name", "type", "base_url", "api_key_env", "model",
                "enabled", "priority", "supports_tools", "supports_images",
            ):
                if key in entry:
                    setattr(provider, key, entry[key])
            if "models" in entry and isinstance(entry["models"], list):
                provider.models = [str(m) for m in entry["models"] if str(m).strip()]
        if isinstance(data.get("priority"), list):
            self.priority = [str(p) for p in data["priority"]]
        if data.get("preferred_provider") is not None:
            self.preferred_provider = str(data.get("preferred_provider") or "")

    # --------------------------------------------------------------- keys ---
    def _load_keys(self) -> None:
        try:
            if self.keys_path.exists():
                data = json.loads(self.keys_path.read_text())
                if isinstance(data, dict):
                    for provider_id, key in data.items():
                        provider = self.providers.get(str(provider_id))
                        if provider is not None and isinstance(key, str):
                            provider.api_key = key
        except Exception as exc:
            logger.warning("Could not read stored provider keys: %s", exc)

        # Environment variables always win; never write them back to disk.
        for provider in self.providers.values():
            env_key = os.environ.get(provider.api_key_env or "", "")
            if env_key:
                provider.api_key = env_key
            elif not provider.api_key and provider.id == "router":
                legacy = str(config.get("llm", "openai_api_key", "") or "")
                if legacy:
                    provider.api_key = legacy

    def set_api_key(self, provider_id: str, key: str) -> bool:
        """Store a key in the 0600 local file; returns False on failure."""
        provider = self.providers.get(provider_id)
        if provider is None:
            return False
        key = str(key or "").strip()
        if not key:
            return False
        provider.api_key = key
        try:
            self.keys_path.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if self.keys_path.exists():
                try:
                    data = json.loads(self.keys_path.read_text())
                except Exception:
                    data = {}
            if not isinstance(data, dict):
                data = {}
            data[provider_id] = key
            tmp = self.keys_path.with_name(self.keys_path.name + ".tmp")
            with open(tmp, "w") as handle:
                json.dump(data, handle, indent=2)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.keys_path)
            try:
                os.chmod(self.keys_path, 0o600)
            except OSError:
                pass
            return True
        except Exception as exc:
            logger.error("Could not save provider key: %s", exc)
            return False

    # ------------------------------------------------------------- ordering ---
    def ordered(self, require_tools: bool = False) -> List[Provider]:
        with self._lock:
            available = [
                provider for provider in self.providers.values()
                if provider.is_available()
                and (not require_tools or provider.supports_tools)
            ]
            order = {provider_id: index for index, provider_id in enumerate(self.priority)}
            available.sort(key=lambda p: (order.get(p.id, 9999), p.priority, p.id))
            if self.preferred_provider:
                preferred = [
                    p for p in available if p.id == self.preferred_provider
                ]
                if preferred:
                    available = preferred + [
                        p for p in available if p.id != self.preferred_provider
                    ]
            return available

    def active_provider(self) -> Optional[Provider]:
        providers = self.ordered()
        return providers[0] if providers else None

    def get(self, provider_id: str) -> Optional[Provider]:
        return self.providers.get(provider_id)

    def mark_success(self, provider: Provider) -> None:
        with self._lock:
            provider.status = "available"
            provider.status_reason = ""
            provider.disabled_until = 0.0
            provider.failure_count = 0
            provider.last_error = ""
            self.last_error_summary = ""
            if self.preferred_provider and self.preferred_provider != provider.id:
                # A manual preference is a hint, not a lock: if it is down we
                # use another provider but keep the preference for later.
                pass

    def mark_failure(self, provider: Provider, error: BaseException) -> ProviderRequestError:
        classified = classify_exception(error)
        with self._lock:
            provider.last_error = classified.safe_message()
            provider.failure_count += 1
            now = time.time()
            if classified.kind == "quota_exhausted":
                provider.status = "quota_exhausted"
                provider.status_reason = "Quota or credits exhausted"
                provider.disabled_until = now + max(
                    self.quota_cooldown_sec, classified.retry_after or 0
                )
            elif classified.kind == "rate_limited":
                provider.status = "rate_limited"
                provider.status_reason = "Rate limited"
                provider.disabled_until = now + max(
                    self.rate_limit_cooldown_sec, classified.retry_after or 0
                )
            elif classified.kind in ("transient", "error"):
                provider.status = "error"
                provider.status_reason = (
                    "Temporary outage" if classified.kind == "transient"
                    else "Provider error"
                )
                backoff = min(
                    300,
                    max(1, self.transient_base_sec)
                    * (2 ** min(provider.failure_count - 1, 6)),
                )
                provider.disabled_until = now + max(backoff, classified.retry_after or 0)
            elif classified.kind == "auth_error":
                provider.status = "error"
                provider.status_reason = "Authentication failed"
                provider.disabled_until = now + 600
            elif classified.kind == "unsupported_feature":
                provider.status = "error"
                provider.status_reason = "Required feature not supported"
                provider.disabled_until = now + 300
            else:
                # request_error: the user's request/model input was invalid.
                # Do not disable the provider or switch for this.
                provider.status = "available"
                provider.status_reason = "Last request was rejected"
                provider.disabled_until = 0.0
            return classified

    def record_switch(self, from_provider: Optional[str], to_provider: Optional[str], reason: str) -> None:
        with self._lock:
            self.last_switch_from = from_provider or ""
            self.last_switch_to = to_provider or ""
            self.last_switch_reason = reason
            if to_provider:
                provider = self.providers.get(to_provider)
                if provider is not None:
                    provider.last_switch_reason = reason
            logger.info(
                "AI provider switch: %s -> %s (%s)",
                from_provider or "none", to_provider or "none", reason,
            )

    # ------------------------------------------------------------- settings ---
    def set_enabled(self, provider_id: str, enabled: bool) -> bool:
        provider = self.providers.get(provider_id)
        if provider is None:
            return False
        provider.enabled = bool(enabled)
        if not provider.enabled:
            provider.status = "disabled"
            provider.status_reason = "Disabled in settings"
        else:
            provider.status = "available"
            provider.status_reason = ""
            provider.disabled_until = 0.0
        return True

    def set_preferred(self, provider_id: str) -> bool:
        if provider_id and provider_id not in self.providers:
            return False
        self.preferred_provider = provider_id or ""
        return True

    def clear_cooldowns(self) -> None:
        """Make every enabled provider attemptable again (manual retry)."""
        with self._lock:
            for provider in self.providers.values():
                if provider.enabled:
                    provider.disabled_until = 0.0
                    provider.status = "available"
                    provider.status_reason = ""
                    provider.failure_count = 0
                    provider.last_error = ""
            self.last_error_summary = ""

    def set_priority(self, order: Sequence[str]) -> None:
        valid = [pid for pid in order if pid in self.providers]
        for pid in self.providers:
            if pid not in valid:
                valid.append(pid)
        self.priority = valid
        for index, pid in enumerate(valid):
            self.providers[pid].priority = index

    def move_provider(self, provider_id: str, delta: int) -> bool:
        if provider_id not in self.priority:
            return False
        index = self.priority.index(provider_id)
        new_index = max(0, min(len(self.priority) - 1, index + delta))
        if new_index == index:
            return True
        self.priority.pop(index)
        self.priority.insert(new_index, provider_id)
        for position, pid in enumerate(self.priority):
            self.providers[pid].priority = position
        return True

    def update_provider(self, provider_id: str, **changes: Any) -> bool:
        provider = self.providers.get(provider_id)
        if provider is None:
            return False
        allowed = {
            "name", "type", "base_url", "api_key_env", "model", "models",
            "enabled", "supports_tools", "supports_images",
        }
        for key, value in changes.items():
            if key in allowed:
                setattr(provider, key, value)
        if provider.models and not provider.model:
            provider.model = provider.models[0]
        if provider.model and provider.model not in provider.models:
            provider.models.insert(0, provider.model)
        return True

    def save_configuration(self) -> bool:
        """Persist non-secret settings; keys stay in the 0600 key file."""
        try:
            self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "providers": [p.public_config() for p in self.providers.values()],
                "priority": list(self.priority),
                "preferred_provider": self.preferred_provider,
            }
            tmp = self.overrides_path.with_name(self.overrides_path.name + ".tmp")
            with open(tmp, "w") as handle:
                json.dump(payload, handle, indent=2)
            os.replace(tmp, self.overrides_path)
            return True
        except Exception as exc:
            logger.error("Could not save provider settings: %s", exc)
            return False

    def statuses(self) -> List[dict]:
        order = {pid: i for i, pid in enumerate(self.priority)}
        providers = sorted(
            self.providers.values(),
            key=lambda p: (order.get(p.id, 9999), p.priority, p.id),
        )
        active = self.active_provider()
        rows = []
        for provider in providers:
            row = provider.status_dict()
            row["active"] = bool(active and active.id == provider.id)
            row["preferred"] = provider.id == self.preferred_provider
            rows.append(row)
        return rows

    def active_info(self) -> dict:
        provider = self.active_provider()
        if provider is None:
            return {
                "provider": "none",
                "provider_id": "",
                "model": "none",
                "available": False,
                "reason": self.unavailable_reason(),
            }
        return {
            "provider": provider.name,
            "provider_id": provider.id,
            "model": provider.model,
            "available": True,
            "status": provider.status,
            "supports_tools": provider.supports_tools,
            "supports_images": provider.accepts_images(),
            "last_switch_reason": self.last_switch_reason,
        }

    def unavailable_reason(self) -> str:
        if not self.providers:
            return "No AI providers are configured."
        reasons = []
        for provider in self.providers.values():
            if not provider.enabled:
                reasons.append(f"{provider.name}: disabled")
            elif provider.status_reason:
                reasons.append(f"{provider.name}: {provider.status_reason}")
            else:
                reasons.append(f"{provider.name}: unavailable")
        return "; ".join(reasons)

    # ---------------------------------------------------------------- test ---
    def test_provider(self, provider_id: str, timeout: float = 20.0) -> dict:
        provider = self.providers.get(provider_id)
        if provider is None:
            return {"ok": False, "error": "Unknown provider."}
        if not provider.enabled:
            return {"ok": False, "error": f"{provider.name} is disabled."}
        if provider.type == "ollama":
            url = f"{provider.base_url.rstrip('/')}/api/tags"
            headers = {}
        else:
            if not provider.api_key:
                return {
                    "ok": False,
                    "error": f"{provider.name} has no API key configured.",
                }
            url = f"{provider.base_url.rstrip('/')}/models"
            headers = {"Authorization": f"Bearer {provider.api_key}"}
        try:
            request = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read(2048)
            self.mark_success(provider)
            return {"ok": True, "message": f"{provider.name} is reachable."}
        except Exception as exc:
            classified = classify_exception(exc)
            self.mark_failure(provider, exc)
            return {
                "ok": False,
                "error": classified.safe_message(),
                "status": provider.status,
            }


# ---------------------------------------------------------------------------
# Shared instance
# ---------------------------------------------------------------------------
_manager: Optional[ProviderManager] = None
_manager_lock = threading.Lock()


def get_provider_manager() -> ProviderManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = ProviderManager.from_config()
        return _manager


def reload_provider_manager() -> ProviderManager:
    global _manager
    with _manager_lock:
        _manager = ProviderManager.from_config()
        return _manager
