"""Independent AI personality for Desk Buddy.

Desk Buddy may start conversations about things it sees, ask about unfamiliar
objects, and suggest guesses.  All of this is gated by conversation cooldowns
and user controls so it speaks naturally without constantly interrupting.

Configuration lives under ``vision.personality``:

  enabled         -- master switch for independent conversation
  proactive       -- start conversations about interesting sightings
  ask_about_unknown -- ask "what is this object?" for unfamiliar things
  cooldown_sec    -- minimum seconds between proactive remarks
  silence         -- silence all independent conversation
  max_remark_len  -- soft cap on remark length
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


def _now() -> float:
    return time.time()


class Personality:
    """Gatekeeper for proactive, independent conversation.

    Thread-safe.  Reads the live config on every check so the GUI can toggle
    controls without restarting.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._last_remark_at: Optional[float] = None

    # ---------------------------------------------------------------- config
    def _get(self, key: str, default):
        try:
            return config.get("personality", key, default)
        except Exception:
            return default

    @property
    def enabled(self) -> bool:
        return bool(self._get("enabled", True))

    @property
    def proactive(self) -> bool:
        return bool(self._get("proactive", True))

    @property
    def ask_about_unknown(self) -> bool:
        return bool(self._get("ask_about_unknown", True))

    @property
    def silence(self) -> bool:
        return bool(self._get("silence", False))

    @property
    def cooldown_sec(self) -> float:
        try:
            return max(0.0, float(self._get("cooldown_sec", 45)))
        except (TypeError, ValueError):
            return 45.0

    @property
    def max_remark_len(self) -> int:
        try:
            return max(1, int(self._get("max_remark_len", 60)))
        except (TypeError, ValueError):
            return 60

    # ---------------------------------------------------------------- gating
    def can_speak(self) -> bool:
        """Whether a proactive remark is allowed right now."""
        with self._lock:
            if self.silence or not self.enabled:
                return False
            if self._last_remark_at is None:
                return True
            return (_now() - self._last_remark_at) >= self.cooldown_sec

    def record_remark(self) -> None:
        with self._lock:
            self._last_remark_at = _now()

    def time_until_next(self) -> float:
        with self._lock:
            if self._last_remark_at is None:
                return 0.0
            return max(0.0, self.cooldown_sec - (_now() - self._last_remark_at))

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "proactive": self.proactive,
                "ask_about_unknown": self.ask_about_unknown,
                "silence": self.silence,
                "cooldown_sec": self.cooldown_sec,
                "can_speak": self.can_speak(),
                "time_until_next_sec": round(self.time_until_next(), 1),
            }


_SHARED: Optional[Personality] = None
_SHARED_LOCK = threading.Lock()


def get_personality() -> Personality:
    global _SHARED
    if _SHARED is None:
        with _SHARED_LOCK:
            if _SHARED is None:
                _SHARED = Personality()
    return _SHARED
