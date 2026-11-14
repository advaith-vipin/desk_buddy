"""Short-lived confirmation flow for destructive photo operations.

A pending confirmation is tied to the exact operation, the exact target
filenames and the user turn that requested it.  It expires automatically and
can only be consumed by a *later*, explicit user message — never by text the
LLM generated on its own.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger

_AFFIRMATIVE_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|do it|go ahead|"
    r"delete them|delete it|delete all|please do|proceed|affirmative)\b",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"^(?:no|nope|nah|cancel|stop|don't|do not|forget it|never mind|nevermind)\b",
    re.IGNORECASE,
)


@dataclass
class PendingDeletion:
    token: str
    operation: str
    filenames: Tuple[str, ...]
    prompt: str
    created_at: float
    turn: int
    expires_at: float
    criteria: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.filenames)

    def is_expired(self, now: Optional[float] = None) -> bool:
        return (now if now is not None else time.time()) >= self.expires_at


class PhotoConfirmationManager:
    """Owns pending destructive photo operations."""

    def __init__(self, ttl_seconds: Optional[int] = None):
        self.ttl_seconds = int(
            ttl_seconds
            if ttl_seconds is not None
            else config.get("photos", "confirmation_ttl_sec", 120)
        )
        self._lock = threading.RLock()
        self._pending: Optional[PendingDeletion] = None

    def request(
        self,
        operation: str,
        filenames: Sequence[str],
        prompt: str,
        turn: int,
        criteria: Optional[dict] = None,
    ) -> PendingDeletion:
        with self._lock:
            now = time.time()
            pending = PendingDeletion(
                token=uuid.uuid4().hex[:12],
                operation=operation,
                filenames=tuple(sorted(set(filenames))),
                prompt=prompt,
                created_at=now,
                turn=turn,
                expires_at=now + max(30, self.ttl_seconds),
                criteria=dict(criteria or {}),
            )
            self._pending = pending
            logger.info(
                "Photo confirmation requested: %s (%d files, token %s)",
                operation, pending.count, pending.token,
            )
            return pending

    def current(self) -> Optional[PendingDeletion]:
        with self._lock:
            if self._pending is not None and self._pending.is_expired():
                logger.info("Photo confirmation expired: %s", self._pending.token)
                self._pending = None
            return self._pending

    def cancel(self) -> Optional[PendingDeletion]:
        with self._lock:
            pending = self._pending
            self._pending = None
            return pending

    def validate(
        self,
        token: str,
        current_filenames: Iterable[str],
        turn: int,
        user_message: str,
    ) -> Tuple[bool, str, Optional[PendingDeletion]]:
        """Validate a confirmation against the current user action.

        Returns ``(ok, reason, pending)``.  The pending operation is consumed
        only when validation succeeds.
        """
        with self._lock:
            pending = self.current()
            if pending is None:
                return False, "There is no photo deletion waiting for confirmation.", None
            if not token or token != pending.token:
                return False, "That confirmation doesn't match the pending deletion.", None
            if turn <= pending.turn:
                return (
                    False,
                    "I need a new confirmation from you before deleting anything.",
                    pending,
                )
            text = str(user_message or "").strip()
            if not _AFFIRMATIVE_RE.search(text):
                return False, "I didn't receive a clear confirmation, so nothing was deleted.", pending
            current = tuple(sorted(set(current_filenames)))
            if current != pending.filenames:
                return (
                    False,
                    "The photo list changed since you asked, so I need a fresh "
                    "confirmation before deleting anything.",
                    pending,
                )
            self._pending = None
            return True, "confirmed", pending


def is_affirmative(text: str) -> bool:
    return bool(_AFFIRMATIVE_RE.search(str(text or "").strip()))


def is_negative(text: str) -> bool:
    return bool(_NEGATIVE_RE.search(str(text or "").strip()))
