"""Companion coordinator - main integration point for all companion systems.

Manages initialization, coordination, safety rules, and performance.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.companion.memory import get_companion_memory
from desk_buddy.companion.personality import get_companion_personality
from desk_buddy.companion.curiosity import get_companion_curiosity
from desk_buddy.companion.activities import get_companion_activities
from desk_buddy.companion.daily import get_companion_daily_routines
from desk_buddy.companion.achievements import get_companion_achievements


class CompanionCoordinator:
    """Central coordinator for all companion systems."""

    def __init__(self):
        self._lock = threading.RLock()
        self._initialized = False
        self._running = False
        self._speak_callback: Optional[Callable[[str], None]] = None
        self._system_busy = False
        self._last_user_interaction = 0.0

        # Subsystems (lazy initialized)
        self._memory = None
        self._personality = None
        self._curiosity = None
        self._activities = None
        self._daily = None
        self._achievements = None

    def initialize(self, speak_callback: Optional[Callable[[str], None]] = None) -> bool:
        """Initialize all companion subsystems."""
        with self._lock:
            if self._initialized:
                return True

            self._speak_callback = speak_callback

            try:
                # Initialize subsystems
                self._memory = get_companion_memory()
                self._personality = get_companion_personality()
                self._curiosity = get_companion_curiosity()
                self._activities = get_companion_activities(speak_callback)
                self._daily = get_companion_daily_routines(speak_callback)
                self._achievements = get_companion_achievements()

                self._initialized = True
                logger.info("Companion coordinator initialized")
                return True
            except Exception as exc:
                logger.error("Companion coordinator initialization failed: %s", exc)
                return False

    def start(self) -> None:
        """Start all background companion activities."""
        with self._lock:
            if self._running:
                return

            if not self._initialized:
                if not self.initialize(self._speak_callback):
                    return

            try:
                self._activities.start()
                self._daily.start()
                self._running = True
                logger.info("Companion systems started")
            except Exception as exc:
                logger.error("Failed to start companion systems: %s", exc)

    def stop(self) -> None:
        """Stop all companion systems."""
        with self._lock:
            if not self._running:
                return

            try:
                self._activities.stop()
                self._daily.stop()
                self._running = False
                logger.info("Companion systems stopped")
            except Exception as exc:
                logger.error("Error stopping companion systems: %s", exc)

    def set_system_busy(self, busy: bool) -> None:
        """Notify companion systems that main system is busy/idle."""
        with self._lock:
            self._system_busy = busy
            if self._activities:
                self._activities.set_system_busy(busy)
            if not busy:
                self._last_user_interaction = time.time()

    def record_user_interaction(self, text: str, topics: Optional[List[str]] = None) -> None:
        """Record a user interaction for personality development."""
        with self._lock:
            self._last_user_interaction = time.time()
            if self._personality:
                self._personality.record_interaction(topics)

            # Check for achievement triggers
            if self._achievements:
                self._achievements.increment("good_listener")

    def process_camera_detections(self, detections: List[Dict[str, Any]], frame=None) -> Optional[str]:
        """Process camera detections for curiosity."""
        if not config.get("companion", "curiosity_enabled", True):
            return None

        if self._system_busy:
            return None

        if self._curiosity:
            return self._curiosity.process_detections(detections, frame)
        return None

    def handle_curiosity_answer(self, answer: str) -> Optional[str]:
        """Handle user's answer to a curiosity question."""
        if self._curiosity and self._curiosity.has_pending_question():
            result = self._curiosity.handle_user_answer(answer)
            if result and self._achievements:
                self._achievements.increment("teacher")
            return result
        return None

    def handle_car_command(self, command: str) -> None:
        """Record car control for achievements."""
        if self._achievements:
            if not self._achievements.is_unlocked("first_car_move"):
                self._achievements.unlock("first_car_move")
            self._achievements.increment("car_master")

    def handle_object_learned(self, object_name: str) -> None:
        """Record object learning for achievements."""
        if self._achievements:
            if not self._achievements.is_unlocked("first_object_learned"):
                self._achievements.unlock("first_object_learned")
            self._achievements.increment("object_collector")

    def handle_project_milestone(self, project: str, completed: bool = False) -> None:
        """Record project progress for achievements."""
        if self._achievements:
            if completed:
                self._achievements.increment("project_finisher")

    def speak(self, text: str) -> None:
        """Speak text via callback if available."""
        if self._speak_callback:
            try:
                self._speak_callback(text)
            except Exception as exc:
                logger.error("Speak callback failed: %s", exc)

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive status of all companion systems."""
        with self._lock:
            status = {
                "initialized": self._initialized,
                "running": self._running,
                "system_busy": self._system_busy,
            }

            if self._memory:
                status["memory"] = self._memory.stats()
            if self._personality:
                status["personality"] = self._personality.status()
            if self._curiosity:
                status["curiosity"] = self._curiosity.status()
            if self._activities:
                status["activities"] = self._activities.get_activity_status()
            if self._daily:
                status["daily"] = self._daily.get_status()
            if self._achievements:
                status["achievements"] = self._achievements.get_progress_summary()

            return status

    # --- Direct access to subsystems ---

    @property
    def memory(self):
        return self._memory

    @property
    def personality(self):
        return self._personality

    @property
    def curiosity(self):
        return self._curiosity

    @property
    def activities(self):
        return self._activities

    @property
    def daily(self):
        return self._daily

    @property
    def achievements(self):
        return self._achievements

    # --- Safety & Behavior Rules ---

    def can_speak_now(self) -> bool:
        """Check if companion should speak based on safety rules."""
        if self._system_busy:
            return False

        # Check minimum time since last user interaction
        min_gap = config.get("companion", "min_speak_gap_sec", 10)
        if time.time() - self._last_user_interaction < min_gap:
            return False

        # Check personality silence setting
        if self._personality and self._personality._traits.get("silence", False):
            return False

        return True

    def should_interrupt(self) -> bool:
        """Check if companion can interrupt (should almost always be False)."""
        return False  # Never interrupt per requirements

    def validate_action(self, action: str, params: Dict[str, Any]) -> bool:
        """Validate a proposed action against safety rules."""
        # Never move car without explicit permission
        if action in ("car_move", "car_control") and not params.get("user_confirmed"):
            return False

        # Never access camera continuously
        if action == "continuous_camera" and not params.get("user_requested"):
            return False

        # Never do external research without permission
        if action in ("web_search", "external_api") and not params.get("user_confirmed"):
            return False

        return True


_SHARED_COORDINATOR: Optional[CompanionCoordinator] = None
_SHARED_LOCK = threading.Lock()


def get_companion_coordinator() -> CompanionCoordinator:
    global _SHARED_COORDINATOR
    if _SHARED_COORDINATOR is None:
        with _SHARED_LOCK:
            if _SHARED_COORDINATOR is None:
                _SHARED_COORDINATOR = CompanionCoordinator()
    return _SHARED_COORDINATOR
