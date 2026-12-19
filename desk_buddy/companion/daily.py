"""Companion daily routines for Desk Buddy.

Manages time-aware behaviors: morning greeting, daytime awareness,
evening summary, shutdown goodbye. Configurable and non-repetitive.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger
from desk_buddy.companion.memory import get_companion_memory, MemoryCategory, MemoryImportance
from desk_buddy.companion.personality import get_companion_personality
from desk_buddy.companion.activities import get_companion_activities

DAILY_FILE = PROJECT_ROOT / "data" / "companion_daily.json"


@dataclass
class RoutineState:
    last_morning_greeting: float = 0.0
    last_evening_summary: float = 0.0
    last_shutdown_goodbye: float = 0.0
    day_start_hour: int = 6
    evening_start_hour: int = 18
    shutdown_hour: int = 22
    greeted_today: bool = False
    summarized_today: bool = False
    day_number: int = 0
    last_day_date: str = ""  # YYYY-MM-DD for day rollover detection

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_morning_greeting": self.last_morning_greeting,
            "last_evening_summary": self.last_evening_summary,
            "last_shutdown_goodbye": self.last_shutdown_goodbye,
            "day_start_hour": self.day_start_hour,
            "evening_start_hour": self.evening_start_hour,
            "shutdown_hour": self.shutdown_hour,
            "greeted_today": self.greeted_today,
            "summarized_today": self.summarized_today,
            "day_number": self.day_number,
            "last_day_date": self.last_day_date,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutineState":
        return cls(
            last_morning_greeting=data.get("last_morning_greeting", 0.0),
            last_evening_summary=data.get("last_evening_summary", 0.0),
            last_shutdown_goodbye=data.get("last_shutdown_goodbye", 0.0),
            day_start_hour=data.get("day_start_hour", 6),
            evening_start_hour=data.get("evening_start_hour", 18),
            shutdown_hour=data.get("shutdown_hour", 22),
            greeted_today=data.get("greeted_today", False),
            summarized_today=data.get("summarized_today", False),
            day_number=data.get("day_number", 0),
            last_day_date=data.get("last_day_date", ""),
        )


class CompanionDailyRoutines:
    """Manages time-based daily routines."""

    def __init__(self, speak_callback: Optional[Callable[[str], None]] = None):
        self._lock = threading.RLock()
        self._state = RoutineState()
        self._speak_callback = speak_callback
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._load_state()

    def _load_state(self) -> None:
        """Load persisted daily routine state from file."""
        if not DAILY_FILE.is_file():
            return
        try:
            with open(DAILY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._state = RoutineState.from_dict(data)
            logger.info("Daily routine state loaded: day %d", self._state.day_number)
        except Exception as exc:
            logger.warning("Could not load daily routine state: %s", exc)

    def _save_state(self) -> None:
        """Persist daily routine state to file."""
        try:
            DAILY_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = self._state.to_dict()
            tmp = DAILY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
            tmp.replace(DAILY_FILE)
        except Exception as exc:
            logger.warning("Could not save daily routine state: %s", exc)

    def set_speak_callback(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            self._speak_callback = callback

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="companion-daily", daemon=True)
            self._thread.start()
            logger.info("Companion daily routines started")

    def stop(self) -> None:
        self._trigger_shutdown_goodbye()
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._running = False
        logger.info("Companion daily routines stopped")

    def _run_loop(self) -> None:
        check_interval = 60  # Check every minute
        while not self._stop_event.is_set():
            try:
                self._check_routines()
            except Exception as exc:
                logger.error("Daily routine check failed: %s", exc)
            self._stop_event.wait(check_interval)

    def _check_routines(self) -> None:
        now = datetime.now()
        current_hour = now.hour
        today_date = now.strftime("%Y-%m-%d")

        with self._lock:
            # Check for new day (date rollover)
            if self._state.last_day_date != today_date:
                self._reset_daily_flags(today_date)

            # Morning greeting
            if (current_hour >= self._state.day_start_hour and
                current_hour < 12 and
                not self._state.greeted_today):
                self._trigger_morning_greeting()

            # Evening summary
            if (current_hour >= self._state.evening_start_hour and
                current_hour < self._state.shutdown_hour and
                not self._state.summarized_today):
                self._trigger_evening_summary()

    def _reset_daily_flags(self, today_date: str) -> None:
        """Reset flags for a new day."""
        self._state.greeted_today = False
        self._state.summarized_today = False
        self._state.day_number += 1
        self._state.last_day_date = today_date
        self._save_state()
        logger.info("New day started: day %d", self._state.day_number)

    def _trigger_morning_greeting(self) -> None:
        """Send morning greeting."""
        self._state.greeted_today = True
        self._state.last_morning_greeting = time.time()
        self._save_state()

        personality = get_companion_personality()
        greeting = personality.generate_greeting("morning")

        # Add day context
        day_contexts = [
            f"Day {self._state.day_number} begins!",
            f"Welcome to day {self._state.day_number}.",
            f"Another day, another adventure. Day {self._state.day_number}.",
        ]
        greeting += " " + random.choice(day_contexts)

        if self._speak_callback:
            self._speak_callback(greeting)

        # Log to memory
        memory = get_companion_memory()
        memory.add(
            category=MemoryCategory.EVENT,
            content=f"Morning greeting: {greeting}",
            importance=MemoryImportance.LOW,
            tags=["routine", "morning", "greeting"],
        )

    def _trigger_evening_summary(self) -> None:
        """Send evening summary."""
        self._state.summarized_today = True
        self._state.last_evening_summary = time.time()
        self._save_state()

        memory = get_companion_memory()
        today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        recent = memory.search("", limit=100)
        today_memories = [m for m in recent if m.timestamp >= today_start]

        if not today_memories:
            summary = "Quiet day today. Sometimes the best days are the calm ones."
        else:
            categories = {}
            for m in today_memories:
                categories[m.category] = categories.get(m.category, 0) + 1

            top_cats = sorted(categories.items(), key=lambda x: -x[1])[:3]
            cat_str = ", ".join(f"{cat} ({count})" for cat, count in top_cats)

            summary_templates = [
                f"Day {self._state.day_number} wrap-up: {len(today_memories)} moments across {cat_str}.",
                f"Today we covered {cat_str}. {len(today_memories)} memories made.",
                f"Evening summary: {len(today_memories)} highlights. Top areas: {cat_str}.",
            ]
            summary = random.choice(summary_templates)

            # Add something to look forward to
            personality = get_companion_personality()
            interests = personality.get_top_interests(2)
            if interests:
                summary += f" Tomorrow maybe more {interests[0]}?"

        if self._speak_callback:
            self._speak_callback(summary)

        # Log to memory
        memory.add(
            category=MemoryCategory.EVENT,
            content=f"Evening summary: {summary}",
            importance=MemoryImportance.MEDIUM,
            tags=["routine", "evening", "summary", f"day_{self._state.day_number}"],
        )

    def _trigger_shutdown_goodbye(self) -> None:
        """Send shutdown goodbye."""
        self._state.last_shutdown_goodbye = time.time()

        goodbyes = [
            f"Shutting down for the night. Day {self._state.day_number} was good. See you tomorrow!",
            "Powering down my curiosity circuits. Sleep well!",
            "Good night! I'll be here when you wake up, ready for day {day_num + 1}.",
            "Time to rest. Thanks for another interesting day!",
            "Going to sleep mode. Dream of new projects!",
        ]

        goodbye = random.choice(goodbyes).format(day_num=self._state.day_number)

        if self._speak_callback:
            self._speak_callback(goodbye)

        # Log to memory
        memory = get_companion_memory()
        memory.add(
            category=MemoryCategory.EVENT,
            content=f"Shutdown goodbye: {goodbye}",
            importance=MemoryImportance.LOW,
            tags=["routine", "shutdown", "goodbye"],
        )

    def force_morning_greeting(self) -> bool:
        """Manually trigger morning greeting (for testing)."""
        with self._lock:
            if self._state.greeted_today:
                return False
            self._trigger_morning_greeting()
            return True

    def force_evening_summary(self) -> bool:
        """Manually trigger evening summary (for testing)."""
        with self._lock:
            if self._state.summarized_today:
                return False
            self._trigger_evening_summary()
            return True

    def get_status(self) -> Dict[str, any]:
        with self._lock:
            return {
                "day_number": self._state.day_number,
                "greeted_today": self._state.greeted_today,
                "summarized_today": self._state.summarized_today,
                "day_start_hour": self._state.day_start_hour,
                "evening_start_hour": self._state.evening_start_hour,
                "shutdown_hour": self._state.shutdown_hour,
            }


_SHARED_DAILY: Optional[CompanionDailyRoutines] = None
_SHARED_LOCK = threading.Lock()


def get_companion_daily_routines(speak_callback: Optional[Callable[[str], None]] = None) -> CompanionDailyRoutines:
    global _SHARED_DAILY
    if _SHARED_DAILY is None:
        with _SHARED_LOCK:
            if _SHARED_DAILY is None:
                _SHARED_DAILY = CompanionDailyRoutines(speak_callback)
    return _SHARED_DAILY
