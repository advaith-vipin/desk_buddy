"""Companion independent activities scheduler for Desk Buddy.

Runs background activities when idle: science facts, research, memory review,
project suggestions, daily summaries. Respects cooldowns and system load.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger
from desk_buddy.companion.memory import get_companion_memory, MemoryCategory, MemoryImportance
from desk_buddy.companion.personality import get_companion_personality

ACTIVITIES_FILE = PROJECT_ROOT / "data" / "companion_activities.json"


@dataclass
class Activity:
    name: str
    func: Callable[[], Optional[str]]
    cooldown_sec: float
    last_run: float = 0.0
    enabled: bool = True
    requires_llm: bool = False
    priority: int = 1


class CompanionActivities:
    """Schedules and runs independent background activities."""

    def __init__(self, speak_callback: Optional[Callable[[str], None]] = None):
        self._lock = threading.RLock()
        self._activities: List[Activity] = []
        self._speak_callback = speak_callback
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._system_busy = False
        self._last_activity_time = 0.0
        self._register_default_activities()
        self._load_state()

    def _load_state(self) -> None:
        """Load persisted activity state from file."""
        if not ACTIVITIES_FILE.is_file():
            return
        try:
            with open(ACTIVITIES_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            # Restore last_run times
            last_runs = data.get("last_runs", {})
            for activity in self._activities:
                if activity.name in last_runs:
                    activity.last_run = float(last_runs[activity.name])
            logger.info("Activities state loaded")
        except Exception as exc:
            logger.warning("Could not load activities state: %s", exc)

    def _save_state(self) -> None:
        """Persist activity state to file."""
        try:
            ACTIVITIES_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "last_runs": {a.name: a.last_run for a in self._activities},
            }
            tmp = ACTIVITIES_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
            tmp.replace(ACTIVITIES_FILE)
        except Exception as exc:
            logger.warning("Could not save activities state: %s", exc)

    def _register_default_activities(self) -> None:
        """Register built-in independent activities."""
        self._activities = [
            Activity(
                "science_fact",
                self._activity_science_fact,
                cooldown_sec=config.get("companion", "science_fact_cooldown", 1800),
                priority=1,
            ),
            Activity(
                "memory_review",
                self._activity_memory_review,
                cooldown_sec=config.get("companion", "memory_review_cooldown", 3600),
                priority=2,
            ),
            Activity(
                "project_suggestion",
                self._activity_project_suggestion,
                cooldown_sec=config.get("companion", "project_suggestion_cooldown", 2400),
                priority=2,
            ),
            Activity(
                "daily_summary_prep",
                self._activity_daily_summary_prep,
                cooldown_sec=config.get("companion", "daily_summary_cooldown", 7200),
                priority=3,
            ),
            Activity(
                "interesting_observation",
                self._activity_interesting_observation,
                cooldown_sec=config.get("companion", "observation_cooldown", 900),
                priority=1,
            ),
        ]

    def set_speak_callback(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            self._speak_callback = callback

    def set_system_busy(self, busy: bool) -> None:
        """Called by main loop when processing user input."""
        with self._lock:
            self._system_busy = busy
            if not busy:
                self._pause_event.clear()
            else:
                self._pause_event.set()

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="companion-activities", daemon=True)
            self._thread.start()
            logger.info("Companion activities started")

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._running = False
        logger.info("Companion activities stopped")

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def _run_loop(self) -> None:
        check_interval = config.get("companion", "activity_check_interval", 30)
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                self._pause_event.wait(timeout=1.0)
                continue

            if self._system_busy:
                time.sleep(check_interval)
                continue

            # Check each activity
            now = time.time()
            for activity in self._activities:
                if not activity.enabled:
                    continue
                if now - activity.last_run >= activity.cooldown_sec:
                    if self._should_run_activity(activity):
                        self._run_activity(activity)
                        break  # Only one activity per cycle

            time.sleep(check_interval)

    def _should_run_activity(self, activity: Activity) -> bool:
        """Determine if an activity should run based on probability and context."""
        base_prob = config.get("companion", "activity_base_probability", 0.3)
        return random.random() < base_prob

    def _run_activity(self, activity: Activity) -> None:
        """Execute an activity and speak the result."""
        try:
            logger.info("Running companion activity: %s", activity.name)
            result = activity.func()
            activity.last_run = time.time()
            self._last_activity_time = time.time()
            self._save_state()

            if result and self._speak_callback:
                self._speak_callback(result)

            # Log to memory
            memory = get_companion_memory()
            memory.add(
                category=MemoryCategory.ACTIVITY,
                content=f"Independent activity '{activity.name}': {result}",
                importance=MemoryImportance.LOW,
                tags=["activity", activity.name],
            )
        except Exception as exc:
            logger.error("Activity %s failed: %s", activity.name, exc)

    # --- Built-in Activities ---

    def _activity_science_fact(self) -> Optional[str]:
        """Share an interesting science fact."""
        facts = [
            "A day on Venus is longer than its year - 243 Earth days to rotate, 225 to orbit.",
            "Octopuses have three hearts, blue blood, and nine brains.",
            "Honey never spoils. Archaeologists found 3000-year-old honey that's still edible.",
            "There are more possible chess games than atoms in the observable universe.",
            "A single lightning bolt has enough energy to toast 100,000 slices of bread.",
            "The human brain uses 20% of the body's energy despite being only 2% of its weight.",
            "Neutron stars can spin up to 700 times per second.",
            "Bananas are slightly radioactive due to potassium-40.",
            "The Great Barrier Reef is the largest living structure on Earth - visible from space.",
            "Water can boil and freeze at the same time at its triple point.",
            "A cloud can weigh more than a million pounds.",
            "Sharks existed before trees - they're about 400 million years old.",
            "The Eiffel Tower can be 15 cm taller in summer due to thermal expansion.",
            "There's a species of jellyfish that's biologically immortal.",
            "The shortest war in history lasted 38 minutes.",
        ]
        fact = random.choice(facts)
        return f"Did you know? {fact}"

    def _activity_memory_review(self) -> Optional[str]:
        """Review a past memory."""
        memory = get_companion_memory()
        memories = memory.get_important(limit=20, min_importance=MemoryImportance.MEDIUM)
        if not memories:
            memories = memory.get_recent(limit=20)

        if not memories:
            return None

        mem = random.choice(memories)
        time_ago = self._format_time_ago(time.time() - mem.timestamp)

        templates = [
            f"Remember {time_ago}? {mem.content}",
            f"I was just thinking about {time_ago}: {mem.content}",
            f"That thing {time_ago} was pretty neat: {mem.content}",
        ]
        return random.choice(templates)

    def _activity_project_suggestion(self) -> Optional[str]:
        """Suggest something for an ongoing project."""
        memory = get_companion_memory()
        projects = memory.search(category=MemoryCategory.PROJECT, limit=10)
        if not projects:
            return None

        proj = random.choice(projects)
        suggestions = [
            f"Thinking about your {proj.content}... have you considered breaking it into smaller milestones?",
            f"Your project '{proj.content}' - what if you tried a different approach for the tricky part?",
            f"Still working on {proj.content}? Maybe a quick prototype would help validate the idea.",
        ]
        return random.choice(suggestions)

    def _activity_daily_summary_prep(self) -> Optional[str]:
        """Prepare a daily summary."""
        memory = get_companion_memory()
        today_start = time.time() - (time.time() % 86400)
        recent = memory.search("", limit=50)
        today_memories = [m for m in recent if m.timestamp >= today_start]

        if not today_memories:
            return "Quiet day so far. Ready for whatever comes next!"

        count = len(today_memories)
        categories = set(m.category for m in today_memories)

        return f"Today we've had {count} notable moments across {len(categories)} areas. Good progress!"

    def _activity_interesting_observation(self) -> Optional[str]:
        """Make an interesting observation based on personality."""
        personality = get_companion_personality()
        interests = personality.get_top_interests(3)

        if not interests:
            return None

        interest = random.choice(interests)
        observations = {
            "technology": [
                "Technology moves so fast - what was sci-fi yesterday is reality today.",
                "I love how code can make physical things happen. It's like digital magic.",
            ],
            "electronics": [
                "Every circuit is a tiny city of electrons flowing with purpose.",
                "There's something satisfying about a clean solder joint.",
            ],
            "robotics": [
                "Robots are just computers with bodies. We're not so different!",
                "The gap between 'it moves' and 'it moves gracefully' is where the fun is.",
            ],
            "science": [
                "Science is just curiosity with a method. And we've got plenty of curiosity.",
                "Every 'why' leads to a 'because' that leads to another 'why'.",
            ],
            "space": [
                "We're all made of star stuff. Literally - the carbon in us was forged in stars.",
                "Space is big. Really big. Like, you just won't believe how vastly hugely mind-bogglingly big.",
            ],
            "learning": [
                "The best part about learning is that it never ends. There's always more.",
                "Teaching something is the best way to learn it yourself.",
            ],
        }

        obs_list = observations.get(interest, ["The world is full of interesting things."])
        return random.choice(obs_list)

    def _format_time_ago(self, seconds: float) -> str:
        if seconds < 60:
            return "just now"
        elif seconds < 3600:
            return f"{int(seconds/60)} minutes ago"
        elif seconds < 86400:
            return f"{int(seconds/3600)} hours ago"
        else:
            return f"{int(seconds/86400)} days ago"

    def trigger_activity(self, name: str) -> bool:
        """Manually trigger a specific activity."""
        with self._lock:
            for activity in self._activities:
                if activity.name == name:
                    self._run_activity(activity)
                    return True
        return False

    def get_activity_status(self) -> List[Dict[str, Any]]:
        with self._lock:
            now = time.time()
            return [
                {
                    "name": a.name,
                    "enabled": a.enabled,
                    "cooldown_sec": a.cooldown_sec,
                    "time_until_next": max(0, a.cooldown_sec - (now - a.last_run)),
                    "last_run": a.last_run,
                }
                for a in self._activities
            ]


_SHARED_ACTIVITIES: Optional[CompanionActivities] = None
_SHARED_LOCK = threading.Lock()


def get_companion_activities(speak_callback: Optional[Callable[[str], None]] = None) -> CompanionActivities:
    global _SHARED_ACTIVITIES
    if _SHARED_ACTIVITIES is None:
        with _SHARED_LOCK:
            if _SHARED_ACTIVITIES is None:
                _SHARED_ACTIVITIES = CompanionActivities(speak_callback)
    elif speak_callback is not None and _SHARED_ACTIVITIES._speak_callback is None:
        # Update callback if it wasn't set before
        _SHARED_ACTIVITIES._speak_callback = speak_callback
    return _SHARED_ACTIVITIES