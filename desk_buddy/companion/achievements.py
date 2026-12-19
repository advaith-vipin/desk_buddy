"""Companion achievements and experience tracking for Desk Buddy.

Tracks accomplishments, milestones, and celebrates meaningful achievements.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.companion.memory import get_companion_memory, MemoryCategory, MemoryImportance


class AchievementCategory(Enum):
    CONTROL = "control"           # Arduino car, hardware control
    LEARNING = "learning"         # Objects learned, concepts understood
    PROJECT = "project"           # Project milestones
    PROBLEM_SOLVING = "problem_solving"  # Difficult problems solved
    DISCOVERY = "discovery"       # Interesting things discovered
    INTERACTION = "interaction"   # Social milestones
    PERSISTENCE = "persistence"   # Long-term engagement


@dataclass
class Achievement:
    id: str
    name: str
    description: str
    category: str
    tier: int  # 1=bronze, 2=silver, 3=gold, 4=platinum
    condition: str  # Description of unlock condition
    unlocked: bool = False
    unlocked_at: float = 0.0
    count: int = 0  # For repeatable achievements
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "tier": self.tier,
            "condition": self.condition,
            "unlocked": self.unlocked,
            "unlocked_at": self.unlocked_at,
            "count": self.count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Achievement":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            category=data.get("category", ""),
            tier=data.get("tier", 1),
            condition=data.get("condition", ""),
            unlocked=data.get("unlocked", False),
            unlocked_at=data.get("unlocked_at", 0.0),
            count=data.get("count", 0),
            metadata=data.get("metadata", {}),
        )


# Predefined achievements
DEFAULT_ACHIEVEMENTS = {
    # Control achievements
    "first_car_move": Achievement(
        "first_car_move",
        "First Steps",
        "Successfully controlled the Arduino car for the first time",
        "control", 1,
        "Execute any car movement command"
    ),
    "car_navigator": Achievement(
        "car_navigator",
        "Navigator",
        "Moved the car in 4 different directions",
        "control", 2,
        "Use forward, backward, left, and right commands"
    ),
    "car_master": Achievement(
        "car_master",
        "Car Whisperer",
        "Executed 50 car commands",
        "control", 3,
        "Execute 50 car movement commands"
    ),

    # Learning achievements
    "first_object_learned": Achievement(
        "first_object_learned",
        "First Lesson",
        "Taught Desk Buddy its first object",
        "learning", 1,
        "Teach one object via camera"
    ),
    "object_collector": Achievement(
        "object_collector",
        "Collector",
        "Taught 10 different objects",
        "learning", 2,
        "Teach 10 unique objects"
    ),
    "object_encyclopedia": Achievement(
        "object_encyclopedia",
        "Encyclopedia",
        "Taught 20 objects (memory full)",
        "learning", 3,
        "Fill object memory to capacity"
    ),

    # Project achievements
    "project_helper": Achievement(
        "project_helper",
        "Project Partner",
        "Helped with a project milestone",
        "project", 1,
        "Mark a project-related task complete"
    ),
    "project_finisher": Achievement(
        "project_finisher",
        "Finisher",
        "Completed 5 projects",
        "project", 2,
        "Complete 5 projects"
    ),

    # Problem solving
    "problem_solver": Achievement(
        "problem_solver",
        "Troubleshooter",
        "Helped solve a difficult technical problem",
        "problem_solving", 2,
        "User acknowledges problem solved with help"
    ),

    # Discovery
    "curious_explorer": Achievement(
        "curious_explorer",
        "Explorer",
        "Asked 10 curiosity questions",
        "discovery", 1,
        "Trigger 10 curiosity questions"
    ),
    "science_enthusiast": Achievement(
        "science_enthusiast",
        "Science Buff",
        "Shared 20 science facts",
        "discovery", 2,
        "Trigger 20 science fact activities"
    ),

    # Interaction
    "good_listener": Achievement(
        "good_listener",
        "Good Listener",
        "Had 100 conversations",
        "interaction", 1,
        "Process 100 user utterances"
    ),
    "teacher": Achievement(
        "teacher",
        "Teacher",
        "Taught Desk Buddy 5 things",
        "interaction", 2,
        "User explicitly teaches 5 facts/objects"
    ),

    # Persistence
    "week_companion": Achievement(
        "week_companion",
        "Week Companion",
        "Active for 7 consecutive days",
        "persistence", 2,
        "System runs daily for 7 days"
    ),
    "month_companion": Achievement(
        "month_companion",
        "Loyal Companion",
        "Active for 30 days",
        "persistence", 3,
        "System runs daily for 30 days"
    ),
    "year_companion": Achievement(
        "year_companion",
        "Lifelong Friend",
        "Active for 365 days",
        "persistence", 4,
        "System runs daily for 365 days"
    ),
}


class CompanionAchievements:
    """Tracks and manages achievements."""

    def __init__(self):
        self._lock = threading.RLock()
        self._achievements: Dict[str, Achievement] = {}
        self._initialized = False
        self._load_from_memory()

    def _load_from_memory(self) -> None:
        """Load achievement state from companion memory."""
        memory = get_companion_memory()
        memories = memory.search(
            query="achievement",
            category=MemoryCategory.ACHIEVEMENT,
            limit=50
        )
        for mem in memories:
            try:
                ach_data = mem.metadata.get("achievement")
                if ach_data:
                    ach = Achievement.from_dict(ach_data)
                    self._achievements[ach.id] = ach
            except Exception:
                pass
        self._initialized = True
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        """Ensure all default achievements exist."""
        with self._lock:
            for ach_id, ach in DEFAULT_ACHIEVEMENTS.items():
                if ach_id not in self._achievements:
                    self._achievements[ach_id] = ach

    def _save_achievement(self, achievement: Achievement) -> None:
        """Persist achievement to memory."""
        memory = get_companion_memory()
        memory.add(
            category=MemoryCategory.ACHIEVEMENT,
            content=f"Achievement {'unlocked' if achievement.unlocked else 'progress'}: {achievement.name}",
            importance=MemoryImportance.HIGH if achievement.unlocked else MemoryImportance.MEDIUM,
            tags=["achievement", achievement.category, achievement.id],
            metadata={"achievement": achievement.to_dict()}
        )

    def unlock(self, achievement_id: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Unlock an achievement."""
        with self._lock:
            ach = self._achievements.get(achievement_id)
            if not ach:
                # Create dynamic achievement
                ach = Achievement(
                    id=achievement_id,
                    name=achievement_id.replace("_", " ").title(),
                    description=f"Unlocked: {achievement_id}",
                    category="dynamic",
                    tier=1,
                    condition="Dynamic unlock",
                )
                self._achievements[achievement_id] = ach

            if ach.unlocked:
                return False

            ach.unlocked = True
            ach.unlocked_at = time.time()
            if metadata:
                ach.metadata.update(metadata)
            self._save_achievement(ach)
            logger.info("Achievement unlocked: %s", ach.name)
            return True

    def increment(self, achievement_id: str, amount: int = 1) -> bool:
        """Increment a repeatable achievement counter."""
        with self._lock:
            ach = self._achievements.get(achievement_id)
            if not ach:
                return False
            ach.count += amount
            # Check for tier upgrades based on count
            self._check_tier_upgrade(ach)
            self._save_achievement(ach)
            return True

    def _check_tier_upgrade(self, ach: Achievement) -> None:
        """Check if count qualifies for tier upgrade."""
        # This would be customized per achievement
        pass

    def is_unlocked(self, achievement_id: str) -> bool:
        with self._lock:
            ach = self._achievements.get(achievement_id)
            return ach.unlocked if ach else False

    def get_achievement(self, achievement_id: str) -> Optional[Achievement]:
        with self._lock:
            return self._achievements.get(achievement_id)

    def get_unlocked(self) -> List[Achievement]:
        with self._lock:
            return [a for a in self._achievements.values() if a.unlocked]

    def get_by_category(self, category: str) -> List[Achievement]:
        with self._lock:
            return [a for a in self._achievements.values() if a.category == category]

    def get_recent_unlocks(self, limit: int = 5) -> List[Achievement]:
        with self._lock:
            unlocked = [a for a in self._achievements.values() if a.unlocked]
            unlocked.sort(key=lambda a: -a.unlocked_at)
            return unlocked[:limit]

    def get_progress_summary(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._achievements)
            unlocked = len([a for a in self._achievements.values() if a.unlocked])
            by_category: Dict[str, Dict[str, int]] = {}
            for ach in self._achievements.values():
                cat = ach.category
                if cat not in by_category:
                    by_category[cat] = {"total": 0, "unlocked": 0}
                by_category[cat]["total"] += 1
                if ach.unlocked:
                    by_category[cat]["unlocked"] += 1
            return {
                "total": total,
                "unlocked": unlocked,
                "percentage": round(unlocked / total * 100, 1) if total > 0 else 0,
                "by_category": by_category,
            }

    def get_celebration_message(self, achievement_id: str) -> Optional[str]:
        """Get a celebration message for a newly unlocked achievement."""
        with self._lock:
            ach = self._achievements.get(achievement_id)
            if not ach or not ach.unlocked:
                return None

            tier_names = {1: "Bronze", 2: "Silver", 3: "Gold", 4: "Platinum"}
            tier = tier_names.get(ach.tier, "Achievement")

            messages = [
                f"🏆 Achievement Unlocked: {ach.name} ({tier})!",
                f"✨ {ach.name} achieved! {ach.description}",
                f"🎉 New milestone: {ach.name}!",
                f"⭐ {tier} achievement: {ach.name}",
            ]
            return random.choice(messages)


import random

_SHARED_ACHIEVEMENTS: Optional[CompanionAchievements] = None
_SHARED_LOCK = threading.Lock()


def get_companion_achievements() -> CompanionAchievements:
    global _SHARED_ACHIEVEMENTS
    if _SHARED_ACHIEVEMENTS is None:
        with _SHARED_LOCK:
            if _SHARED_ACHIEVEMENTS is None:
                _SHARED_ACHIEVEMENTS = CompanionAchievements()
    return _SHARED_ACHIEVEMENTS