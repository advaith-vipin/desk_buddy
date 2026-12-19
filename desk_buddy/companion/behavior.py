"""Lightweight personality behavior shared by chat and notifications.

This layer reuses the existing companion traits and memory store. It contains
no model loading and uses deterministic templates for idle remarks and
reminder announcements so small companion behaviors stay cheap on a Pi.
"""

from __future__ import annotations

import random
import re
import threading
import time
from datetime import datetime
from typing import List, Optional

from desk_buddy.companion.memory import (
    MemoryCategory,
    MemoryImportance,
    get_companion_memory,
)
from desk_buddy.companion.personality import get_companion_personality
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


_STOP_WORDS = {
    "about", "after", "again", "also", "been", "being", "could", "does",
    "from", "have", "here", "into", "just", "like", "make", "more", "most",
    "much", "need", "only", "other", "please", "should", "some", "that",
    "their", "there", "these", "thing", "this", "those", "through", "want",
    "what", "when", "where", "which", "while", "with", "would", "your",
}


class CompanionBehavior:
    """Personality settings, conversational memory, and restrained initiative."""

    def __init__(self, memory=None, personality=None, clock=time.time):
        self.memory = memory or get_companion_memory()
        self.personality = personality or get_companion_personality()
        self._clock = clock
        self._lock = threading.RLock()
        now = clock()
        self._last_interaction = now
        self._last_proactive = now

    @staticmethod
    def _setting(key: str, default):
        try:
            return config.get("personality", key, default)
        except Exception:
            return default

    @property
    def intensity(self) -> float:
        try:
            return min(1.0, max(0.0, float(self._setting("intensity", 0.75))))
        except (TypeError, ValueError):
            return 0.75

    @property
    def humor(self) -> float:
        try:
            return min(1.0, max(0.0, float(self._setting("humor", 0.45))))
        except (TypeError, ValueError):
            return 0.45

    @property
    def comment_frequency_min(self) -> int:
        try:
            return min(240, max(15, int(self._setting("comment_frequency_min", 90))))
        except (TypeError, ValueError):
            return 90

    @property
    def independent_comments_enabled(self) -> bool:
        return (
            bool(self._setting("independent_comments", True))
            and bool(self._setting("enabled", True))
            and bool(self._setting("proactive", True))
            and not bool(self._setting("silence", False))
        )

    @property
    def reminder_announcements_enabled(self) -> bool:
        return bool(self._setting("reminder_announcements", True))

    @property
    def notification_sounds_enabled(self) -> bool:
        return bool(self._setting("notification_sounds", True))

    def style_instructions(self, user_text: str = "") -> str:
        """Short, adjustable persona instructions for the existing LLM."""
        intensity = self.intensity
        humor = self.humor
        style = (
            "Be a friendly, curious robot companion who is helpful, clear, and conversational. "
            "Show appropriate happiness, excitement, confusion, or empathy; celebrate real wins "
            "and acknowledge problems honestly. Never claim an action or observation that did not happen. "
        )
        if intensity < 0.35:
            style += "Keep personality subtle and prioritize direct answers. "
        elif intensity > 0.75:
            style += "Let your playful companion personality come through, while staying concise. "
        if humor < 0.2:
            style += "Use little or no humor. "
        elif humor > 0.65:
            style += "Use an occasional gentle joke when the subject is appropriate; never joke about health, safety, or distress. "
        else:
            style += "A light joke is fine when it fits, but don't force one. "
        memory = self.memory_context(user_text)
        if memory:
            style += f"Relevant things remembered about earlier conversations: {memory} "
            style += "Use these only when they clearly fit; don't repeat questions already answered. "
        return style

    def memory_context(self, user_text: str, limit: int = 4) -> str:
        """Return concise relevant memories, prioritizing stored preferences."""
        try:
            selected = []
            seen = set()
            preferences = self.memory.search(
                category=MemoryCategory.PREFERENCE,
                min_importance=MemoryImportance.MEDIUM,
                limit=2,
            )
            for memory in preferences:
                if memory.id not in seen:
                    selected.append(memory)
                    seen.add(memory.id)

            words = [
                word for word in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{4,}", user_text.lower())
                if word not in _STOP_WORDS
            ]
            for word in words[:8]:
                for memory in self.memory.search(query=word, limit=3):
                    if memory.id not in seen:
                        selected.append(memory)
                        seen.add(memory.id)
                    if len(selected) >= limit:
                        break
                if len(selected) >= limit:
                    break
            return " | ".join(m.content[:180] for m in selected[:limit])
        except Exception as exc:
            logger.debug("Could not read companion memory: %s", exc)
            return ""

    def note_interaction(self) -> None:
        with self._lock:
            self._last_interaction = self._clock()

    def remember_turn(self, user_text: str, assistant_text: str) -> None:
        """Persist useful conversational context in the existing memory store."""
        text = (user_text or "").strip()
        reply = (assistant_text or "").strip()
        if not text or not reply:
            return
        lowered = text.lower()
        category = MemoryCategory.CONVERSATION
        importance = MemoryImportance.LOW
        if re.search(r"\b(i prefer|i like|i love|my favorite|my favourite|please remember|remember that)\b", lowered):
            category = MemoryCategory.PREFERENCE
            importance = MemoryImportance.HIGH if "remember" in lowered else MemoryImportance.MEDIUM
        elif re.search(r"\b(i am working on|i'm working on|my project is|the project is)\b", lowered):
            category = MemoryCategory.PROJECT
            importance = MemoryImportance.MEDIUM
        elif re.search(r"\b(finished|completed|we got it|it works|fixed it|solved it)\b", reply.lower()):
            category = MemoryCategory.ACHIEVEMENT
            importance = MemoryImportance.MEDIUM
        if category is MemoryCategory.CONVERSATION and len(text) < 28:
            return

        tags = list(dict.fromkeys(
            word for word in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{4,}", text.lower())
            if word not in _STOP_WORDS
        ))[:8]
        if category is MemoryCategory.PREFERENCE:
            content = f"User preference: {text[:400]}"
        elif category is MemoryCategory.PROJECT:
            content = f"Project context: {text[:400]}"
        elif category is MemoryCategory.ACHIEVEMENT:
            content = f"Shared accomplishment: {text[:400]}"
        else:
            content = f"User: {text[:400]} Desk Buddy: {reply[:300]}"
        try:
            self.memory.add(
                category=category,
                content=content,
                importance=importance,
                tags=tags,
                metadata={"source": "conversation"},
            )
            self.personality.record_interaction(topics=tags)
        except Exception as exc:
            logger.debug("Could not save companion conversation memory: %s", exc)

    def reminder_announcement(self, reminder) -> str:
        """Create a personality-flavored announcement without an LLM call."""
        title = str(getattr(reminder, "title", "") or "your reminder").strip()
        description = str(getattr(reminder, "description", "") or "").strip()
        due_at = getattr(reminder, "due_at", None)
        scheduled = ""
        try:
            due = datetime.fromisoformat(due_at)
            scheduled = f"It's {due.strftime('%I:%M %p').lstrip('0').replace('AM', 'A M').replace('PM', 'P M')}. "
        except (TypeError, ValueError):
            pass

        lowered = f"{title} {description}".lower()
        serious = any(word in lowered for word in (
            "medicine", "medication", "dose", "doctor", "appointment", "interview",
            "meeting", "bill", "payment", "deadline", "pickup",
        ))
        active = any(word in lowered for word in ("workout", "exercise", "gym", "walk", "run"))
        chore = any(word in lowered for word in ("laundry", "trash", "dishes", "clean", "bins"))

        if serious:
            comment = "Take a moment to get ready for this one."
        elif active:
            comment = "You've got this. Let's get moving!"
        elif chore and self.humor >= 0.25:
            comment = random.choice((
                "Your chores aren't going to do themselves. I checked.",
                "The laundry is still waiting. It hasn't learned robotics yet.",
                "Your future self will appreciate this one.",
            ))
        elif self.humor >= 0.7:
            comment = "Let's get it done before it starts sending you calendar invites."
        elif self.intensity >= 0.65:
            comment = "I'm cheering you on!"
        else:
            comment = "You've got this."

        if scheduled:
            message = f"Hey! {scheduled}Time for your reminder called '{title}'."
        else:
            message = f"Hey! It's time for your reminder called '{title}'."
        if description:
            message += f" You wanted to remember: {description.rstrip('.')}."
        message += f" {comment}"
        return message

    def idle_comment(self) -> Optional[str]:
        """Return a short comment only after a long quiet stretch."""
        if not self.independent_comments_enabled:
            return None
        now = self._clock()
        wait = self.comment_frequency_min * 60
        with self._lock:
            if now - self._last_interaction < wait or now - self._last_proactive < wait:
                return None

            try:
                projects = self.memory.search(category=MemoryCategory.PROJECT, limit=3)
                if projects:
                    project = random.choice(projects).content.removeprefix("Project context: ")
                    comment = f"How's that project going? I remember we were talking about {project[:110]}."
                else:
                    comment = random.choice((
                        "It's been a quiet stretch. I'm here if you want to build or figure something out.",
                        "I was wondering what you'd like to tinker with next. No rush; just curious.",
                        "Quick robot thought: every useful project starts with one small experiment.",
                    ))
                if self.humor > 0.65 and not projects:
                    comment += " My circuits are available for consultation."
            except Exception as exc:
                logger.debug("Could not prepare idle comment: %s", exc)
                comment = "It's been a quiet stretch. I'm here if you need a hand."
            self._last_proactive = now
            return comment


_SHARED_BEHAVIOR: Optional[CompanionBehavior] = None
_SHARED_LOCK = threading.Lock()


def get_companion_behavior() -> CompanionBehavior:
    global _SHARED_BEHAVIOR
    if _SHARED_BEHAVIOR is None:
        with _SHARED_LOCK:
            if _SHARED_BEHAVIOR is None:
                _SHARED_BEHAVIOR = CompanionBehavior()
    return _SHARED_BEHAVIOR
