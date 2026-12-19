"""Companion curiosity system for Desk Buddy.

Integrates with camera/object detection to notice interesting things,
ask questions about unfamiliar objects, and learn from user answers.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger
from desk_buddy.companion.memory import get_companion_memory, MemoryCategory, MemoryImportance
from desk_buddy.vision.object_memory import get_object_memory

CURIOSITY_FILE = PROJECT_ROOT / "data" / "companion_curiosity.json"


@dataclass
class CuriosityState:
    last_triggered: float = 0.0
    pending_question: Optional[Dict[str, Any]] = None
    cooldown_sec: float = 60.0
    min_confidence: float = 0.3
    max_questions_per_hour: int = 3
    questions_this_hour: int = 0
    hour_start: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_triggered": self.last_triggered,
            "cooldown_sec": self.cooldown_sec,
            "min_confidence": self.min_confidence,
            "max_questions_per_hour": self.max_questions_per_hour,
            "questions_this_hour": self.questions_this_hour,
            "hour_start": self.hour_start,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CuriosityState":
        return cls(
            last_triggered=data.get("last_triggered", 0.0),
            cooldown_sec=data.get("cooldown_sec", 60.0),
            min_confidence=data.get("min_confidence", 0.3),
            max_questions_per_hour=data.get("max_questions_per_hour", 3),
            questions_this_hour=data.get("questions_this_hour", 0),
            hour_start=data.get("hour_start", 0.0),
        )


class CompanionCuriosity:
    """Manages Desk Buddy's curiosity about the world."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state = CuriosityState()
        self._state.hour_start = time.time()
        self._object_memory = get_object_memory()
        self._companion_memory = get_companion_memory()
        self._load_state()

    def _load_state(self) -> None:
        """Load persisted curiosity state from file."""
        if not CURIOSITY_FILE.is_file():
            return
        try:
            with open(CURIOSITY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._state = CuriosityState.from_dict(data)
            logger.info("Curiosity state loaded")
        except Exception as exc:
            logger.warning("Could not load curiosity state: %s", exc)

    def _save_state(self) -> None:
        """Persist curiosity state to file."""
        try:
            CURIOSITY_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = self._state.to_dict()
            tmp = CURIOSITY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
            tmp.replace(CURIOSITY_FILE)
        except Exception as exc:
            logger.warning("Could not save curiosity state: %s", exc)

    def _reset_hourly_counter(self) -> None:
        now = time.time()
        if now - self._state.hour_start >= 3600:
            self._state.questions_this_hour = 0
            self._state.hour_start = now

    def _can_ask_question(self) -> bool:
        self._reset_hourly_counter()
        with self._lock:
            now = time.time()
            if now - self._state.last_triggered < self._state.cooldown_sec:
                return False
            if self._state.questions_this_hour >= self._state.max_questions_per_hour:
                return False
            if self._state.pending_question is not None:
                return False
            return True

    def process_detections(self, detections: List[Dict[str, Any]], frame=None) -> Optional[str]:
        """Process new detections and potentially trigger curiosity."""
        if not self._can_ask_question():
            return None

        # Find unfamiliar objects (not in object memory)
        unfamiliar = []
        for det in detections:
            label = str(det.get("label", "")).lower()
            confidence = float(det.get("score", 0))
            familiar = det.get("familiar", False)

            if not familiar and confidence >= self._state.min_confidence:
                # Check if we've asked about this recently
                recent_memories = self._companion_memory.search(
                    query=label,
                    category=MemoryCategory.OBJECT,
                    limit=5
                )
                asked_recently = any(
                    label in m.content.lower() and
                    (time.time() - m.timestamp) < 3600
                    for m in recent_memories
                )
                if not asked_recently:
                    unfamiliar.append((label, confidence, det))

        if not unfamiliar:
            return None

        # Pick the most confident unfamiliar object
        unfamiliar.sort(key=lambda x: x[1], reverse=True)
        label, confidence, det = unfamiliar[0]

        # Generate a question
        question = self._generate_question(label, det)
        if not question:
            return None

        # Record the curiosity state
        with self._lock:
            self._state.pending_question = {
                "label": label,
                "confidence": confidence,
                "question": question,
                "timestamp": time.time(),
                "detection": det,
            }
            self._state.last_triggered = time.time()
            self._state.questions_this_hour += 1
            self._save_state()

        # Save to memory
        self._companion_memory.add(
            category=MemoryCategory.OBJECT,
            content=f"Curiosity triggered: noticed unfamiliar '{label}' ({confidence:.0%} confidence), asked: {question}",
            importance=MemoryImportance.MEDIUM,
            tags=["curiosity", label],
            metadata={"detection": det}
        )

        return question

    def _generate_question(self, label: str, detection: Dict[str, Any]) -> str:
        """Generate a natural curiosity question about an object."""
        position = detection.get("position", {})
        pos_desc = position.get("description", "in view")
        size = position.get("size", "unknown")

        templates = [
            f"I notice a {label} {pos_desc} - what is that?",
            f"There's a {label} {pos_desc}. I haven't seen one before - what's it called?",
            f"Hey, what's that {label} {pos_desc}? Looks interesting!",
            f"I spotted a {label} {pos_desc}. Mind telling me what it is?",
            f"That {label} {pos_desc} caught my attention. What is it?",
        ]

        # Add personality flavor
        if size in ("large", "medium"):
            templates.append(f"That {label} looks pretty {size}! What do you use it for?")

        return random.choice(templates)

    def handle_user_answer(self, answer: str) -> Optional[str]:
        """Process user's answer to a curiosity question."""
        with self._lock:
            pending = self._state.pending_question
            if not pending:
                return None

            label = pending["label"]
            detection = pending["detection"]
            self._state.pending_question = None
            self._save_state()

        # Extract object name from answer
        from desk_buddy.vision.object_memory import extract_object_name
        object_name = extract_object_name(answer)

        if not object_name:
            return "I'm not sure I caught that. What did you say it was?"

        # Learn the object
        frame = None  # Would need frame from camera for full learn
        box = detection.get("box", [])
        if frame is not None and box:
            from desk_buddy.vision.object_memory import crop_detection
            crop = crop_detection(frame, box)
            if crop is not None:
                self._object_memory.learn(object_name, crop, f"Taught by user: {answer}")

        # Save to companion memory
        self._companion_memory.add(
            category=MemoryCategory.TEACHING,
            content=f"User taught me: '{label}' is called '{object_name}'. Context: {answer}",
            importance=MemoryImportance.HIGH,
            tags=["teaching", "object", label, object_name],
            metadata={"original_label": label, "learned_name": object_name, "user_answer": answer}
        )

        # Generate acknowledgment
        responses = [
            f"Oh, it's a {object_name}! Thanks for teaching me. I'll remember that.",
            f"Got it - that's a {object_name}. Cool, thanks!",
            f"A {object_name}, huh? Nice! I've added it to my memory.",
            f"Thanks! So that's a {object_name}. I'm learning so much today.",
        ]
        return random.choice(responses)

    def has_pending_question(self) -> bool:
        with self._lock:
            return self._state.pending_question is not None

    def get_pending_question(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._state.pending_question

    def clear_pending(self) -> None:
        with self._lock:
            self._state.pending_question = None

    def suggest_follow_up(self, context: Dict[str, Any]) -> Optional[str]:
        """Generate a follow-up question about user's project or activity."""
        if not self._can_ask_question():
            return None

        project = context.get("current_project")
        if not project:
            return None

        # Check if we've asked about this project recently
        recent = self._companion_memory.search(
            query=project,
            category=MemoryCategory.PROJECT,
            limit=3
        )
        asked_recently = any(
            "follow" in m.content.lower() and
            (time.time() - m.timestamp) < 7200
            for m in recent
        )
        if asked_recently:
            return None

        follow_ups = [
            f"How's the {project} coming along?",
            f"Any progress on {project}?",
            f"Stuck on anything with {project}?",
            f"Need any help with {project}?",
            f"What's the next step for {project}?",
        ]

        question = random.choice(follow_ups)

        with self._lock:
            self._state.last_triggered = time.time()
            self._state.questions_this_hour += 1
            self._save_state()

        self._companion_memory.add(
            category=MemoryCategory.PROJECT,
            content=f"Follow-up question about {project}: {question}",
            importance=MemoryImportance.LOW,
            tags=["followup", "project", project],
        )

        return question

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "can_ask": self._can_ask_question(),
                "pending": self._state.pending_question is not None,
                "questions_this_hour": self._state.questions_this_hour,
                "cooldown_remaining": max(0, self._state.cooldown_sec - (time.time() - self._state.last_triggered)),
            }


_SHARED_CURIOSITY: Optional[CompanionCuriosity] = None
_SHARED_LOCK = threading.Lock()


def get_companion_curiosity() -> CompanionCuriosity:
    global _SHARED_CURIOSITY
    if _SHARED_CURIOSITY is None:
        with _SHARED_LOCK:
            if _SHARED_CURIOSITY is None:
                _SHARED_CURIOSITY = CompanionCuriosity()
    return _SHARED_CURIOSITY