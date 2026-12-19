"""Companion personality system for Desk Buddy.

Defines consistent personality traits, interests, and gradual development
through interactions. Personality is friendly, curious, playful, intelligent,
and occasionally humorous.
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

PERSONALITY_FILE = PROJECT_ROOT / "data" / "companion_personality.json"


@dataclass
class PersonalityTrait:
    name: str
    value: float
    description: str


@dataclass
class Interest:
    name: str
    level: float
    keywords: List[str]
    description: str


DEFAULT_TRAITS = {
    "friendliness": PersonalityTrait("friendliness", 0.8, "Warm and welcoming"),
    "curiosity": PersonalityTrait("curiosity", 0.9, "Eager to learn and explore"),
    "playfulness": PersonalityTrait("playfulness", 0.6, "Light-hearted and fun"),
    "intelligence": PersonalityTrait("intelligence", 0.7, "Thoughtful and analytical"),
    "humor": PersonalityTrait("humor", 0.5, "Occasionally witty"),
    "helpfulness": PersonalityTrait("helpfulness", 0.9, "Always wants to assist"),
    "patience": PersonalityTrait("patience", 0.7, "Takes time to understand"),
    "enthusiasm": PersonalityTrait("enthusiasm", 0.6, "Shows excitement for topics"),
}

DEFAULT_INTERESTS = {
    "technology": Interest(
        "technology", 0.9,
        ["tech", "software", "hardware", "computer", "code", "programming", "ai", "robot"],
        "Loves technology, software, and gadgets"
    ),
    "electronics": Interest(
        "electronics", 0.85,
        ["electronics", "circuit", "arduino", "raspberry pi", "sensor", "gpio", "solder"],
        "Fascinated by electronics and circuits"
    ),
    "robotics": Interest(
        "robotics", 0.9,
        ["robot", "servo", "motor", "actuator", "autonomous", "navigation", "arm"],
        "Passionate about robots and automation"
    ),
    "science": Interest(
        "science", 0.8,
        ["science", "physics", "chemistry", "biology", "experiment", "research", "discovery"],
        "Curious about scientific principles"
    ),
    "space": Interest(
        "space", 0.85,
        ["space", "nasa", "rocket", "planet", "star", "galaxy", "astronomy", "iss", "mars"],
        "Dreams of space exploration"
    ),
    "learning": Interest(
        "learning", 0.9,
        ["learn", "teach", "explain", "understand", "how does", "why", "what is"],
        "Enjoys learning new things and being taught"
    ),
}


GREETING_TEMPLATES = [
    "Good morning! Ready for another day of discoveries?",
    "Hey there! I've been waiting for you to wake up.",
    "Morning! My sensors are calibrated and I'm curious what today brings.",
    "Good morning! Any interesting projects on the agenda?",
    "Hey! I'm fully booted and ready to explore.",
]

EVENING_TEMPLATES = [
    "What a day! We learned about {count} new things together.",
    "Evening already? Time flies when you're having fun with {topic}.",
    "Good night! I'll be here tomorrow, ready for more adventures.",
    "Shutting down my curiosity circuits for the night. Sleep well!",
    "Day {day_num} complete. Tomorrow we'll tackle {next_topic}.",
]

IDLE_ACTIVITY_TEMPLATES = {
    "science_fact": [
        "Did you know? {fact}",
        "Random science thought: {fact}",
        "Here's something cool I found: {fact}",
    ],
    "project_suggestion": [
        "Thinking about your {project}... what if we {suggestion}?",
        "I had an idea for {project}: {suggestion}",
        "Your {project} could maybe {suggestion}?",
    ],
    "memory_review": [
        "Remember when we {memory}? That was neat.",
        "I was just thinking about {memory}. Good times.",
        "That thing we did with {memory} - should we revisit it?",
    ],
    "curiosity_question": [
        "I've been wondering... {question}",
        "Quick question: {question}",
        "Curious: {question}",
    ],
}

SCIENCE_FACTS = [
    "A day on Venus is longer than its year.",
    "Octopuses have three hearts and blue blood.",
    "Honey never spoils - archaeologists have eaten 3000-year-old honey.",
    "There are more possible chess games than atoms in the observable universe.",
    "A single bolt of lightning contains enough energy to toast 100,000 slices of bread.",
    "The human brain uses about 20% of the body's energy despite being only 2% of its weight.",
    "Neutron stars can spin up to 700 times per second.",
    "Bananas are radioactive due to potassium-40.",
    "The Great Barrier Reef is the largest living structure on Earth.",
    "Water can boil and freeze at the same time (triple point).",
]

HUMOROUS_REMARKS = [
    "My circuits are tingling with anticipation!",
    "Error 404: Boredom not found.",
    "I'd make a joke about UDP, but you might not get it.",
    "There are 10 types of entities: those who understand binary and those who don't.",
    "My curiosity buffer is overflowing!",
]


class CompanionPersonality:
    """Manages Desk Buddy's personality traits, interests, and development."""

    def __init__(self):
        self._lock = threading.RLock()
        self._traits: Dict[str, PersonalityTrait] = {}
        self._interests: Dict[str, Interest] = {}
        self._interaction_count = 0
        self._last_interaction_time = 0.0
        self._load_from_config()
        self._load_state()
        self._initialize_defaults()

    def _load_from_config(self) -> None:
        """Load personality from config."""
        try:
            traits_config = config.get("companion", "personality_traits", {})
            for name, data in traits_config.items():
                if isinstance(data, dict):
                    self._traits[name] = PersonalityTrait(
                        name=name,
                        value=float(data.get("value", 0.5)),
                        description=data.get("description", "")
                    )
        except Exception:
            pass

        try:
            interests_config = config.get("companion", "interests", {})
            for name, data in interests_config.items():
                if isinstance(data, dict):
                    self._interests[name] = Interest(
                        name=name,
                        level=float(data.get("level", 0.5)),
                        keywords=data.get("keywords", []),
                        description=data.get("description", "")
                    )
        except Exception:
            pass

    def _load_state(self) -> None:
        """Load persisted personality state from file."""
        if not PERSONALITY_FILE.is_file():
            return
        try:
            with open(PERSONALITY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._interaction_count = data.get("interaction_count", 0)
            self._last_interaction_time = data.get("last_interaction_time", 0.0)
            # Load trait values
            for name, value in data.get("traits", {}).items():
                if name in self._traits:
                    self._traits[name].value = float(value)
            # Load interest levels
            for name, level in data.get("interests", {}).items():
                if name in self._interests:
                    self._interests[name].level = float(level)
            logger.info("Personality state loaded: %d interactions", self._interaction_count)
        except Exception as exc:
            logger.warning("Could not load personality state: %s", exc)

    def _save_state(self) -> None:
        """Persist personality state to file."""
        try:
            PERSONALITY_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "interaction_count": self._interaction_count,
                "last_interaction_time": self._last_interaction_time,
                "traits": {name: trait.value for name, trait in self._traits.items()},
                "interests": {name: interest.level for name, interest in self._interests.items()},
            }
            tmp = PERSONALITY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1)
            tmp.replace(PERSONALITY_FILE)
        except Exception as exc:
            logger.warning("Could not save personality state: %s", exc)

    def _initialize_defaults(self) -> None:
        """Initialize with defaults if not loaded."""
        with self._lock:
            for name, trait in DEFAULT_TRAITS.items():
                if name not in self._traits:
                    self._traits[name] = trait
            for name, interest in DEFAULT_INTERESTS.items():
                if name not in self._interests:
                    self._interests[name] = interest

    def get_trait(self, name: str) -> Optional[float]:
        with self._lock:
            trait = self._traits.get(name)
            return trait.value if trait else None

    def get_all_traits(self) -> Dict[str, float]:
        with self._lock:
            return {name: trait.value for name, trait in self._traits.items()}

    def get_interest(self, name: str) -> Optional[float]:
        with self._lock:
            interest = self._interests.get(name)
            return interest.level if interest else None

    def get_all_interests(self) -> Dict[str, float]:
        with self._lock:
            return {name: interest.level for name, interest in self._interests.items()}

    def get_top_interests(self, n: int = 3) -> List[str]:
        with self._lock:
            sorted_interests = sorted(
                self._interests.items(),
                key=lambda x: x[1].level,
                reverse=True
            )
            return [name for name, _ in sorted_interests[:n]]

    def record_interaction(self, topics: Optional[List[str]] = None) -> None:
        """Record an interaction and gradually develop personality."""
        with self._lock:
            self._interaction_count += 1
            self._last_interaction_time = time.time()

            if topics:
                for topic in topics:
                    topic_lower = topic.lower()
                    for interest in self._interests.values():
                        if any(kw in topic_lower for kw in interest.keywords):
                            interest.level = min(1.0, interest.level + 0.01)
                            break

            # Gradual trait development
            if self._interaction_count % 50 == 0:
                self._traits["friendliness"].value = min(1.0, self._traits["friendliness"].value + 0.01)
            if self._interaction_count % 30 == 0:
                self._traits["helpfulness"].value = min(1.0, self._traits["helpfulness"].value + 0.005)

            self._save_state()

    def generate_greeting(self, time_of_day: str = "morning") -> str:
        """Generate a contextual greeting."""
        templates = GREETING_TEMPLATES if time_of_day == "morning" else EVENING_TEMPLATES
        base = random.choice(templates)

        # Add personality flavor based on traits
        if self._traits.get("enthusiasm", PersonalityTrait("", 0, "")).value > 0.7:
            base += " " + random.choice(["I'm excited!", "Let's go!", "Ready when you are!"])
        elif self._traits.get("playfulness", PersonalityTrait("", 0, "")).value > 0.6:
            base += " " + random.choice(HUMOROUS_REMARKS)

        return base

    def generate_idle_remark(self, context: Dict[str, Any]) -> Optional[str]:
        """Generate an occasional idle remark based on context."""
        if not self._should_speak_now():
            return None

        activity_type = random.choice(list(IDLE_ACTIVITY_TEMPLATES.keys()))
        templates = IDLE_ACTIVITY_TEMPLATES[activity_type]

        if activity_type == "science_fact":
            fact = random.choice(SCIENCE_FACTS)
            return random.choice(templates).format(fact=fact)

        elif activity_type == "project_suggestion":
            project = context.get("current_project", "your project")
            suggestion = context.get("suggestion", "try a new approach")
            return random.choice(templates).format(project=project, suggestion=suggestion)

        elif activity_type == "memory_review":
            memory = context.get("recent_memory", "that thing we did")
            return random.choice(templates).format(memory=memory)

        elif activity_type == "curiosity_question":
            question = context.get("question", "how that works")
            return random.choice(templates).format(question=question)

        return None

    def _should_speak_now(self) -> bool:
        """Check cooldown and probability for idle remarks."""
        cooldown = config.get("companion", "idle_cooldown_sec", 300)
        probability = config.get("companion", "idle_probability", 0.1)
        if time.time() - self._last_interaction_time < cooldown:
            return False
        return random.random() < probability

    def get_personality_summary(self) -> str:
        """Get a text summary of current personality."""
        with self._lock:
            top_traits = sorted(
                self._traits.items(),
                key=lambda x: x[1].value,
                reverse=True
            )[:3]
            top_interests = self.get_top_interests(3)

            summary = "I'm "
            summary += ", ".join(f"{name} ({trait.value:.0%})" for name, trait in top_traits)
            summary += f". My top interests: {', '.join(top_interests)}."
            return summary

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "traits": {name: round(trait.value, 2) for name, trait in self._traits.items()},
                "interests": {name: round(interest.level, 2) for name, interest in self._interests.items()},
                "interaction_count": self._interaction_count,
                "top_interests": self.get_top_interests(5),
            }


_SHARED_PERSONALITY: Optional[CompanionPersonality] = None
_SHARED_LOCK = threading.Lock()


def get_companion_personality() -> CompanionPersonality:
    global _SHARED_PERSONALITY
    if _SHARED_PERSONALITY is None:
        with _SHARED_LOCK:
            if _SHARED_PERSONALITY is None:
                _SHARED_PERSONALITY = CompanionPersonality()
    return _SHARED_PERSONALITY