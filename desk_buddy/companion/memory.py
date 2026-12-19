"""Companion long-term memory system for Desk Buddy.

Stores memories with timestamps, importance levels, and categories:
- Conversations
- User teachings
- Projects
- Objects learned
- Events and accomplishments
- Previous activities and experiences

Memories are persisted to disk and survive restarts.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger

MEMORY_DIR = PROJECT_ROOT / "data" / "companion_memory"
MEMORY_FILE = MEMORY_DIR / "memories.json"

MAX_MEMORIES = 500


class MemoryCategory(Enum):
    CONVERSATION = "conversation"
    TEACHING = "teaching"
    PROJECT = "project"
    OBJECT = "object"
    EVENT = "event"
    ACTIVITY = "activity"
    ACHIEVEMENT = "achievement"
    FACT = "fact"
    PREFERENCE = "preference"


class MemoryImportance(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Memory:
    id: str
    category: str
    content: str
    importance: int
    timestamp: float
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "content": self.content,
            "importance": self.importance,
            "timestamp": self.timestamp,
            "tags": self.tags,
            "metadata": self.metadata,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Memory":
        return cls(
            id=data.get("id", ""),
            category=data.get("category", "conversation"),
            content=data.get("content", ""),
            importance=data.get("importance", 1),
            timestamp=data.get("timestamp", 0.0),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            access_count=data.get("access_count", 0),
            last_accessed=data.get("last_accessed", 0.0),
        )


def _now() -> float:
    return time.time()


def _new_id() -> str:
    return f"mem_{uuid.uuid4().hex}"


class CompanionMemoryStore:
    """Thread-safe, persisted companion memory with importance-based retention."""

    def __init__(self):
        self._lock = threading.RLock()
        self._memories: Dict[str, Memory] = {}
        self._loaded = False
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not MEMORY_FILE.is_file():
            return
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            items = data if isinstance(data, list) else data.get("memories", [])
            for item in items:
                mem = Memory.from_dict(item)
                self._memories[mem.id] = mem
            logger.info("Companion memory loaded: %d memories", len(self._memories))
        except Exception as exc:
            logger.warning("Could not load companion memory: %s", exc)

    def _save(self) -> None:
        try:
            payload = {
                "memories": [mem.to_dict() for mem in self._memories.values()]
            }
            tmp = MEMORY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1)
            tmp.replace(MEMORY_FILE)
        except Exception as exc:
            logger.warning("Could not save companion memory: %s", exc)

    def _enforce_cap(self) -> None:
        """Remove lowest-importance, oldest memories when over capacity."""
        if len(self._memories) <= MAX_MEMORIES:
            return
        sorted_memories = sorted(
            self._memories.values(),
            key=lambda m: (m.importance, m.last_accessed or m.timestamp),
        )
        to_remove = len(self._memories) - MAX_MEMORIES
        for mem in sorted_memories[:to_remove]:
            del self._memories[mem.id]
        logger.info("Memory cap enforced: removed %d oldest/least-important memories", to_remove)

    def add(
        self,
        category: MemoryCategory,
        content: str,
        importance: MemoryImportance = MemoryImportance.MEDIUM,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Memory:
        """Add a new memory."""
        self._load()
        with self._lock:
            mem = Memory(
                id=_new_id(),
                category=category.value,
                content=content,
                importance=importance.value,
                timestamp=_now(),
                tags=tags or [],
                metadata=metadata or {},
            )
            self._memories[mem.id] = mem
            self._enforce_cap()
            self._save()
            return mem

    def get(self, memory_id: str) -> Optional[Memory]:
        """Get a memory by ID and update access stats."""
        self._load()
        with self._lock:
            mem = self._memories.get(memory_id)
            if mem:
                mem.access_count += 1
                mem.last_accessed = _now()
                self._save()
            return mem

    def search(
        self,
        query: str = "",
        category: Optional[MemoryCategory] = None,
        min_importance: Optional[MemoryImportance] = None,
        tags: Optional[List[str]] = None,
        limit: int = 20,
    ) -> List[Memory]:
        """Search memories by content, category, importance, or tags."""
        self._load()
        with self._lock:
            results = list(self._memories.values())

            if query:
                q = query.lower()
                results = [
                    m for m in results
                    if q in m.content.lower() or any(q in t.lower() for t in m.tags)
                ]

            if category:
                results = [m for m in results if m.category == category.value]

            if min_importance:
                results = [m for m in results if m.importance >= min_importance.value]

            if tags:
                tag_set = set(t.lower() for t in tags)
                results = [
                    m for m in results
                    if tag_set & set(t.lower() for t in m.tags)
                ]

            results.sort(key=lambda m: (-m.importance, -m.timestamp))
            return results[:limit]

    def get_recent(self, limit: int = 10, category: Optional[MemoryCategory] = None) -> List[Memory]:
        """Get most recent memories."""
        self._load()
        with self._lock:
            results = list(self._memories.values())
            if category:
                results = [m for m in results if m.category == category.value]
            results.sort(key=lambda m: -m.timestamp)
            return results[:limit]

    def get_important(self, limit: int = 10, min_importance: MemoryImportance = MemoryImportance.HIGH) -> List[Memory]:
        """Get most important memories."""
        self._load()
        with self._lock:
            results = [
                m for m in self._memories.values()
                if m.importance >= min_importance.value
            ]
            results.sort(key=lambda m: (-m.importance, -m.timestamp))
            return results[:limit]

    def delete(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        self._load()
        with self._lock:
            if memory_id in self._memories:
                del self._memories[memory_id]
                self._save()
                return True
            return False

    def update_importance(self, memory_id: str, importance: MemoryImportance) -> bool:
        """Update a memory's importance level."""
        self._load()
        with self._lock:
            mem = self._memories.get(memory_id)
            if mem:
                mem.importance = importance.value
                self._save()
                return True
            return False

    def update_tags(self, memory_id: str, tags: List[str]) -> bool:
        """Update a memory's tags."""
        self._load()
        with self._lock:
            mem = self._memories.get(memory_id)
            if mem:
                mem.tags = tags
                self._save()
                return True
            return False

    def count(self) -> int:
        self._load()
        with self._lock:
            return len(self._memories)

    def stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        self._load()
        with self._lock:
            by_category: Dict[str, int] = {}
            by_importance: Dict[int, int] = {}
            for mem in self._memories.values():
                by_category[mem.category] = by_category.get(mem.category, 0) + 1
                by_importance[mem.importance] = by_importance.get(mem.importance, 0) + 1
            return {
                "total": len(self._memories),
                "by_category": by_category,
                "by_importance": {str(k): v for k, v in by_importance.items()},
                "capacity": MAX_MEMORIES,
            }

    def clear_category(self, category: MemoryCategory) -> int:
        """Clear all memories of a specific category."""
        self._load()
        with self._lock:
            to_delete = [mid for mid, m in self._memories.items() if m.category == category.value]
            for mid in to_delete:
                del self._memories[mid]
            self._save()
            return len(to_delete)


_SHARED_STORE: Optional[CompanionMemoryStore] = None
_SHARED_LOCK = threading.Lock()


def get_companion_memory() -> CompanionMemoryStore:
    global _SHARED_STORE
    if _SHARED_STORE is None:
        with _SHARED_LOCK:
            if _SHARED_STORE is None:
                _SHARED_STORE = CompanionMemoryStore()
    return _SHARED_STORE
