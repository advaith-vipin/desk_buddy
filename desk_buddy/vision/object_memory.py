"""Object memory: Desk Buddy remembers objects it learns.

Stores, per object:
  * name
  * cropped reference image
  * lightweight visual embedding (downsampled grayscale vector)
  * date learned and last seen

Maximum 20 individual objects. When full, the least-recently-seen object is
evicted (LRU). Seeing a known object again updates its last-seen time instead
of duplicating.

A learn can be staged (``begin_learn``) and either confirmed (``confirm_learn``)
or cancelled (``cancel_learn``) before anything is written.

Everything is saved locally under ``data/object_memory/`` and survives restarts.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger

MEMORY_DIR = PROJECT_ROOT / "data" / "object_memory"
CROP_DIR = MEMORY_DIR / "crops"
MEMORY_FILE = MEMORY_DIR / "memory.json"

MAX_OBJECTS = 20
# Cosine-similarity threshold: above this, a new crop is "the same" object.
MATCH_THRESHOLD = 0.72
# Embedding vector size (16x16 grayscale flattened).
EMBED_SIZE = 16


@dataclass
class ObjectMemory:
    id: str
    name: str
    description: str = ""
    embedding: Optional[List[float]] = None
    crop_path: str = ""
    date_learned: float = 0.0
    last_seen: float = 0.0
    sightings: int = 1


@dataclass
class PendingLearn:
    """A learn staged but not yet confirmed; can be cancelled."""

    token: str
    name: str
    description: str
    embedding: List[float]
    crop_path: str
    created_at: float


def _embedding_from_crop(crop: np.ndarray) -> List[float]:
    """Lightweight visual embedding: downsampled grayscale vector.

    No heavy model is loaded -- just a small normalised representation of the
    crop, fast enough for a Raspberry Pi 5.
    """
    if crop is None or crop.size == 0:
        return [0.0] * (EMBED_SIZE * EMBED_SIZE)
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    except Exception:
        gray = crop
    small = cv2.resize(gray, (EMBED_SIZE, EMBED_SIZE), interpolation=cv2.INTER_AREA)
    vec = small.astype(np.float32).flatten()
    # Center on the mean so the embedding reflects contrast/structure rather
    # than overall brightness, then L2-normalise.
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return [float(v) for v in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    av = np.array(a, dtype=np.float32)
    bv = np.array(b, dtype=np.float32)
    an = float(np.linalg.norm(av))
    bn = float(np.linalg.norm(bv))
    if an == 0 or bn == 0:
        return 0.0
    return float(np.dot(av, bv) / (an * bn))


def _now() -> float:
    return time.time()


def _new_id() -> str:
    return f"obj_{int(_now()*1000)}"


class ObjectMemoryStore:
    """Thread-safe, persisted object memory with a 20-object LRU cap.

    Supports staged learns that can be confirmed or cancelled before any
    write happens.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._objects: Dict[str, ObjectMemory] = {}
        self._pending: Dict[str, PendingLearn] = {}
        self._loaded = False
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        CROP_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- load/save
    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not MEMORY_FILE.is_file():
            return
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            items = data if isinstance(data, list) else data.get("objects", [])
            for item in items:
                obj = ObjectMemory(
                    id=str(item.get("id", _new_id())),
                    name=str(item.get("name", "object")),
                    description=str(item.get("description", "")),
                    embedding=item.get("embedding"),
                    crop_path=str(item.get("crop_path", "")),
                    date_learned=float(item.get("date_learned", 0.0) or 0.0),
                    last_seen=float(item.get("last_seen", 0.0) or 0.0),
                    sightings=int(item.get("sightings", 1) or 1),
                )
                self._objects[obj.id] = obj
            logger.info("Object memory loaded: %d objects", len(self._objects))
        except Exception as exc:
            logger.warning("Could not load object memory: %s", exc)

    def _save(self) -> None:
        try:
            payload = {
                "objects": [
                    {**asdict(o), "id": o.id} for o in self._objects.values()
                ]
            }
            tmp = MEMORY_FILE.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1)
            tmp.replace(MEMORY_FILE)
        except Exception as exc:
            logger.warning("Could not save object memory: %s", exc)

    # ---------------------------------------------------------------- recognition
    def recognize(self, crop: np.ndarray) -> Tuple[Optional[ObjectMemory], float]:
        """Return the best matching stored object, or None if unfamiliar."""
        self._load()
        with self._lock:
            if not self._objects:
                return None, 0.0
            embedding = _embedding_from_crop(crop)
            best_id: Optional[str] = None
            best_score = 0.0
            for obj in self._objects.values():
                if not obj.embedding:
                    continue
                score = _cosine(embedding, obj.embedding)
                if score > best_score:
                    best_score = score
                    best_id = obj.id
            if best_id is not None and best_score >= MATCH_THRESHOLD:
                obj = self._objects[best_id]
                obj.last_seen = _now()
                obj.sightings += 1
                self._save()
                return obj, best_score
            return None, best_score

    # ---------------------------------------------------------------- staged learn
    def begin_learn(
        self,
        name: str,
        crop: np.ndarray,
        description: str = "",
    ) -> str:
        """Stage a learn without saving. Returns a cancel token."""
        self._load()
        with self._lock:
            now = _now()
            embedding = _embedding_from_crop(crop)

            crop_path = ""
            try:
                if crop is not None and crop.size:
                    fname = f"{_new_id()}.jpg"
                    fpath = CROP_DIR / fname
                    ok, buf = cv2.imencode(
                        ".jpg",
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                    )
                    if ok:
                        fpath.write_bytes(buf.tobytes())
                        crop_path = str(fpath)
            except Exception as exc:
                logger.debug("Could not stage object crop: %s", exc)

            token = f"learn_{int(now*1000)}"
            self._pending[token] = PendingLearn(
                token=token,
                name=name.strip() or "object",
                description=description or "",
                embedding=embedding,
                crop_path=crop_path,
                created_at=now,
            )
            logger.debug("Staged learn %s (%s)", token, name)
            return token

    def confirm_learn(self, token: str) -> Optional[dict]:
        """Confirm a staged learn, evicting LRU if at cap. Returns the saved object or None."""
        self._load()
        with self._lock:
            pending = self._pending.pop(token, None)
            if pending is None:
                return None

            # Don't duplicate: refresh an existing same-name object instead of
            # adding a second entry.
            now = _now()
            for obj in self._objects.values():
                if obj.name == pending.name:
                    obj.last_seen = now
                    obj.sightings += 1
                    obj.description = pending.description or obj.description
                    obj.embedding = pending.embedding
                    obj.crop_path = pending.crop_path
                    self._save()
                    return {
                        "id": obj.id,
                        "name": obj.name,
                        "description": obj.description,
                        "count": len(self._objects),
                        "max": MAX_OBJECTS,
                        "refreshed": True,
                    }

            obj = ObjectMemory(
                id=_new_id(),
                name=pending.name,
                description=pending.description,
                embedding=pending.embedding,
                crop_path=pending.crop_path,
                date_learned=now,
                last_seen=now,
                sightings=1,
            )
            self._objects[obj.id] = obj

            # LRU cap: evict the least-recently-seen objects until under limit.
            if len(self._objects) > MAX_OBJECTS:
                ordered = sorted(
                    self._objects.values(), key=lambda o: o.last_seen
                )
                for old in ordered[: len(self._objects) - MAX_OBJECTS]:
                    self._forget_file(old)
                    del self._objects[old.id]
                logger.info(
                    "Object memory at cap (%d); evicted least-recent objects", MAX_OBJECTS
                )

            self._save()
            logger.info("Learned object %s (%s), total %d", obj.id, pending.name, len(self._objects))
            return {
                "id": obj.id,
                "name": obj.name,
                "description": obj.description,
                "count": len(self._objects),
                "max": MAX_OBJECTS,
                "refreshed": False,
            }

    def learn(self, name: str, crop: np.ndarray, description: str = "") -> ObjectMemory:
        """Save a user-taught object to object memory immediately.

        This is a convenience wrapper around begin_learn + confirm_learn for
        callers that don't need the staged (cancelable) learn flow. Returns the
        saved :class:`ObjectMemory`.
        """
        token = self.begin_learn(name, crop, description)
        saved = self.confirm_learn(token)
        if saved is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to confirm staged learn")
        self._load()
        with self._lock:
            return self._objects[str(saved["id"])]

    def cancel_learn(self, token: str) -> bool:
        """Cancel a staged learn and delete its staged crop. Returns True if cancelled."""
        self._load()
        with self._lock:
            pending = self._pending.pop(token, None)
            if pending is None:
                return False
            self._forget_file_obj(pending)
            logger.debug("Cancelled learn %s", token)
            return True

    @staticmethod
    def _forget_file_obj(pending: PendingLearn) -> None:
        try:
            if pending.crop_path and Path(pending.crop_path).is_file():
                Path(pending.crop_path).unlink()
        except Exception:
            pass

    def _forget_file(self, obj: ObjectMemory) -> None:
        try:
            if obj.crop_path and Path(obj.crop_path).is_file():
                Path(obj.crop_path).unlink()
        except Exception:
            pass

    # ---------------------------------------------------------------- delete
    def delete_memory(self, obj_id: str) -> bool:
        """Delete a saved object memory and its crop image."""
        self._load()
        with self._lock:
            obj = self._objects.pop(obj_id, None)
            if obj is None:
                return False
            self._forget_file(obj)
            self._save()
            logger.info("Deleted object memory %s (%s)", obj_id, obj.name)
            return True

    # ---------------------------------------------------------------- queries
    def list_memories(self) -> List[dict]:
        self._load()
        with self._lock:
            items = sorted(
                self._objects.values(), key=lambda o: o.last_seen, reverse=True
            )
            return [
                {
                    "id": o.id,
                    "name": o.name,
                    "description": o.description,
                    "date_learned": o.date_learned,
                    "last_seen": o.last_seen,
                    "sightings": o.sightings,
                    "crop_path": o.crop_path,
                }
                for o in items
            ]

    def count(self) -> int:
        self._load()
        with self._lock:
            return len(self._objects)

    def names(self) -> List[str]:
        """Known object names (for matching detections to individuals)."""
        self._load()
        with self._lock:
            return sorted({o.name for o in self._objects.values()})

    def pending_count(self) -> int:
        self._load()
        with self._lock:
            return len(self._pending)


_SHARED_STORE: Optional[ObjectMemoryStore] = None
_SHARED_LOCK = threading.Lock()


def get_object_memory() -> ObjectMemoryStore:
    global _SHARED_STORE
    if _SHARED_STORE is None:
        with _SHARED_LOCK:
            if _SHARED_STORE is None:
                _SHARED_STORE = ObjectMemoryStore()
    return _SHARED_STORE


def crop_detection(frame: np.ndarray, box: List[float]) -> Optional[np.ndarray]:
    """Crop a detection box from an RGB frame."""
    if frame is None or frame.size == 0 or not box or len(box) != 4:
        return None
    h, w = frame.shape[:2]
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    x1 = int(max(0, min(w, x1 * w if x1 <= 1.0 else x1)))
    y1 = int(max(0, min(h, y1 * h if y1 <= 1.0 else y1)))
    x2 = int(max(0, min(w, x2 * w if x2 <= 1.0 else x2)))
    y2 = int(max(0, min(h, y2 * h if y2 <= 1.0 else y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def extract_object_name(text: str) -> Optional[str]:
    """Extract only the object name from a natural answer.

    Handles: "That's a battery.", "It's called a screwdriver.",
    "This is a plant.", "a phone charger", "battery".
    Returns None when no clear name is found.
    """
    if not text:
        return None
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return None
    lowered = cleaned.lower()

    patterns = [
        r"^that's (?:a|an|my|the|your)\s+(.+?)\.?$",
        r"^that is (?:a|an|my|the|your)\s+(.+?)\.?$",
        r"^it's (?:called|a|an|my|the|your)\s+(.+?)\.?$",
        r"^it is (?:called|a|an|my|the|your)\s+(.+?)\.?$",
        r"^this is (?:a|an|my|the|your)\s+(.+?)\.?$",
        r"^this is an\s+(.+?)\.?$",
        r"^(?:a|an|my|the|your)\s+(.+?)\.?$",
    ]
    import re

    for pat in patterns:
        m = re.match(pat, lowered)
        if m:
            name = m.group(1).strip().rstrip(".")
            name = name.strip()
            for article in ("a ", "an ", "the "):
                if name.startswith(article):
                    name = name[len(article):]
                    break
            if name and name not in ("object", "thing", "it", "something"):
                return name
    # Fallback: last meaningful noun-like word(s).
    words = [w for w in lowered.split() if w not in ("that's", "that", "is", "it's", "it", "a", "an", "the", "this", "called", "i", "think", "maybe")]
    if words:
        candidate = " ".join(words[-2:])
        if candidate and candidate not in ("a", "an", "the", "object", "thing", "it", "something"):
            return candidate
    return None
