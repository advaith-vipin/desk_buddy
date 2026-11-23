"""Tests for the object memory store (no real model required)."""

from __future__ import annotations

import numpy as np
import pytest

from desk_buddy.vision.object_memory import (
    MAX_OBJECTS,
    MATCH_THRESHOLD,
    ObjectMemoryStore,
    extract_object_name,
    get_object_memory,
    MEMORY_FILE,
)


def _store() -> ObjectMemoryStore:
    # Start each test from a clean on-disk memory.
    if MEMORY_FILE.is_file():
        MEMORY_FILE.unlink()
    store = ObjectMemoryStore.__new__(ObjectMemoryStore)
    store.__init__()
    return store


def _crop(color) -> np.ndarray:
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    img[:] = color
    # Add a small gradient so different colors produce distinct embeddings.
    yy, xx = np.mgrid[0:60, 0:60]
    gradient = ((xx + yy) * 2).astype(np.uint8)[:, :, None]
    img = np.clip(img.astype(int) + gradient, 0, 255).astype(np.uint8)
    return img


def test_learn_and_recognize_same_object():
    store = _store()
    crop = _crop((40, 120, 200))
    obj = store.learn("my battery", crop, "a small battery")
    assert obj.name == "my battery"
    assert store.count() == 1

    match, score = store.recognize(_crop((40, 120, 200)))
    assert match is not None
    assert match.name == "my battery"
    assert score >= MATCH_THRESHOLD
    # Re-sighting updates last-seen / sightings, not a duplicate.
    assert store.count() == 1
    assert match.sightings == 2


def test_recognize_unfamiliar_returns_none():
    store = _store()
    store.learn("battery", _crop((40, 120, 200)))
    # A clearly different, noisy pattern should not match the battery.
    rng = np.random.default_rng(7)
    unfamiliar = rng.integers(0, 256, (60, 60, 3), dtype=np.uint8)
    match, score = store.recognize(unfamiliar)
    assert match is None
    assert score < MATCH_THRESHOLD


def test_fifo_eviction_at_twenty():
    store = _store()
    colors = [(i * 10 % 256, (i * 40) % 256, (i * 80) % 256) for i in range(35)]
    ids = []
    for i, c in enumerate(colors):
        obj = store.learn(f"obj {i}", _crop(c))
        ids.append(obj.id)
    assert store.count() == MAX_OBJECTS
    # 35 learned with a 20-object cap evicts the 15 least-recent (oldest).
    remaining = {o.id for o in store._objects.values()}
    assert set(ids[:15]).isdisjoint(remaining)
    assert set(ids[-20:]).issubset(remaining)


def test_extract_object_name():
    assert extract_object_name("That's a battery.") == "battery"
    assert extract_object_name("It's called a screwdriver.") == "screwdriver"
    assert extract_object_name("This is a plant.") == "plant"
    assert extract_object_name("a phone charger") == "phone charger"
    assert extract_object_name("battery") == "battery"
    assert extract_object_name("That's my charger") == "charger"
    assert extract_object_name("It's my phone") == "phone"
    assert extract_object_name("This is the tool") == "tool"
    assert extract_object_name("I think it is a thing") is None
    assert extract_object_name("") is None


def test_singleton_and_persistence_path():
    store = get_object_memory()
    assert store is get_object_memory()
    assert store.count() >= 0
