"""Tests for the centralized, ref-counted model lifecycle manager."""

from __future__ import annotations

import threading
import time

import pytest

from desk_buddy.models.manager import (
    ModelLoadError,
    ModelManager,
    MODEL_DEIMV2,
    get_model_manager,
)


class _FakeModel:
    def __init__(self):
        self.unloaded = False


def test_counted_leases_keep_a_model_loaded_until_last_release():
    manager = ModelManager()
    loads = []
    manager.register(
        "fake",
        lambda: loads.append("load") or _FakeModel(),
        lambda value: setattr(value, "unloaded", True),
        "Fake model",
    )

    first = manager.acquire("fake", "live detection")
    second = manager.acquire("fake", "search: phone")

    assert len(loads) == 1
    assert first.value is second.value
    assert manager.is_loaded("fake") is True
    status = manager.status()[0]
    assert status["leases"] == 2
    assert "live detection" in status["reasons"]
    assert "search: phone" in status["reasons"]

    first.release()
    assert manager.is_loaded("fake") is True

    second.release()
    assert manager.is_loaded("fake") is False
    assert manager.status()[0]["state"] == "unloaded"


def test_idle_unload_grace_waits_then_unloads():
    manager = ModelManager()
    value = _FakeModel()
    manager.register(
        "fake", lambda: value, lambda item: setattr(item, "unloaded", True),
        "Fake model", idle_unload_sec=0.15,
    )

    lease = manager.acquire("fake", "chat")
    lease.release()

    assert manager.is_loaded("fake") is True
    deadline = time.monotonic() + 2.0
    while manager.is_loaded("fake") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert manager.is_loaded("fake") is False
    assert value.unloaded is True


def test_new_lease_cancels_pending_idle_unload():
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake",
                     idle_unload_sec=0.2)

    lease = manager.acquire("fake", "chat")
    lease.release()
    time.sleep(0.05)
    lease = manager.acquire("fake", "chat")
    time.sleep(0.3)

    assert manager.is_loaded("fake") is True
    lease.release()


def test_failed_load_is_reported_and_cooled_down():
    manager = ModelManager()
    calls = []

    def failing_loader():
        calls.append(1)
        raise RuntimeError("model files missing")

    manager.register("fake", failing_loader, description="Fake",
                     retry_cooldown_sec=30.0)

    with pytest.raises(ModelLoadError):
        manager.acquire("fake", "test")
    with pytest.raises(ModelLoadError):
        manager.acquire("fake", "test")

    assert len(calls) == 1  # failure cooldown prevented a retry storm
    status = manager.status()[0]
    assert status["state"] == "failed"
    assert "missing" in status["error"]


def test_unload_respects_active_lease_unless_forced():
    manager = ModelManager()
    value = _FakeModel()
    manager.register("fake", lambda: value,
                     lambda item: setattr(item, "unloaded", True), "Fake")

    lease = manager.acquire("fake", "task")
    assert manager.unload("fake") is False
    assert manager.is_loaded("fake") is True

    assert manager.unload("fake", force=True) is True
    assert value.unloaded is True
    lease.release()  # must not corrupt state after a forced unload


def test_manager_registers_core_models():
    manager = get_model_manager()
    names = {item["name"] for item in manager.status()}
    assert MODEL_DEIMV2 in names
    assert "face_recognition" in names
    assert "llm" in names


def test_status_text_reports_state_and_reasons():
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake model",
                     idle_unload_sec=5.0)
    lease = manager.acquire("fake", "camera preview")
    try:
        text = manager.status_text()
        assert "Fake model: loaded" in text
        assert "camera preview" in text
    finally:
        lease.release()


def test_heavyweight_loads_are_serialised():
    manager = ModelManager()
    active = 0
    max_active = 0
    lock = threading.Lock()

    def loader():
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return _FakeModel()

    manager.register("one", loader, description="One")
    manager.register("two", loader, description="Two")

    threads = [
        threading.Thread(target=lambda name=name: manager.acquire(name, "test").release())
        for name in ("one", "two")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)

    assert max_active == 1
    assert manager.is_loaded("one") is False
    assert manager.is_loaded("two") is False


def test_memory_status_reports_ram_and_rss():
    manager = ModelManager()
    info = manager.memory_status()
    assert "free_ram_mb" in info
    assert "process_rss_mb" in info
    assert "loaded_models_mb" in info
    assert "low_watermark_mb" in info


def test_model_memory_mb_zero_when_unloaded():
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake model")
    assert manager.model_memory_mb("fake") == 0.0
    assert manager.model_memory_mb("missing") == 0.0


def test_model_memory_mb_recorded_after_load():
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake model")
    lease = manager.acquire("fake", "test")
    try:
        mem = manager.model_memory_mb("fake")
        assert isinstance(mem, float) and mem >= 0.0
    finally:
        lease.release()


def test_ensure_ram_for_does_not_unload_active_model(monkeypatch):
    import desk_buddy.models.manager as mm
    monkeypatch.setattr(mm, "_free_ram_mb", lambda: 10.0)
    manager = ModelManager()
    manager.register("keep", _FakeModel, description="Keep me")
    manager.register("idle", _FakeModel, description="Idle one")
    lease = manager.acquire("keep", "active task")
    try:
        unloaded = manager.ensure_ram_for("keep")
        # "keep" is active, so nothing should be unloaded for it.
        assert "keep" not in unloaded
        assert manager.is_loaded("keep") is True
    finally:
        lease.release()


def test_ensure_ram_for_unloads_idle_models_first(monkeypatch):
    import desk_buddy.models.manager as mm
    monkeypatch.setattr(mm, "_free_ram_mb", lambda: 10.0)
    manager = ModelManager()
    unload_calls = []
    # idle_unload_sec keeps it resident after release so ensure_ram_for can
    # see it as idle-but-loaded.  Use a long grace so the timer cannot fire
    # mid-test.
    manager.register("idle_a", lambda: _FakeModel(),
                     lambda v: unload_calls.append("a"),
                     description="Idle A", idle_unload_sec=60.0)
    manager.register("target", _FakeModel, description="Target to load")
    # Load the idle model then release it so it is idle and resident.
    manager.acquire("idle_a", "a").release()
    assert manager.is_loaded("idle_a") is True
    # Low RAM: ensure_ram_for unloads idle models to make room.
    unloaded = manager.ensure_ram_for("target")
    assert manager.is_loaded("target") is False  # never loaded by ensure_ram_for
    assert "target" not in unloaded
    assert "idle_a" in unloaded
    assert manager.is_loaded("idle_a") is False


def test_ensure_ram_for_noop_when_ram_is_sufficient(monkeypatch):
    import desk_buddy.models.manager as mm
    monkeypatch.setattr(mm, "_free_ram_mb", lambda: 9000.0)
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake model")
    unloaded = manager.ensure_ram_for("fake")
    assert unloaded == []


def test_acquire_records_memory_and_status_includes_memory_mb():
    manager = ModelManager()
    manager.register("fake", _FakeModel, description="Fake model")
    lease = manager.acquire("fake", "test")
    try:
        status = {item["name"]: item for item in manager.status()}
        assert "memory_mb" in status["fake"]
    finally:
        lease.release()


def test_deimv2_core_model_is_x_description():
    manager = get_model_manager()
    items = {item["name"]: item for item in manager.status()}
    assert MODEL_DEIMV2 in items
    assert "DEIMv2 DINOv3-X" in items[MODEL_DEIMV2]["description"]
