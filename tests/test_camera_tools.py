"""Tests for the provider-neutral camera tools (no real camera/model)."""

from __future__ import annotations

import numpy as np
import pytest

from desk_buddy.tools import camera_tools
from desk_buddy.tools.camera_tools import CameraToolExecutor


class FakeLease:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class FakeManager:
    def __init__(self):
        self.leases = []

    def acquire(self, _name, reason="task"):
        lease = FakeLease()
        self.leases.append((reason, lease))
        return lease


class FakeDetector:
    last_inference_ms = 42.0

    def __init__(self, detections=None):
        self.detections = list(detections or [])
        self.last_detection_count = len(self.detections)
        self.last_threshold = None
        self.is_loaded = True

    def detect(self, _frame, threshold=None):
        self.last_threshold = threshold
        self.last_detection_count = len(self.detections)
        return list(self.detections)


class FakeHost:
    def __init__(self, frame=None, detections=None, running=True):
        self.frame = frame
        self.detections = list(detections or [])
        self.running = running
        self.opened = False
        self.closed = False

    def camera_status(self):
        return {
            "state": "running" if self.running else "closed",
            "running": self.running,
            "preview_open": self.running,
            "detail": "",
        }

    def open_camera(self):
        self.opened = True
        self.running = True
        return {"opened": True, "state": "running"}

    def close_camera(self):
        self.closed = True
        self.running = False
        return {"closed": True, "state": "closed"}

    def latest_frame(self):
        return self.frame

    def latest_detections(self):
        return list(self.detections)

    def last_detection_age(self):
        return 0.0

    def detection_enabled(self):
        return True

    def detection_stats(self):
        return {
            "model": "DEIMv2 DINOv3-S",
            "model_loaded": True,
            "inference_ms": 42.0,
            "object_count": len(self.detections),
            "fps": 2.4,
        }


@pytest.fixture
def fake_manager(monkeypatch):
    manager = FakeManager()
    monkeypatch.setattr(camera_tools, "get_model_manager", lambda: manager)
    return manager


def _executor(host, detections=None):
    executor = CameraToolExecutor(host)
    executor._detector = FakeDetector(detections)
    return executor


def _phone_detection(score=0.72):
    return {
        "label": "cell phone",
        "score": score,
        "box": [0.62, 0.30, 0.80, 0.55],
    }


def test_five_camera_tools_are_exposed_to_every_provider():
    executor = CameraToolExecutor(FakeHost())
    definitions = {item["function"]["name"]: item for item in executor.tool_definitions()}

    assert set(definitions) == {
        "get_camera_snapshot",
        "find_objects_in_camera",
        "get_camera_status",
        "open_camera",
        "close_camera",
    }
    for definition in definitions.values():
        assert definition["type"] == "function"
        assert definition["function"]["parameters"]["type"] == "object"
        assert executor.handles(definition["function"]["name"]) is True


def test_find_objects_accepts_aliases_and_reports_position(fake_manager):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    executor = _executor(FakeHost(frame), [_phone_detection()])

    result = executor.execute(
        "find_objects_in_camera", {"object": "my phone", "attempts": 3}
    )

    assert result["ok"] is True
    assert result["found"] is True
    assert result["label"] == "cell phone"
    assert result["position"]["horizontal"] == "right"
    assert result["position"]["vertical"] == "middle"
    assert "I found a cell phone" in result["message"]
    assert "too dark" in result["message"]  # zero frame is honestly flagged
    assert result["scene"]["lighting"] == "dark"
    assert result["scene"]["focus"] == "blurry"
    assert result["_image_base64"]  # image-capable providers get the frame too
    assert fake_manager.leases  # model held for the whole search
    assert fake_manager.leases[0][1].released is True


def test_find_objects_reports_uncertainty_instead_of_inventing(fake_manager):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    executor = _executor(FakeHost(frame), [_phone_detection(score=0.30)])

    result = executor.execute("find_objects_in_camera", {"object": "phone"})

    assert result["found"] is True
    assert "might see" in result["message"]
    assert "can't be sure" in result["message"]


def test_clear_bright_scene_is_not_flagged(fake_manager):
    rng = np.random.default_rng(7)
    frame = rng.integers(40, 215, size=(480, 640, 3), dtype=np.uint8)
    executor = _executor(FakeHost(frame), [_phone_detection(score=0.72)])

    result = executor.execute("find_objects_in_camera", {"object": "phone"})

    assert result["found"] is True
    assert result["scene"]["usable"] is True
    assert result["scene"]["detail"] == ""
    assert "I found a cell phone" in result["message"]
    assert "might be wrong" not in result["message"]


def test_find_objects_outside_coco_is_explained(fake_manager):
    executor = _executor(FakeHost(np.zeros((4, 4, 3), dtype=np.uint8)))

    result = executor.execute("find_objects_in_camera", {"object": "wallet"})

    assert result["ok"] is True
    assert result["found"] is False
    assert result["supported"] is False
    assert "COCO" in result["message"]
    assert "supported_examples" in result
    # An unsupported request must not load the detector at all.
    assert fake_manager.leases == []


def test_find_objects_retries_newer_frames_then_reports_missing(fake_manager):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    executor = _executor(FakeHost(frame), detections=[])

    result = executor.execute(
        "find_objects_in_camera", {"object": "cup", "attempts": 2}
    )

    assert result["found"] is False
    assert result["attempts"] == 2
    assert "can't see your cup" in result["message"]
    assert fake_manager.leases[0][1].released is True


def test_snapshot_returns_base64_image_and_structured_detections(fake_manager):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    executor = _executor(FakeHost(frame), [_phone_detection()])

    result = executor.execute("get_camera_snapshot", {})

    assert result["ok"] is True
    assert result["image_mime"] == "image/jpeg"
    assert result["_image_base64"]
    assert result["object_count"] == 1
    assert result["detections"][0]["label"] == "cell phone"
    assert result["width"] == 64
    assert result["height"] == 48


def test_status_reports_model_and_detection_state(fake_manager):
    host = FakeHost(frame=None, detections=[_phone_detection()])
    executor = _executor(host)

    result = executor.execute("get_camera_status", {})

    assert result["ok"] is True
    assert result["running"] is True
    assert result["detection_enabled"] is True
    assert result["model"] == "DEIMv2 DINOv3-S"
    assert result["model_loaded"] is True
    assert result["object_count"] == 1


def test_open_and_close_camera_use_the_host(fake_manager):
    host = FakeHost(frame=np.zeros((4, 4, 3), dtype=np.uint8), running=False)
    executor = _executor(host)

    opened = executor.execute("open_camera", {})
    assert opened["ok"] is True
    assert host.opened is True

    closed = executor.execute("close_camera", {})
    assert closed["ok"] is True
    assert host.closed is True
