"""Tests for routing live-camera questions without the LLM."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.main import DeskBuddy


class FakeCameraTools:
    def __init__(self):
        self.calls = []

    def execute(self, name, args, **_kwargs):
        self.calls.append((name, dict(args or {})))
        messages = {
            "find_objects_in_camera": "I found a cell phone near the right side.",
            "get_camera_snapshot": "Here is the latest camera image.",
            "get_camera_status": "The camera is running.",
            "open_camera": "The camera is running.",
            "close_camera": "The camera is closed.",
            "examine_camera_image": "I can see a cell phone on the desk.",
        }
        return {"ok": True, "message": messages.get(name, "")}


def make_buddy():
    buddy = DeskBuddy.__new__(DeskBuddy)
    buddy.camera_tools = FakeCameraTools()
    return buddy


def test_find_my_phone_is_a_visual_request():
    buddy = make_buddy()

    assert buddy._looks_like_visual_request("Can you find my phone?") is True
    assert buddy._looks_like_visual_request("where's my cup") is True
    assert buddy._looks_like_visual_request("do you see a cat") is True
    assert buddy._looks_like_visual_request("find my photos") is False
    assert buddy._looks_like_visual_request("search the web for a phone") is False


def test_extract_camera_object_strips_possessives():
    buddy = make_buddy()

    assert buddy._extract_camera_object("Can you find my phone?") == "phone"
    assert buddy._extract_camera_object("where's the tv") == "tv"
    assert buddy._extract_camera_object("do you see a cup") == "cup"


def test_camera_fallback_searches_for_the_named_object():
    buddy = make_buddy()

    answer = buddy._camera_fallback("Can you find my phone?")

    assert answer == "I found a cell phone near the right side."
    assert buddy.camera_tools.calls[0][0] == "find_objects_in_camera"
    assert buddy.camera_tools.calls[0][1]["object"] == "phone"


def test_camera_fallback_handles_status_and_scene_questions():
    buddy = make_buddy()

    assert "running" in buddy._camera_fallback("is the camera running?")
    assert buddy.camera_tools.calls[-1][0] == "get_camera_status"

    buddy._camera_fallback("what do you see?")
    assert buddy.camera_tools.calls[-1][0] == "examine_camera_image"


def test_camera_fallback_routes_attribute_questions_to_examine():
    buddy = make_buddy()

    buddy._camera_fallback("find something red")
    assert buddy.camera_tools.calls[-1][0] == "examine_camera_image"
    assert buddy.camera_tools.calls[-1][1]["question"] == (
        "Look for something red in the camera image and describe where it is."
    )


class _FakeGui:
    def __init__(self):
        self._object_detection_enabled = True
        self.opened = 0
        self.closed = 0
        self.calls = []

    def _ui_call(self, func, *args):
        self.calls.append((func.__name__, args))

    def _open_camera_window(self):
        self.opened += 1

    def _close_camera(self):
        self.closed += 1

    def _camera_status_dict(self):
        return {"state": "running", "running": True,
                "preview_open": True, "detail": ""}

    def _latest_detections(self):
        return [{"label": "cell phone", "score": 0.7,
                 "box": [0.6, 0.3, 0.8, 0.5]}]

    def _last_detection_age(self):
        return 0.2

    def _detection_stats(self):
        return {"model": "DEIMv2 DINOv3-S", "model_loaded": True,
                "inference_ms": 1800.0, "object_count": 1, "fps": 0.5}

    def _run_detection(self, frame, threshold=None):
        return [{"label": "cell phone", "score": 0.7,
                 "box": [0.6, 0.3, 0.8, 0.5]}], 1800.0


def test_gui_camera_host_exposes_live_state_and_controls():
    import numpy as np
    from desk_buddy_gui import GuiCameraHost

    gui = _FakeGui()
    host = GuiCameraHost(gui)

    assert host.camera_status()["running"] is True
    assert host.detection_enabled() is True
    assert host.latest_detections()[0]["label"] == "cell phone"
    assert host.detection_stats()["fps"] == 0.5
    assert host.run_detection(np.zeros((4, 4, 3), dtype=np.uint8))[0]["label"] == "cell phone"

    host.open_camera()
    host.close_camera()
    names = [name for name, _args in gui.calls]
    assert "_open_camera_window" in names
    assert "_close_camera" in names
