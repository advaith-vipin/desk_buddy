"""Tests for the LLM <-> tool loop: history, dedup and real tool results."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.photos.store import PhotoStore
from desk_buddy.photos.tools import PhotoToolExecutor
from desk_buddy.tools.runner import ToolRunner, summarize_tool_result


def _frame() -> np.ndarray:
    return np.zeros((40, 60, 3), dtype=np.uint8)


class FakeAdapter:
    def __init__(self, store):
        self.store = store
        self.captures = 0

    def capture(self):
        self.captures += 1
        return self.store.save_frame(_frame())

    def open_camera(self):
        return {"opened": True}

    def close_camera(self):
        return {"closed": True}

    def camera_status(self):
        return {"state": "running", "running": True}

    def show_photo(self, path):
        return {"shown": True}

    def application_status(self):
        return {"camera": self.camera_status()}

    def active_provider(self):
        return {"provider": "Fake", "model": "fake-model"}


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.tools_seen = []
        self.last_error_summary = ""

    def chat_with_tools(self, messages, tools, system_prompt=None):
        self.calls.append([dict(message) for message in messages])
        self.tools_seen.append([
            str((item.get("function") or {}).get("name") or "")
            for item in (tools or [])
        ])
        if not self.script:
            return None
        return self.script.pop(0)


def _tool_call(call_id, name, arguments="{}"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _assistant(calls, content=""):
    return {
        "provider": "p1",
        "model": "m1",
        "message": {"role": "assistant", "content": content, "tool_calls": calls},
    }


@pytest.fixture
def store(tmp_path):
    return PhotoStore(root=str(tmp_path / "captured_photos"))


def test_duplicate_tool_calls_are_not_executed_twice(store):
    adapter = FakeAdapter(store)
    executor = PhotoToolExecutor(store=store, adapter=adapter)
    llm = ScriptedLLM([
        _assistant([
            _tool_call("a", "take_picture"),
            _tool_call("b", "take_picture"),
        ]),
        _assistant([], content="Done."),
    ])
    runner = ToolRunner(llm, executor)

    result = runner.run("take two pictures", [{"role": "user", "content": "x"}])

    assert result.ok is True
    assert result.text == "Done."
    assert adapter.captures == 1
    assert store.count() == 1
    assert len(result.tool_results) == 2
    assert result.tool_results[1]["result"]["deduplicated"] is True


def test_tool_results_are_preserved_across_llm_calls(store):
    adapter = FakeAdapter(store)
    executor = PhotoToolExecutor(store=store, adapter=adapter)
    llm = ScriptedLLM([
        _assistant([_tool_call("a", "take_picture")]),
        _assistant([], content="Saved it."),
    ])
    runner = ToolRunner(llm, executor)

    result = runner.run("take a picture", [{"role": "user", "content": "x"}])

    assert result.ok is True
    second_call = llm.calls[1]
    assert any(message.get("role") == "tool" for message in second_call)
    assistant_with_calls = [
        message
        for message in second_call
        if message.get("role") == "assistant" and message.get("tool_calls")
    ]
    assert assistant_with_calls
    assert assistant_with_calls[0]["tool_calls"][0]["id"] == "a"


def test_empty_final_text_uses_real_tool_result(store):
    adapter = FakeAdapter(store)
    executor = PhotoToolExecutor(store=store, adapter=adapter)
    llm = ScriptedLLM([
        _assistant([_tool_call("a", "take_picture")]),
        _assistant([], content=""),
    ])
    runner = ToolRunner(llm, executor)

    result = runner.run("take a picture", [{"role": "user", "content": "x"}])

    assert result.ok is True
    assert "photo saved" in result.text.lower()
    assert store.count() == 1


def test_all_providers_down_reports_error(store):
    executor = PhotoToolExecutor(store=store, adapter=FakeAdapter(store))
    llm = ScriptedLLM([])
    runner = ToolRunner(llm, executor)

    result = runner.run("take a picture", [{"role": "user", "content": "x"}])

    assert result.ok is False
    assert "unavailable" in result.error.lower()


def test_summary_for_count_and_latest():
    assert "3" in summarize_tool_result(
        "get_photo_count", {"ok": True, "count": 3}
    )
    assert "photo.jpg" in summarize_tool_result(
        "get_latest_photo",
        {"ok": True, "photo": {"filename": "photo.jpg", "capture_time": "now"}},
    )


class FakeCameraExecutor:
    """Camera executor double: no camera or model is ever touched."""

    TOOL_NAMES = (
        "get_camera_snapshot",
        "find_objects_in_camera",
        "get_camera_status",
        "open_camera",
        "close_camera",
    )

    def __init__(self):
        self.executed = []

    def handles(self, name):
        return name in self.TOOL_NAMES

    def tool_definitions(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "fake camera tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in self.TOOL_NAMES
        ]

    def execute(self, name, args, user_message="", call_id=None):
        self.executed.append((name, args, call_id))
        return {
            "ok": True,
            "message": "I found a cell phone near the right side.",
            "detections": [{"label": "cell phone", "score": 0.8,
                            "box": [0.6, 0.3, 0.8, 0.5]}],
            "_image_base64": "ZmFrZS1pbWFnZQ==",
        }


def test_camera_tools_are_available_and_win_name_collisions(store):
    camera = FakeCameraExecutor()
    executor = PhotoToolExecutor(store=store, adapter=FakeAdapter(store))
    runner = ToolRunner(ScriptedLLM([]), executor, camera_executor=camera)

    definitions = runner._tool_definitions(
        include_photos=True, include_web=False, include_camera=True
    )
    names = [item["function"]["name"] for item in definitions]

    assert set(FakeCameraExecutor.TOOL_NAMES) <= set(names)
    # open_camera/close_camera/get_camera_status also exist in the photo tool
    # set; the camera definition must be the only one kept.
    assert names.count("open_camera") == 1
    assert names.count("close_camera") == 1
    assert names.count("get_camera_status") == 1
    camera_definition = next(
        item for item in definitions if item["function"]["name"] == "open_camera"
    )
    assert camera_definition["function"]["description"] == "fake camera tool"


def test_camera_tool_runs_through_the_provider_loop(store):
    camera = FakeCameraExecutor()
    executor = PhotoToolExecutor(store=store, adapter=FakeAdapter(store))
    llm = ScriptedLLM([
        _assistant([_tool_call("cam1", "find_objects_in_camera",
                               '{"object": "phone"}')]),
        _assistant([], content="Yes, it's on the right."),
    ])
    runner = ToolRunner(llm, executor, camera_executor=camera)

    result = runner.run(
        "can you find my phone?", [{"role": "user", "content": "x"}]
    )

    assert result.ok is True
    assert result.text == "Yes, it's on the right."
    assert camera.executed == [
        ("find_objects_in_camera", {"object": "phone"}, "cam1")
    ]

    # The image payload is moved out of the JSON tool content and attached as
    # an image message for image-capable providers.
    tool_message = next(
        message for message in llm.calls[1] if message.get("role") == "tool"
    )
    assert "_image_base64" not in tool_message["content"]
    assert tool_message["images"] == ["ZmFrZS1pbWFnZQ=="]
    assert "cell phone" in tool_message["content"]


def test_camera_tools_can_be_disabled_per_request(store):
    camera = FakeCameraExecutor()
    executor = PhotoToolExecutor(store=store, adapter=FakeAdapter(store))
    llm = ScriptedLLM([
        _assistant([_tool_call("cam1", "get_camera_snapshot")]),
        _assistant([], content="No camera for this one."),
    ])
    runner = ToolRunner(llm, executor, camera_executor=camera)

    result = runner.run(
        "take a picture", [{"role": "user", "content": "x"}],
        include_camera=False,
    )

    assert result.ok is True
    assert camera.executed == []
    # get_camera_snapshot is provided only by the camera executor, so it must
    # be absent when camera tools are disabled.
    assert "get_camera_snapshot" not in llm.tools_seen[0]
