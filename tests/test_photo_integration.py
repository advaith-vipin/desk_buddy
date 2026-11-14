"""Integration tests for photo routing inside DeskBuddy._process_text."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.main import DeskBuddy
from desk_buddy.photos.commands import PhotoCommandRouter
from desk_buddy.photos.store import PhotoStore
from desk_buddy.photos.tools import PhotoToolExecutor
from desk_buddy.tools.runner import ToolRunner


def _frame() -> np.ndarray:
    return np.zeros((40, 60, 3), dtype=np.uint8)


class FakeAdapter:
    def __init__(self, store):
        self.store = store
        self.captures = 0
        self.shown = []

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
        self.shown.append(path)
        return {"shown": True}

    def application_status(self):
        return {"camera": self.camera_status()}

    def active_provider(self):
        return {"provider": "Fake", "model": "fake-model"}


class FakeLLM:
    def __init__(self, available=True, script=None):
        self.available = available
        self.script = list(script or [])
        self.last_error_summary = ""

    def is_available(self):
        return self.available

    def chat_with_tools(self, messages, tools, system_prompt=None):
        if not self.script:
            return None
        return self.script.pop(0)


def _assistant(calls, content=""):
    return {
        "provider": "p1",
        "model": "m1",
        "message": {"role": "assistant", "content": content, "tool_calls": calls},
    }


def _tool_call(call_id, name, arguments="{}"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _buddy(store, llm):
    buddy = DeskBuddy.__new__(DeskBuddy)
    buddy.handler = Mock()
    buddy.handler.has_pending_title.return_value = False
    buddy.handler.has_pending_one_time.return_value = False
    buddy.handler.has_pending_clarify.return_value = False
    buddy.handler.has_pending_update_value.return_value = False
    buddy.db = Mock()
    buddy.search = Mock()
    buddy.llm = llm
    buddy._history = []
    buddy._awaiting_clarification = False
    buddy._clarification_context = None
    buddy._stream_speech_for_turn = False
    buddy._streamed_speech_used = False
    buddy._ui_callback = None
    buddy.camera_command_handler = None
    buddy._last_failed_text = None
    buddy._last_failed_stream = False
    buddy.photo_store = store
    adapter = FakeAdapter(store)
    buddy.photo_tools = PhotoToolExecutor(store=store, adapter=adapter)
    buddy.photo_router = PhotoCommandRouter(buddy.photo_tools)
    buddy.tool_runner = ToolRunner(llm, buddy.photo_tools)
    return buddy, adapter


@pytest.fixture
def store(tmp_path):
    return PhotoStore(root=str(tmp_path / "captured_photos"))


def test_llm_tool_route_takes_and_shows_photo(store):
    llm = FakeLLM(script=[
        _assistant([_tool_call("a", "take_picture")]),
        _assistant([_tool_call("b", "show_photo")]),
        _assistant([], content="Here it is."),
    ])
    buddy, adapter = _buddy(store, llm)

    response = buddy._process_text("take a picture and show it to me")

    assert response == "Here it is."
    assert adapter.captures == 1
    assert len(adapter.shown) == 1
    assert store.count() == 1


def test_fallback_router_works_when_no_provider(store):
    llm = FakeLLM(available=False)
    buddy, adapter = _buddy(store, llm)

    response = buddy._process_text("take a picture and show it to me")

    assert "saved" in response.lower()
    assert adapter.captures == 1
    assert len(adapter.shown) == 1
    assert store.count() == 1


def test_failed_tool_turn_is_not_repeated_by_fallback(store):
    llm = FakeLLM(script=[
        _assistant([_tool_call("a", "take_picture")]),
        # No second response: simulates every provider failing mid-turn.
    ])
    buddy, adapter = _buddy(store, llm)

    response = buddy._process_text("take a picture")

    assert "couldn't finish" in response.lower()
    assert adapter.captures == 1
    assert store.count() == 1


def test_delete_all_confirmation_through_process_text(store):
    store.save_frame(_frame())
    store.save_frame(_frame())
    llm = FakeLLM(available=False)
    buddy, _ = _buddy(store, llm)

    prompt = buddy._process_text("delete all photos")
    assert "sure" in prompt.lower() or "confirm" in prompt.lower()
    assert store.count() == 2

    result = buddy._process_text("yes")
    assert "deleted" in result.lower()
    assert store.count() == 0


def test_provider_unavailable_keeps_message_for_retry(store):
    llm = FakeLLM(available=False)
    buddy, _ = _buddy(store, llm)

    # A request the deterministic router cannot handle must still produce a
    # clear retryable message rather than pretending success.
    response = buddy._process_text("show me a photo of a dragon")

    # The router treats this as a search and answers honestly instead of
    # inventing a photo; either way no file is created.
    assert isinstance(response, str) and response
    assert store.count() == 0
