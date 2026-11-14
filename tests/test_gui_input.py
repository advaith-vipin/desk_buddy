"""GUI text-input serialization and live reply streaming (no Tk root needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import desk_buddy_gui
from desk_buddy_gui import DeskBuddyGUI


class FakeWidget:
    def __init__(self, text: str = ""):
        self.state = "normal"
        self.text = text
        self.inserts = []
        self.focused = False
        self.seen = False

    def config(self, **kwargs):
        if "state" in kwargs:
            self.state = kwargs["state"]

    def insert(self, index, text, tag=None):
        self.inserts.append((text, tag))

    def delete(self, *args):
        self.text = ""

    def get(self, *args):
        return self.text

    def see(self, *args):
        self.seen = True

    def focus_set(self):
        self.focused = True


class FakeVar:
    def __init__(self):
        self.value = ""

    def set(self, value):
        self.value = value


def make_gui():
    gui = DeskBuddyGUI.__new__(DeskBuddyGUI)
    gui.conversation = FakeWidget()
    gui.send_btn = FakeWidget()
    gui.text_input = FakeWidget()
    gui.start_btn = FakeWidget()
    gui.retry_btn = FakeWidget()
    gui.status_var = FakeVar()
    gui._text_turn_active = False
    gui._streaming_reply = False
    gui._shutting_down = False
    gui._listening = False
    return gui


def test_streamed_tokens_are_shown_once_and_finalized():
    gui = make_gui()

    gui._append_token("Hello")
    gui._append_token(" world")

    assert gui._streaming_reply is True
    assert gui.conversation.inserts == [
        ("Desk Buddy: ", "buddy"),
        ("Hello", "buddy"),
        (" world", "buddy"),
    ]

    gui._finish_text_turn(None, False)

    assert gui._streaming_reply is False
    # Newline only; the reply must not be appended a second time.
    assert gui.conversation.inserts[-1] == ("\n", None)


def test_busy_turn_locks_composer_and_start_button():
    gui = make_gui()

    gui._set_text_busy(True)
    assert gui._text_turn_active is True
    assert gui.send_btn.state == "disabled"
    assert gui.text_input.state == "disabled"
    assert gui.start_btn.state == "disabled"

    gui._set_text_busy(False)
    assert gui._text_turn_active is False
    assert gui.send_btn.state == "normal"
    assert gui.text_input.state == "normal"
    assert gui.start_btn.state == "normal"
    assert gui.text_input.focused is True


def test_second_send_is_rejected_while_turn_is_active():
    gui = make_gui()
    gui.text_input.text = "second message"
    gui._text_turn_active = True

    assert gui._on_send_text() == "break"

    assert gui.text_input.text == "second message"
    assert gui.status_var.value == "Wait for the current reply"


def test_send_is_rejected_while_voice_loop_is_listening():
    gui = make_gui()
    gui.text_input.text = "typed message"
    gui._listening = True

    assert gui._on_send_text() == "break"

    assert gui.text_input.text == "typed message"
    assert gui.status_var.value == "Stop listening before typing"


def test_valid_send_locks_input_and_starts_one_worker(monkeypatch):
    gui = make_gui()
    gui.text_input.text = "hello"
    gui._camera_command_from_text = lambda text: None
    started = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            started.append(self)

        def start(self):
            pass

    monkeypatch.setattr(desk_buddy_gui.threading, "Thread", FakeThread)

    assert gui._on_send_text() == "break"

    assert len(started) == 1
    assert started[0].args == ("hello",)
    assert gui._text_turn_active is True
    assert gui.send_btn.state == "disabled"
    assert gui.status_var.value == "Thinking..."
