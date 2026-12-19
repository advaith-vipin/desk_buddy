"""Dedicated face display for Desk Buddy on secondary display.

This module runs as a separate process and displays the robot face
on a dedicated display (e.g., 3.5-inch 640x480 DPI display).
It communicates with the main Desk Buddy process via a Unix socket for emotion updates.
"""

from __future__ import annotations

import json
import math
import os
import random
import socket
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from typing import Optional

from desk_buddy.robot_face import (
    FaceEmotion,
    FACE_EXPRESSIONS,
    _BLINK_EXPRESSIONS,
    _TALK_EXPRESSIONS,
    VOICE_TO_FACE_EMOTION_MAP,
    get_face_for_voice_emotion,
)


SOCKET_PATH = "/tmp/deskbuddy_face_display.sock"
BG_COLOR = "#000000"
TEXT_COLOR = "#00ff00"
FONT_FAMILY = "DejaVu Sans Mono"
ANIMATION_INTERVAL_MS = 33


@dataclass
class DisplayConfig:
    """Configuration for the target display."""
    name: str
    width: int
    height: int
    position_x: int
    position_y: int

    @property
    def geometry(self) -> str:
        return f"{self.width}x{self.height}+{self.position_x}+{self.position_y}"

    def compute_font_size(self, base_font_size: int = 96, base_width: int = 640, base_height: int = 480) -> int:
        """Compute font size proportional to display resolution."""
        scale_w = self.width / base_width
        scale_h = self.height / base_height
        scale = min(scale_w, scale_h)
        return max(12, int(base_font_size * scale))


class FaceDisplay:
    """Fullscreen robot face display for a specific display output."""

    def __init__(self, display_config: Optional[DisplayConfig] = None):
        self.display_config = display_config or DisplayConfig(
            name="auto", width=640, height=480, position_x=0, position_y=0
        )
        self.root: Optional[tk.Tk] = None
        self.canvas: Optional[tk.Canvas] = None
        self.text_item: Optional[int] = None
        self.current_emotion = FaceEmotion.NEUTRAL
        self.is_speaking = False
        self.is_listening = False
        self.is_thinking = False
        self._blink_until = 0.0
        self._next_blink = time.monotonic() + random.uniform(3.5, 6.5)
        self._bob_phase = random.uniform(0.0, math.tau)
        self._last_bob = 0.0
        self._animation_id: Optional[str] = None
        self._running = False
        self._socket_server: Optional[socket.socket] = None
        self._socket_thread: Optional[threading.Thread] = None
        self._font_size = self.display_config.compute_font_size()

    def start(self):
        """Start the face display."""
        self._running = True
        self._setup_socket()
        self._create_window()
        self._animate()
        self.root.mainloop()

    def _setup_socket(self):
        """Set up Unix socket for receiving emotion commands."""
        try:
            if os.path.exists(SOCKET_PATH):
                os.unlink(SOCKET_PATH)
        except OSError:
            pass

        self._socket_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket_server.bind(SOCKET_PATH)
        self._socket_server.listen(5)
        self._socket_server.settimeout(1.0)

        self._socket_thread = threading.Thread(target=self._socket_loop, daemon=True)
        self._socket_thread.start()

    def _socket_loop(self):
        """Listen for emotion commands on the socket."""
        while self._running:
            try:
                conn, _ = self._socket_server.accept()
                with conn:
                    data = conn.recv(1024)
                    if data:
                        self._handle_command(data.decode("utf-8"))
            except socket.timeout:
                continue
            except Exception:
                if self._running:
                    time.sleep(0.1)

    def _handle_command(self, data: str):
        """Handle incoming emotion command."""
        try:
            cmd = json.loads(data)
            action = cmd.get("action")
            if action == "set_emotion":
                emotion_str = cmd.get("emotion", "neutral")
                try:
                    emotion = FaceEmotion(emotion_str.lower())
                except ValueError:
                    emotion = FaceEmotion.NEUTRAL
                self.current_emotion = emotion
            elif action == "set_speaking":
                self.is_speaking = cmd.get("speaking", False)
            elif action == "set_listening":
                self.is_listening = cmd.get("listening", False)
                if self.is_listening and not self.is_speaking:
                    self.current_emotion = FaceEmotion.LISTENING
            elif action == "set_thinking":
                self.is_thinking = cmd.get("thinking", False)
                if self.is_thinking and not self.is_speaking:
                    self.current_emotion = FaceEmotion.THINKING
            elif action == "voice_emotion":
                voice_emotion = cmd.get("emotion", "neutral")
                self.current_emotion = get_face_for_voice_emotion(voice_emotion)
        except Exception:
            pass

    def _create_window(self):
        """Create the fullscreen tkinter window on the target display."""
        self.root = tk.Tk()
        self.root.title("Desk Buddy Face")
        self.root.geometry(self.display_config.geometry)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-type", "splash")  # Cover panel/desktop on Wayland
        self.root.configure(bg=BG_COLOR)

        self.canvas = tk.Canvas(
            self.root,
            width=self.display_config.width,
            height=self.display_config.height,
            bg=BG_COLOR,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self._draw_face()

        self.root.protocol("WM_DELETE_WINDOW", self.stop)

    def _draw_face(self):
        """Draw the current face expression centered on the display."""
        if self.canvas is None:
            return

        self.canvas.delete("face")

        face_text = FACE_EXPRESSIONS.get(self.current_emotion, FACE_EXPRESSIONS[FaceEmotion.NEUTRAL])

        center_x = self.display_config.width // 2
        center_y = self.display_config.height // 2

        self.text_item = self.canvas.create_text(
            center_x,
            center_y,
            text=face_text,
            fill=TEXT_COLOR,
            font=(FONT_FAMILY, self._font_size),
            anchor=tk.CENTER,
            tags="face",
        )

        self._last_bob = 0.0

        try:
            self.canvas.itemconfig(self.text_item, font=(FONT_FAMILY, self._font_size))
        except tk.TclError:
            try:
                self.canvas.itemconfig(self.text_item, font=("monospace", self._font_size))
            except tk.TclError:
                pass

    def _animate(self):
        """Animate blinking, talking, and idle movement."""
        if not self._running or self.canvas is None or not self.canvas.winfo_exists():
            return

        now = time.monotonic()

        if now >= self._next_blink:
            self._blink_until = now + 0.16
            self._next_blink = now + random.uniform(3.5, 6.5)

        expression = FACE_EXPRESSIONS.get(
            self.current_emotion, FACE_EXPRESSIONS[FaceEmotion.NEUTRAL]
        )

        if self.is_speaking:
            talking_frames = _TALK_EXPRESSIONS.get(
                self.current_emotion,
                (expression, "⟦◉口◉⟧"),
            )
            expression = talking_frames[int(now * 6) % 2]

        if now < self._blink_until:
            expression = _BLINK_EXPRESSIONS.get(self.current_emotion, "⟦－ᴗ－⟧")

        if self.text_item is not None:
            self.canvas.itemconfig(self.text_item, text=expression)
            self._bob_phase += 0.06
            bob = math.sin(self._bob_phase) * 2.0
            self.canvas.move(self.text_item, 0, bob - self._last_bob)
            self._last_bob = bob

        self._animation_id = self.root.after(ANIMATION_INTERVAL_MS, self._animate)

    def stop(self):
        """Stop the face display."""
        self._running = False
        if self._animation_id and self.root:
            self.root.after_cancel(self._animation_id)
        if self._socket_server:
            self._socket_server.close()
            try:
                os.unlink(SOCKET_PATH)
            except OSError:
                pass
        if self.root:
            self.root.quit()
            self.root.destroy()


def send_emotion_command(action: str, **kwargs):
    """Send an emotion command to the face display process."""
    cmd = {"action": action, **kwargs}
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        sock.connect(SOCKET_PATH)
        sock.send(json.dumps(cmd).encode("utf-8"))
        sock.close()
        return True
    except Exception:
        return False


def set_emotion(emotion: str | FaceEmotion):
    """Set the face emotion."""
    if isinstance(emotion, FaceEmotion):
        emotion = emotion.value
    send_emotion_command("set_emotion", emotion=emotion)


def set_speaking(speaking: bool):
    """Set speaking state."""
    send_emotion_command("set_speaking", speaking=speaking)


def set_listening(listening: bool):
    """Set listening state."""
    send_emotion_command("set_listening", listening=listening)


def set_thinking(thinking: bool):
    """Set thinking state."""
    send_emotion_command("set_thinking", thinking=thinking)


def set_voice_emotion(voice_emotion: str):
    """Set emotion based on detected voice emotion."""
    send_emotion_command("voice_emotion", emotion=voice_emotion)


def main(display_name: Optional[str] = None):
    """Main entry point for the face display process.

    Args:
        display_name: Optional display connector name (e.g., "DPI-1").
                      If None, auto-detects the small display.
    """
    from desk_buddy.display_detector import get_display_detector, get_small_display

    detector = get_display_detector()
    detector.scan()

    if display_name:
        display_info = detector.get_display_by_name(display_name)
    else:
        display_info = get_small_display()

    if display_info is None:
        display_info = detector.get_primary_display()

    if display_info is None:
        print("No display found, using default 640x480 at 0,0")
        display_config = DisplayConfig(name="default", width=640, height=480, position_x=0, position_y=0)
    else:
        display_config = DisplayConfig(
            name=display_info.name,
            width=display_info.width,
            height=display_info.height,
            position_x=display_info.position_x,
            position_y=display_info.position_y,
        )
        print(f"Starting face display on {display_config.name}: {display_config.width}x{display_config.height} @ {display_config.position_x},{display_config.position_y}")

    display = FaceDisplay(display_config)
    display.start()


if __name__ == "__main__":
    import sys
    display_name = sys.argv[1] if len(sys.argv) > 1 else None
    main(display_name)