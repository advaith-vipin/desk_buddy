"""Animated digital eyes for Desk Buddy - Robot style.

Simple blue square eyes with idle animations and emotion expressions:
- Blinking
- Looking around
- Smooth, subtle movements
- Emotion-based eye shapes (happy, sad, angry, surprised, etc.)
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import tkinter as tk
from tkinter import ttk


class Emotion(Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    CURIOUS = "curious"
    SURPRISED = "surprised"
    CONFUSED = "confused"
    THINKING = "thinking"
    LISTENING = "listening"
    SPEAKING = "speaking"
    EXCITED = "excited"
    ANGRY = "angry"
    SLEEPY = "sleepy"
    WORRIED = "worried"
    BORED = "bored"
    LOVE = "love"


@dataclass
class EyeState:
    """State of a single eye."""
    x: float = 0.0          # Horizontal offset (-1 to 1)
    y: float = 0.0          # Vertical offset (-1 to 1)
    blink: float = 0.0      # Blink progress (0=open, 1=closed)
    squint: float = 0.0     # Squint amount (0=normal, 1=narrowed)
    # Emotion-specific shape modifiers
    eye_height_mult: float = 1.0   # Vertical stretch/squash
    eye_width_mult: float = 1.0    # Horizontal stretch
    corner_radius_mult: float = 1.0  # Corner roundness
    pupil_size_mult: float = 1.0   # Pupil size
    eye_color_shift: Tuple[int, int, int] = (0, 0, 0)  # RGB color shift


@dataclass
class EyeConfig:
    """Configuration for eye appearance."""
    canvas_width: int = 400
    canvas_height: int = 180
    eye_size: int = 80
    eye_separation: int = 130
    corner_radius: int = 8
    pupil_size_ratio: float = 0.35  # Pupil size as ratio of eye size
    bg_color: str = "#1a1a2e"
    eye_color: str = "#00d4ff"      # Robot blue
    eye_color_dim: str = "#006688"  # Dimmed when idle
    pupil_color: str = "#001122"    # Very dark blue/black pupil
    outline_color: str = "#00ffff"  # Bright cyan outline


# Emotion to eye shape mapping
# Each emotion modifies the base eye shape for expression
EMOTION_EYE_PARAMS = {
    Emotion.NEUTRAL: {
        "eye_height_mult": 1.0,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 1.0,
        "eye_color_shift": (0, 0, 0),
    },
    Emotion.HAPPY: {
        "eye_height_mult": 0.7,      # Squinted happy eyes
        "eye_width_mult": 1.1,
        "corner_radius_mult": 1.5,   # Rounded corners for friendly look
        "pupil_size_mult": 0.8,
        "eye_color_shift": (0, 30, 0),  # Slightly greener
    },
    Emotion.SAD: {
        "eye_height_mult": 1.2,      # Droopy eyes
        "eye_width_mult": 0.9,
        "corner_radius_mult": 0.7,
        "pupil_size_mult": 1.2,
        "eye_color_shift": (0, -20, 30),  # Bluer, dimmer
    },
    Emotion.CURIOUS: {
        "eye_height_mult": 1.0,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 1.3,      # Dilated pupils
        "eye_color_shift": (20, 20, 0),   # Slightly warmer
    },
    Emotion.SURPRISED: {
        "eye_height_mult": 1.4,      # Wide open
        "eye_width_mult": 1.3,
        "corner_radius_mult": 0.5,   # Sharp corners
        "pupil_size_mult": 0.6,      # Small pupils
        "eye_color_shift": (0, 40, 0),
    },
    Emotion.CONFUSED: {
        "eye_height_mult": 0.9,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 1.0,
        "eye_color_shift": (20, 0, 20),   # Purplish
    },
    Emotion.THINKING: {
        "eye_height_mult": 0.85,     # Slightly squinted
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 0.9,
        "eye_color_shift": (0, 0, 20),
    },
    Emotion.LISTENING: {
        "eye_height_mult": 1.0,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 1.1,      # Attentive
        "eye_color_shift": (0, 20, 0),
    },
    Emotion.SPEAKING: {
        "eye_height_mult": 0.9,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 0.8,
        "eye_color_shift": (0, 0, 0),
    },
    Emotion.EXCITED: {
        "eye_height_mult": 1.2,
        "eye_width_mult": 1.2,
        "corner_radius_mult": 1.3,
        "pupil_size_mult": 0.7,
        "eye_color_shift": (0, 50, 0),   # Bright green-blue
    },
    Emotion.ANGRY: {
        "eye_height_mult": 0.6,      # Narrowed
        "eye_width_mult": 1.1,
        "corner_radius_mult": 0.4,   # Sharp corners
        "pupil_size_mult": 0.7,
        "eye_color_shift": (40, -20, -20),  # Reddish tint
    },
    Emotion.SLEEPY: {
        "eye_height_mult": 0.3,      # Nearly closed
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.5,
        "pupil_size_mult": 1.5,
        "eye_color_shift": (0, -30, 20),
    },
    Emotion.WORRIED: {
        "eye_height_mult": 1.1,
        "eye_width_mult": 0.9,
        "corner_radius_mult": 1.2,
        "pupil_size_mult": 1.1,
        "eye_color_shift": (20, 0, 30),
    },
    Emotion.BORED: {
        "eye_height_mult": 0.5,      # Half-closed
        "eye_width_mult": 1.0,
        "corner_radius_mult": 1.0,
        "pupil_size_mult": 1.2,
        "eye_color_shift": (0, -20, 0),
    },
    Emotion.LOVE: {
        "eye_height_mult": 0.8,
        "eye_width_mult": 1.0,
        "corner_radius_mult": 2.0,   # Very round
        "pupil_size_mult": 1.4,      # Big pupils
        "eye_color_shift": (50, 0, 30),   # Pinkish
    },
}


class AnimatedEyes:
    """Simple robot-style blue square eyes with idle animations at 30 FPS."""

    def __init__(self, parent: tk.Widget, config: Optional[EyeConfig] = None):
        self.parent = parent
        self.config = config or EyeConfig()
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._target_fps = 30
        self._frame_time = 1.0 / self._target_fps
        
        self.left_eye = EyeState()
        self.right_eye = EyeState()
        self._current_emotion = Emotion.NEUTRAL
        self._emotion_intensity = 1.0
        self._target_emotion = Emotion.NEUTRAL
        self._emotion_transition = 0.0  # 0 to 1
        
        # Animation parameters - slow, calm
        self._blink_timer = 0.0
        self._blink_interval = random.uniform(5.0, 10.0)
        self._blink_duration = 0.15
        self._is_blinking = False
        self._blink_progress = 0.0
        
        self._look_timer = 0.0
        self._look_interval = random.uniform(6.0, 12.0)
        self._look_target_x = 0.0
        self._look_target_y = 0.0
        self._look_current_x = 0.0
        self._look_current_y = 0.0
        
        self._breathing_phase = 0.0
        self._speaking_phase = 0.0
        self._is_speaking = False
        self._is_listening = False
        self._is_thinking = False
        
        self.canvas: Optional[tk.Canvas] = None
        self._lock = threading.Lock()
        self._ui_queue: list = []
        
        self._create_widgets()
    
    def _create_widgets(self):
        self.canvas = tk.Canvas(
            self.parent,
            width=self.config.canvas_width,
            height=self.config.canvas_height,
            bg=self.config.bg_color,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self._draw_eyes()
    
    def _on_resize(self, event):
        self.config.canvas_width = event.width
        self.config.canvas_height = event.height
        self._redraw()
    
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._animation_loop, name="animated-eyes", daemon=True)
        self._thread.start()
        if self.canvas is not None:
            self.canvas.after(16, self._process_ui_queue)
    
    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
    
    def _animation_loop(self):
        while self._running:
            frame_start = time.perf_counter()
            self._update_animation()
            self._queue_redraw()
            elapsed = time.perf_counter() - frame_start
            sleep_time = self._frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def _process_ui_queue(self):
        if self.canvas is None:
            return
        try:
            while self._ui_queue:
                task = self._ui_queue.pop(0)
                task()
        except Exception:
            pass
        if self._running and self.canvas is not None:
            try:
                self.canvas.after(16, self._process_ui_queue)
            except Exception:
                pass
    
    def _queue_redraw(self):
        if self.canvas is not None:
            self._ui_queue.append(lambda: self._redraw())
    
    def _update_animation(self):
        dt = self._frame_time
        
        # Very subtle breathing
        self._breathing_phase += dt * 0.2
        breathing = math.sin(self._breathing_phase) * 0.2
        
        # Blinking - slow, natural
        self._blink_timer += dt
        if not self._is_blinking and self._blink_timer >= self._blink_interval:
            self._is_blinking = True
            self._blink_progress = 0.0
            self._blink_timer = 0.0
            self._blink_interval = random.uniform(5.0, 10.0)
        
        if self._is_blinking:
            self._blink_progress += dt / self._blink_duration
            if self._blink_progress >= 1.0:
                self._is_blinking = False
                self._blink_progress = 0.0
        
        blink_value = 0.0
        if self._is_blinking:
            p = self._blink_progress
            # Smooth ease-in-out
            blink_value = 1.0 - math.cos(p * math.pi) if p < 0.5 else 1.0 - math.cos((1.0 - p) * math.pi)
        
        self.left_eye.blink = blink_value
        self.right_eye.blink = blink_value
        
        # Eye movement - slow, deliberate
        self._look_timer += dt
        if self._look_timer >= self._look_interval:
            self._look_target_x = random.uniform(-0.4, 0.4)
            self._look_target_y = random.uniform(-0.25, 0.25)
            self._look_interval = random.uniform(6.0, 12.0)
            self._look_timer = 0.0
        
        # Smooth movement toward target
        look_speed = 0.8
        self._look_current_x += (self._look_target_x - self._look_current_x) * look_speed * dt
        self._look_current_y += (self._look_target_y - self._look_current_y) * look_speed * dt
        
        self.left_eye.x = self._look_current_x
        self.left_eye.y = self._look_current_y + breathing * 0.1
        self.right_eye.x = self._look_current_x
        self.right_eye.y = self._look_current_y + breathing * 0.1
        
        # Speaking animation - subtle squint pulse
        if self._is_speaking:
            self._speaking_phase += dt * 8.0
            # Subtle extra squint that pulses with speech rhythm
            speak_squint = 0.08 + 0.12 * abs(math.sin(self._speaking_phase * 1.5))
            self.left_eye.squint = speak_squint
            self.right_eye.squint = speak_squint
        else:
            self.left_eye.squint = 0.0
            self.right_eye.squint = 0.0
        
        # Emotion transition animation
        if self._emotion_transition < 1.0:
            self._emotion_transition = min(1.0, self._emotion_transition + dt * 2.0)  # 0.5s transition
            self._interpolate_emotion()
    
    def _interpolate_emotion(self):
        """Smoothly interpolate between current and target emotion."""
        if self._current_emotion == self._target_emotion:
            return
            
        current_params = EMOTION_EYE_PARAMS.get(self._current_emotion, EMOTION_EYE_PARAMS[Emotion.NEUTRAL])
        target_params = EMOTION_EYE_PARAMS.get(self._target_emotion, EMOTION_EYE_PARAMS[Emotion.NEUTRAL])
        
        t = self._emotion_transition
        # Smooth easing
        t = t * t * (3.0 - 2.0 * t)  # Smoothstep
        
        for eye in (self.left_eye, self.right_eye):
            eye.eye_height_mult = self._lerp(current_params["eye_height_mult"], target_params["eye_height_mult"], t)
            eye.eye_width_mult = self._lerp(current_params["eye_width_mult"], target_params["eye_width_mult"], t)
            eye.corner_radius_mult = self._lerp(current_params["corner_radius_mult"], target_params["corner_radius_mult"], t)
            eye.pupil_size_mult = self._lerp(current_params["pupil_size_mult"], target_params["pupil_size_mult"], t)
            
            # Color interpolation
            cr, cg, cb = current_params["eye_color_shift"]
            tr, tg, tb = target_params["eye_color_shift"]
            eye.eye_color_shift = (
                int(self._lerp(cr, tr, t)),
                int(self._lerp(cg, tg, t)),
                int(self._lerp(cb, tb, t)),
            )
    
    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t
    
    def _draw_eyes(self):
        if self.canvas is None:
            return
        
        c = self.config
        w, h = c.canvas_width, c.canvas_height
        cx, cy = w // 2, h // 2
        
        self.canvas.delete("eyes")
        
        self._draw_eye("left", cx - c.eye_separation // 2, cy)
        self._draw_eye("right", cx + c.eye_separation // 2, cy)
    
    def _draw_eye(self, side: str, cx: int, cy: int):
        c = self.config
        eye = self.left_eye if side == "left" else self.right_eye
        
        base_w = c.eye_size
        base_h = c.eye_size
        
        # Apply emotion-based shape modifiers
        eye_w = int(base_w * eye.eye_width_mult)
        eye_h = int(base_h * eye.eye_height_mult * (1.0 - eye.blink))
        eye_h = max(4, eye_h)
        
        # Eye position with look offset
        look_x = int(eye.x * (c.eye_size // 3))
        look_y = int(eye.y * (c.eye_size // 3))
        ex, ey = cx + look_x, cy + look_y
        
        # Draw rounded square eye with emotion-modified corner radius
        r = max(1, int(c.corner_radius * eye.corner_radius_mult))
        x1 = ex - eye_w // 2
        y1 = ey - eye_h // 2
        x2 = ex + eye_w // 2
        y2 = ey + eye_h // 2
        
        # Apply emotion color shift
        eye_color = self._apply_color_shift(c.eye_color, eye.eye_color_shift)
        outline_color = self._apply_color_shift(c.outline_color, eye.eye_color_shift)
        
        # Main eye fill
        if r > 0 and eye_w > r * 2 and eye_h > r * 2:
            self._draw_rounded_rect(x1, y1, x2, y2, r, eye_color, outline_color, 2)
        else:
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=eye_color, outline=outline_color, width=2, tags="eyes")
        
        # Pupil - small dark square in center (moves with look offset)
        if eye_h > 8:
            # Pupil shrinks slightly when squinting (speaking)
            squint_factor = 1.0 - eye.squint * 0.3
            pupil_size = max(4, int(c.eye_size * c.pupil_size_ratio * eye.pupil_size_mult * squint_factor))
            # Pupil follows the look direction
            pupil_x = ex + look_x
            pupil_y = ey + look_y
            px1 = pupil_x - pupil_size // 2
            py1 = pupil_y - pupil_size // 2
            px2 = pupil_x + pupil_size // 2
            py2 = pupil_y + pupil_size // 2
            
            # Draw pupil as rounded square
            pr = max(1, r // 2)
            if pr > 0 and pupil_size > pr * 2:
                self._draw_rounded_rect(px1, py1, px2, py2, pr, c.pupil_color, "", 0)
            else:
                self.canvas.create_rectangle(px1, py1, px2, py2, fill=c.pupil_color, outline="", tags="eyes")
        
        # Blink line (top edge when closing)
        if eye.blink > 0.15:
            lid_y = ey - eye_h // 2 + int(eye_h * 0.12)
            self.canvas.create_line(ex - eye_w // 2, lid_y, ex + eye_w // 2, lid_y, fill=c.bg_color, width=4, tags="eyes")
    
    def _apply_color_shift(self, base_color: str, shift: Tuple[int, int, int]) -> str:
        """Apply RGB shift to a hex color."""
        if base_color.startswith('#'):
            base_color = base_color[1:]
        r = int(base_color[0:2], 16)
        g = int(base_color[2:4], 16)
        b = int(base_color[4:6], 16)
        
        r = max(0, min(255, r + shift[0]))
        g = max(0, min(255, g + shift[1]))
        b = max(0, min(255, b + shift[2]))
        
        return f"#{r:02x}{g:02x}{b:02x}"
    
    def _draw_rounded_rect(self, x1, y1, x2, y2, r, fill, outline, width):
        """Draw a rounded rectangle using canvas primitives."""
        self.canvas.create_line(x1 + r, y1, x2 - r, y1, fill=outline, width=width, tags="eyes")
        self.canvas.create_line(x2, y1 + r, x2, y2 - r, fill=outline, width=width, tags="eyes")
        self.canvas.create_line(x2 - r, y2, x1 + r, y2, fill=outline, width=width, tags="eyes")
        self.canvas.create_line(x1, y2 - r, x1, y1 + r, fill=outline, width=width, tags="eyes")
        self.canvas.create_arc(x1, y1, x1 + 2*r, y1 + 2*r, start=90, extent=90, style=tk.ARC, outline=outline, width=width, tags="eyes")
        self.canvas.create_arc(x2 - 2*r, y1, x2, y1 + 2*r, start=0, extent=90, style=tk.ARC, outline=outline, width=width, tags="eyes")
        self.canvas.create_arc(x2 - 2*r, y2 - 2*r, x2, y2, start=270, extent=90, style=tk.ARC, outline=outline, width=width, tags="eyes")
        self.canvas.create_arc(x1, y2 - 2*r, x1 + 2*r, y2, start=180, extent=90, style=tk.ARC, outline=outline, width=width, tags="eyes")
        if fill:
            self.canvas.create_rectangle(x1 + r, y1, x2 - r, y2, fill=fill, outline="", tags="eyes")
            self.canvas.create_rectangle(x1, y1 + r, x2, y2 - r, fill=fill, outline="", tags="eyes")
    
    def _redraw(self):
        if self.canvas is None or not self.canvas.winfo_exists():
            return
        self._draw_eyes()
    
    # Compatibility methods for GUI integration
    def set_emotion(self, emotion, intensity: float = 1.0):
        """Set the eye emotion with smooth transition."""
        if isinstance(emotion, str):
            try:
                emotion = Emotion(emotion.lower())
            except ValueError:
                emotion = Emotion.NEUTRAL
        
        if emotion != self._target_emotion:
            self._target_emotion = emotion
            self._emotion_intensity = intensity
            self._emotion_transition = 0.0
            if self._current_emotion == Emotion.NEUTRAL and self._emotion_transition == 0.0:
                # First time setting emotion, apply immediately
                self._current_emotion = emotion
                self._emotion_transition = 1.0
                self._interpolate_emotion()
        else:
            self._emotion_intensity = intensity
    
    def set_speaking(self, speaking: bool):
        self._is_speaking = speaking
        if not speaking:
            self._speaking_phase = 0.0
    
    def set_listening(self, listening: bool):
        self._is_listening = listening
        if listening and not self._is_speaking:
            self.set_emotion(Emotion.LISTENING)
    
    def set_thinking(self, thinking: bool):
        self._is_thinking = thinking
        if thinking and not self._is_speaking:
            self.set_emotion(Emotion.THINKING)
    
    def look_at(self, x: float, y: float):
        self._look_target_x = max(-1.0, min(1.0, x))
        self._look_target_y = max(-1.0, min(1.0, y))


class AnimatedEyesWindow:
    """Tkinter window containing the animated eyes."""
    
    def __init__(self, parent: tk.Tk, compact: bool = False):
        self.parent = parent
        self.compact = compact
        self.window: Optional[tk.Toplevel] = None
        self.eyes: Optional[AnimatedEyes] = None
        self._create_window()
    
    def _create_window(self):
        self.window = tk.Toplevel(self.parent)
        self.window.title("Desk Buddy")
        
        if self.compact:
            self.window.geometry("320x140")
            self.window.minsize(240, 100)
            self.window.attributes("-topmost", True)
        else:
            self.window.geometry("400x180")
            self.window.minsize(320, 130)
        
        self.window.transient(self.parent)
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        
        style = ttk.Style()
        style.configure("Eyes.TFrame", background="#1a1a2e")
        
        main = ttk.Frame(self.window, style="Eyes.TFrame", padding=0)
        main.pack(fill=tk.BOTH, expand=True)
        
        config = EyeConfig()
        if self.compact:
            config.canvas_width = 300
            config.canvas_height = 120
            config.eye_size = 50
            config.eye_separation = 90
            config.corner_radius = 6
        
        self.eyes = AnimatedEyes(main, config)
        self.eyes.start()
        
        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(
            self.window,
            textvariable=self.status_var,
            font=("", 8),
            foreground="#777777",
            background="#1a1a2e",
        )
        status_label.pack(side=tk.BOTTOM, pady=3)
    
    def show(self):
        if self.window is not None:
            self.window.deiconify()
            self.window.lift()
    
    def hide(self):
        if self.window is not None:
            self.window.withdraw()
    
    def set_compact(self, compact: bool):
        if compact == self.compact:
            return
        self.compact = compact
        if self.window is not None:
            if compact:
                self.window.geometry("320x140")
                self.window.attributes("-topmost", True)
            else:
                self.window.geometry("400x180")
                self.window.attributes("-topmost", False)
    
    def is_running(self) -> bool:
        return self.window is not None and self.window.winfo_exists()
    
    def stop(self):
        if self.eyes is not None:
            self.eyes.stop()
            self.eyes = None
        if self.window is not None:
            try:
                self.window.destroy()
            except Exception:
                pass
            self.window = None
    
    def set_emotion(self, emotion, intensity: float = 1.0):
        pass
    
    def set_speaking(self, speaking: bool):
        pass
    
    def set_listening(self, listening: bool):
        pass
    
    def set_thinking(self, thinking: bool):
        pass
    
    def set_status(self, text: str):
        if hasattr(self, 'status_var'):
            try:
                self.status_var.set(text)
            except Exception:
                pass
    
    def look_at(self, x: float, y: float):
        if self.eyes is not None:
            self.eyes.look_at(x, y)
    
    def set_detection_enabled(self, enabled: bool):
        pass
    def set_faces(self, faces: list):
        pass
    def set_target_box(self, box: list, label: str):
        pass
    def clear_target_box(self):
        pass


# Global instance
_eyes_window: Optional[AnimatedEyesWindow] = None


def get_eyes_window(parent: Optional[tk.Tk] = None, compact: bool = False) -> AnimatedEyesWindow:
    global _eyes_window
    if _eyes_window is None:
        if parent is None:
            raise ValueError("Parent window required for first creation")
        _eyes_window = AnimatedEyesWindow(parent, compact=compact)
    return _eyes_window


def start_eyes_window(parent: tk.Tk, compact: bool = False) -> AnimatedEyesWindow:
    global _eyes_window
    if _eyes_window is not None:
        _eyes_window.stop()
    _eyes_window = AnimatedEyesWindow(parent, compact=compact)
    return _eyes_window


def stop_eyes_window():
    global _eyes_window
    if _eyes_window is not None:
        _eyes_window.stop()
        _eyes_window = None


# Backward compatibility
AnimatedFace = AnimatedEyes
AnimatedFaceWindow = AnimatedEyesWindow
FaceConfig = EyeConfig
get_face_window = get_eyes_window
start_face_window = start_eyes_window
stop_face_window = stop_eyes_window