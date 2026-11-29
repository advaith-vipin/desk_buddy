"""Robot face expressions for Desk Buddy - Text-based ASCII/Unicode faces.

Configurable face system with static expressions (no animation).
Each face is displayed on an all-black background.

Includes a mapping table from VoiceEmotion (detected from audio) to FaceEmotion
for visual feedback of detected user emotions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, List, Tuple

import tkinter as tk
from tkinter import ttk


class FaceEmotion(Enum):
    """Available robot face emotions."""
    NEUTRAL = "neutral"
    EXCITED = "excited"
    LAUGHING = "laughing"
    HAPPY = "happy"
    SAD = "sad"
    CRYING = "crying"
    ANGRY = "angry"
    SURPRISED = "surprised"
    SHOCKED = "shocked"
    CONFUSED = "confused"
    THINKING = "thinking"
    CURIOUS = "curious"
    WORRIED = "worried"
    SCARED = "scared"
    SLEEPY = "sleepy"
    WINKING = "winking"
    LOVE = "love"
    PROUD = "proud"
    EMBARRASSED = "embarrassed"
    BORED = "bored"
    LISTENING = "listening"
    SPEAKING = "speaking"
    THINKING_HARD = "thinking_hard"
    SNEAKY = "sneaky"


# Robot face expressions - text-based
FACE_EXPRESSIONS = {
    FaceEmotion.NEUTRAL: "⟦◉ᴗ◉⟧",
    FaceEmotion.EXCITED: "⟦★ᴗ★⟧",
    FaceEmotion.LAUGHING: "⟦≧ᴗ≦⟧",
    FaceEmotion.HAPPY: "⟦◉ᴗ◉⟧",
    FaceEmotion.SAD: "⟦◉︿◉⟧",
    FaceEmotion.CRYING: "⟦ಥ﹏ಥ⟧",
    FaceEmotion.ANGRY: "⟦ಠ益ಠ⟧",
    FaceEmotion.SURPRISED: "⟦⊙o⊙⟧",
    FaceEmotion.SHOCKED: "⟦⊙□⊙⟧",
    FaceEmotion.CONFUSED: "⟦◉¿◉⟧",
    FaceEmotion.THINKING: "⟦¬_¬⟧",
    FaceEmotion.CURIOUS: "⟦◉◇◉⟧",
    FaceEmotion.WORRIED: "⟦◉﹏◉⟧",
    FaceEmotion.SCARED: "⟦⊙﹏⊙⟧",
    FaceEmotion.SLEEPY: "⟦－_－⟧",
    FaceEmotion.WINKING: "⟦◉_~⟧",
    FaceEmotion.LOVE: "⟦♥ᴗ♥⟧",
    FaceEmotion.PROUD: "⟦⌐◡⌐⟧",
    FaceEmotion.EMBARRASSED: "⟦⁄◉⁄ᴗ⁄◉⁄⟧",
    FaceEmotion.BORED: "⟦－ᴗ－⟧",
    FaceEmotion.LISTENING: "⟦◉ᴗ◉⟧",
    FaceEmotion.SPEAKING: "⟦◉口◉⟧",
    FaceEmotion.THINKING_HARD: "⟦◉_◉💭⟧",
    FaceEmotion.SNEAKY: "⟦¬ᴗ¬⟧",
}


# Mapping from VoiceEmotion (audio detection) to FaceEmotion (visual display)
# This table maps detected voice emotions to appropriate face expressions
VOICE_TO_FACE_EMOTION_MAP: Dict[str, FaceEmotion] = {
    "neutral": FaceEmotion.NEUTRAL,
    "happy": FaceEmotion.HAPPY,
    "sad": FaceEmotion.SAD,
    "angry": FaceEmotion.ANGRY,
    "excited": FaceEmotion.EXCITED,
    "calm": FaceEmotion.NEUTRAL,
    "confused": FaceEmotion.CONFUSED,
    "surprised": FaceEmotion.SURPRISED,
    "worried": FaceEmotion.WORRIED,
    "bored": FaceEmotion.BORED,
    "tired": FaceEmotion.SLEEPY,
    "stressed": FaceEmotion.WORRIED,
    "curious": FaceEmotion.CURIOUS,
}


def get_face_for_voice_emotion(voice_emotion: str) -> FaceEmotion:
    """Map a voice emotion string to a FaceEmotion."""
    return VOICE_TO_FACE_EMOTION_MAP.get(voice_emotion.lower(), FaceEmotion.NEUTRAL)


def get_emotion_face_table() -> List[Tuple[str, str, str]]:
    """Get a table of emotions with their face expressions.
    
    Returns:
        List of tuples: (emotion_name, voice_emotion, face_expression)
    """
    table = []
    for voice_emotion, face_emotion in VOICE_TO_FACE_EMOTION_MAP.items():
        face_expr = FACE_EXPRESSIONS.get(face_emotion, FACE_EXPRESSIONS[FaceEmotion.NEUTRAL])
        table.append((voice_emotion.capitalize(), face_emotion.value, face_expr))
    # Add additional face emotions that don't have direct voice mappings
    extra_emotions = [
        (FaceEmotion.LAUGHING, "laughing"),
        (FaceEmotion.CRYING, "crying"),
        (FaceEmotion.SHOCKED, "shocked"),
        (FaceEmotion.CURIOUS, "curious"),
        (FaceEmotion.SCARED, "scared"),
        (FaceEmotion.SLEEPY, "sleepy"),
        (FaceEmotion.WINKING, "winking"),
        (FaceEmotion.LOVE, "love"),
        (FaceEmotion.PROUD, "proud"),
        (FaceEmotion.EMBARRASSED, "embarrassed"),
        (FaceEmotion.THINKING, "thinking"),
        (FaceEmotion.THINKING_HARD, "thinking_hard"),
        (FaceEmotion.SNEAKY, "sneaky"),
        (FaceEmotion.LISTENING, "listening"),
        (FaceEmotion.SPEAKING, "speaking"),
    ]
    for face_emotion, label in extra_emotions:
        face_expr = FACE_EXPRESSIONS.get(face_emotion, FACE_EXPRESSIONS[FaceEmotion.NEUTRAL])
        # Check if already in table
        if not any(row[1] == face_emotion.value for row in table):
            table.append((label.capitalize(), face_emotion.value, face_expr))
    return table


def format_emotion_table() -> str:
    """Format the emotion-to-face table as a pretty string."""
    table = get_emotion_face_table()
    # Calculate column widths
    max_name = max(len(row[0]) for row in table)
    max_emotion = max(len(row[1]) for row in table)
    
    lines = []
    lines.append("=" * (max_name + max_emotion + 20))
    lines.append(f"{'Emotion':<{max_name}}  {'Face Emotion':<{max_emotion}}  Face")
    lines.append("-" * (max_name + max_emotion + 20))
    for name, emotion, face in table:
        lines.append(f"{name:<{max_name}}  {emotion:<{max_emotion}}  {face}")
    lines.append("=" * (max_name + max_emotion + 20))
    return "\n".join(lines)


@dataclass
class RobotFaceConfig:
    """Configuration for robot face display."""
    canvas_width: int = 400
    canvas_height: int = 200
    bg_color: str = "#000000"  # Pure black
    text_color: str = "#00ff00"  # Green terminal style
    font_family: str = "DejaVu Sans Mono"
    font_size: int = 72
    font_fallback: str = "monospace"


class RobotFace:
    """Static robot face display - shows one face at a time, no animation."""

    def __init__(self, parent: tk.Widget, config: Optional[RobotFaceConfig] = None):
        self.parent = parent
        self.config = config or RobotFaceConfig()
        
        self.current_emotion = FaceEmotion.NEUTRAL
        
        self.canvas: Optional[tk.Canvas] = None
        self._text_item: Optional[int] = None
        
        self._create_widgets()
        self._draw_face()
    
    def _create_widgets(self):
        """Create the canvas for face display."""
        self.canvas = tk.Canvas(
            self.parent,
            width=self.config.canvas_width,
            height=self.config.canvas_height,
            bg=self.config.bg_color,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
    
    def _on_resize(self, event):
        """Handle canvas resize."""
        self.config.canvas_width = event.width
        self.config.canvas_height = event.height
        self._draw_face()
    
    def _draw_face(self):
        """Draw the current face expression."""
        if self.canvas is None:
            return
        
        c = self.config
        w, h = c.canvas_width, c.canvas_height
        
        # Clear previous
        self.canvas.delete("face")
        
        # Get face expression
        face_text = FACE_EXPRESSIONS.get(self.current_emotion, FACE_EXPRESSIONS[FaceEmotion.NEUTRAL])
        
        # Draw centered text
        self._text_item = self.canvas.create_text(
            w // 2, h // 2,
            text=face_text,
            fill=c.text_color,
            font=(c.font_family, c.font_size),
            anchor=tk.CENTER,
            tags="face"
        )
        
        # If font fails, try fallback
        try:
            self.canvas.itemconfig(self._text_item, font=(c.font_family, c.font_size))
        except tk.TclError:
            try:
                self.canvas.itemconfig(self._text_item, font=(c.font_fallback, c.font_size))
            except tk.TclError:
                pass
    
    def set_emotion(self, emotion: FaceEmotion):
        """Set the face emotion and redraw."""
        if isinstance(emotion, str):
            try:
                emotion = FaceEmotion(emotion.lower())
            except ValueError:
                emotion = FaceEmotion.NEUTRAL
        
        self.current_emotion = emotion
        self._draw_face()
    
    def get_current_emotion(self) -> FaceEmotion:
        """Get current emotion."""
        return self.current_emotion
    
    # Compatibility methods
    def set_speaking(self, speaking: bool):
        if speaking:
            self.set_emotion(FaceEmotion.SPEAKING)
    
    def set_listening(self, listening: bool):
        if listening:
            self.set_emotion(FaceEmotion.LISTENING)
    
    def set_thinking(self, thinking: bool):
        if thinking:
            self.set_emotion(FaceEmotion.THINKING)
    
    def set_emotion(self, emotion, intensity: float = 1.0):
        """Set emotion (compatible with animated face interface)."""
        if isinstance(emotion, str):
            try:
                emotion = FaceEmotion(emotion.lower())
            except ValueError:
                emotion = FaceEmotion.NEUTRAL
        self.current_emotion = emotion
        self._draw_face()
    
    def look_at(self, x: float, y: float):
        pass  # No-op for static faces


class RobotFaceWindow:
    """Tkinter window containing the robot face."""
    
    def __init__(self, parent: tk.Tk, compact: bool = False):
        self.parent = parent
        self.compact = compact
        self.window: Optional[tk.Toplevel] = None
        self.face: Optional[RobotFace] = None
        self._create_window()
    
    def _create_window(self):
        """Create the face window."""
        self.window = tk.Toplevel(self.parent)
        self.window.title("Desk Buddy")
        
        if self.compact:
            self.window.geometry("400x150")
            self.window.minsize(300, 120)
            self.window.attributes("-topmost", True)
        else:
            self.window.geometry("500x250")
            self.window.minsize(400, 200)
        
        self.window.transient(self.parent)
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        
        style = ttk.Style()
        style.configure("RobotFace.TFrame", background="#000000")
        
        main = ttk.Frame(self.window, style="RobotFace.TFrame", padding=0)
        main.pack(fill=tk.BOTH, expand=True)
        
        config = RobotFaceConfig()
        if self.compact:
            config.canvas_width = 380
            config.canvas_height = 130
            config.font_size = 56
        
        self.face = RobotFace(main, config)
        
        # Status label
        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(
            self.window,
            textvariable=self.status_var,
            font=("", 8),
            foreground="#444444",
            background="#000000",
        )
        status_label.pack(side=tk.BOTTOM, pady=3)
    
    def show(self):
        """Show the window."""
        if self.window is not None:
            self.window.deiconify()
            self.window.lift()
    
    def hide(self):
        """Hide the window."""
        if self.window is not None:
            self.window.withdraw()
    
    def set_compact(self, compact: bool):
        """Switch between compact and normal mode."""
        if compact == self.compact:
            return
        self.compact = compact
        if self.window is not None:
            if compact:
                self.window.geometry("400x150")
                self.window.attributes("-topmost", True)
            else:
                self.window.geometry("500x250")
                self.window.attributes("-topmost", False)
    
    def is_running(self) -> bool:
        """Check if the window is alive."""
        return self.window is not None and self.window.winfo_exists()
    
    def stop(self):
        """Stop and destroy the window."""
        if self.face is not None:
            self.face = None
        if self.window is not None:
            try:
                self.window.destroy()
            except Exception:
                pass
            self.window = None
    
    def set_emotion(self, emotion, intensity: float = 1.0):
        """Set face emotion."""
        if self.face is not None:
            self.face.set_emotion(emotion)
    
    def set_speaking(self, speaking: bool):
        """Set speaking state."""
        if self.face is not None:
            self.face.set_speaking(speaking)
    
    def set_listening(self, listening: bool):
        """Set listening state."""
        if self.face is not None:
            self.face.set_listening(listening)
    
    def set_thinking(self, thinking: bool):
        """Set thinking state."""
        if self.face is not None:
            self.face.set_thinking(thinking)
    
    def set_status(self, text: str):
        """Update status label."""
        if hasattr(self, 'status_var'):
            try:
                self.status_var.set(text)
            except Exception:
                pass
    
    def look_at(self, x: float, y: float):
        pass
    
    def set_detection_enabled(self, enabled: bool):
        pass
    def set_faces(self, faces: list):
        pass
    def set_target_box(self, box: list, label: str):
        pass
    def clear_target_box(self):
        pass


# Global instance
_robot_face_window: Optional[RobotFaceWindow] = None


def get_robot_face_window(parent: Optional[tk.Tk] = None, compact: bool = False) -> RobotFaceWindow:
    """Get or create the global robot face window."""
    global _robot_face_window
    if _robot_face_window is None:
        if parent is None:
            raise ValueError("Parent window required for first creation")
        _robot_face_window = RobotFaceWindow(parent, compact=compact)
    return _robot_face_window


def start_robot_face_window(parent: tk.Tk, compact: bool = False) -> RobotFaceWindow:
    """Start the robot face window."""
    global _robot_face_window
    if _robot_face_window is not None:
        _robot_face_window.stop()
    _robot_face_window = RobotFaceWindow(parent, compact=compact)
    return _robot_face_window


def stop_robot_face_window():
    """Stop the robot face window."""
    global _robot_face_window
    if _robot_face_window is not None:
        _robot_face_window.stop()
        _robot_face_window = None


# Backward compatibility aliases
AnimatedFace = RobotFace
AnimatedFaceWindow = RobotFaceWindow
FaceConfig = RobotFaceConfig
Emotion = FaceEmotion
get_face_window = get_robot_face_window
start_face_window = start_robot_face_window
stop_face_window = stop_robot_face_window