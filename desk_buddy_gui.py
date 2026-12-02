#!/usr/bin/env python3
"""Desk Buddy - Local Voice Assistant with Camera, Face Recognition, and LLM.

The GUI owns the user-facing camera workflow:

* the face window starts automatically at launch and is the only window
  shown at first;
* the camera runs in the background for face recognition and object detection;
* the Open/Close/Take Picture buttons and the LLM's camera commands all go
  through the same :class:`~desk_buddy.camera_service.CameraService`;
* face recognition and object detection run while the camera is active;
* when Aami or Aadi is recognised, the chat window opens (the face stays
  visible) and Desk Buddy says "Hi <name>" once per camera appearance.

All slow work (camera open, model loading, STT/LLM/TTS, detection) happens on
background threads.  Tkinter itself is only touched from the main thread, via
:meth:`DeskBuddyGUI._ui_call`.
"""

from __future__ import annotations

import os
# Force X11 backend on Wayland for Tkinter compatibility
os.environ.setdefault('GDK_BACKEND', 'x11')
os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import json
import queue
import re
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

from desk_buddy.utils.config import PROJECT_ROOT, config

import numpy as np
from PIL import Image, ImageTk

# Import face system based on config
_face_mode = config.get("gui", "face_mode", "animated")
if _face_mode == "robot":
    from desk_buddy.robot_face import (
        AnimatedFaceWindow, Emotion, get_face_window, start_face_window, stop_face_window,
        get_face_for_voice_emotion, VOICE_TO_FACE_EMOTION_MAP
    )
else:
    from desk_buddy.animated_face import (
        AnimatedFaceWindow, Emotion, get_face_window, start_face_window, stop_face_window
    )

from desk_buddy.audio.emotion import VoiceEmotion
from desk_buddy.audio.capture import AudioCapture
from desk_buddy.camera_service import camera_service
from desk_buddy.llm.providers import get_provider_manager
from desk_buddy.main import DeskBuddy
from desk_buddy.models.manager import MODEL_YOLO26, get_model_manager
from desk_buddy.photos.store import PhotoInfo, PhotoStorageError, get_photo_store
from desk_buddy.photos.tools import DefaultPhotoAdapter
from desk_buddy.utils.logging import logger
from desk_buddy.vision.face_recognition import FaceDetector
from desk_buddy.vision.object_memory import (
    crop_detection,
    extract_object_name,
    get_object_memory,
)
from desk_buddy.vision.personality import get_personality
from desk_buddy.vision.yolo_detector import (
    YOLO_DISPLAY_NAME,
    get_yolo_detector,
)


# ---------------------------------------------------------------------------
# Settings persistence
# ---------------------------------------------------------------------------
SETTINGS_PATH = PROJECT_ROOT / "data" / "gui_settings.json"


def _default_settings() -> Dict[str, Any]:
    """Defaults derived from config.yaml, used when no GUI settings exist."""
    return {
        "audio": {
            "input_mode": str(config.get("audio", "input_mode", "voice")),
            "tts_enabled": bool(config.get("tts", "enabled", True)),
            "cooldown_ms": int(config.get("audio", "cooldown_ms", 200)),
        },
        "llm": {
            "temperature": float(config.get("llm", "temperature", 0.7)),
            "max_new_tokens": int(config.get("llm", "max_new_tokens", 80)),
            "ollama_model": str(
                config.get("llm", "ollama_model", "qwen3.5:4b")
            ),
        },
        "vision": {
            "face_recognition": bool(
                config.get("face_recognition", "enabled", True)
            ),
            "object_detection": bool(
                config.get("vision", "detection_enabled", True)
            ),
            "detection_interval": float(
                config.get("vision", "detection_interval_sec", 0.5)
            ),
            "detection_threshold": float(
                config.get("vision", "score_threshold", 0.25)
            ),
            "face_threshold": float(
                config.get("face_recognition", "threshold", 0.25)
            ),
        },
        "advanced": {
            "auto_open_camera": True,
            "greeting_enabled": True,
            "greeting_confirmations": 2,
        },
    }


def _merge_settings(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge saved settings over the defaults."""
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_settings(base[key], value)
        else:
            base[key] = value
    return base


def load_gui_settings() -> Dict[str, Any]:
    settings = _default_settings()
    try:
        if SETTINGS_PATH.exists():
            with open(SETTINGS_PATH, "r") as fh:
                saved = json.load(fh)
            if isinstance(saved, dict):
                _merge_settings(settings, saved)
    except Exception as exc:  # a broken settings file must never stop startup
        logger.warning("Could not read GUI settings (%s); using defaults", exc)
    return settings


class GuiPhotoAdapter(DefaultPhotoAdapter):
    """Photo tool adapter that drives the live GUI camera and gallery.

    Tool calls run on the LLM/text worker thread, so every method here either
    blocks safely on camera frames (never on Tk) or marshals UI work to the
    Tk main thread.
    """

    def __init__(self, gui: "DeskBuddyGUI", store):
        super().__init__(store)
        self.gui = gui

    def capture(self) -> PhotoInfo:
        return self.gui._capture_photo_for_tool()

    def open_camera(self) -> dict:
        self.gui._ui_call(self.gui._open_camera_window)
        return {"opened": True}

    def close_camera(self) -> dict:
        self.gui._ui_call(self.gui._close_camera)
        return {"closed": True}

    def camera_status(self) -> dict:
        return self.gui._camera_status_dict()

    def show_photo(self, path: str) -> dict:
        self.gui._ui_call(self.gui._show_photo_viewer, path)
        return {"shown": True}

    def application_status(self) -> dict:
        return self.gui._application_status_dict()

    def active_provider(self) -> dict:
        buddy = self.gui.buddy
        if buddy is not None:
            try:
                return buddy.llm.active_provider_info()
            except Exception:
                pass
        try:
            return get_provider_manager().active_info()
        except Exception:
            return {"provider": "unknown", "model": "unknown"}


class GuiCameraHost:
    """Camera tool host wired to the live GUI preview and detection loop.

    Tool calls run on the LLM worker thread, so opening/closing the preview is
    marshalled to the Tk main thread while frames and detections are read from
    the shared camera service/object loop without touching Tk.
    """

    def __init__(self, gui: "DeskBuddyGUI"):
        self.gui = gui

    def camera_status(self) -> dict:
        return self.gui._camera_status_dict()

    def open_camera(self) -> dict:
        self.gui._ui_call(self.gui._open_camera_window)
        return {"opened": True, "state": "starting"}

    def open_camera_compact(self, compact: bool = True) -> dict:
        self.gui._ui_call(lambda: self.gui._open_camera_window(compact=compact))
        return {"opened": True, "state": "starting", "compact": compact}

    def close_camera(self) -> dict:
        self.gui._ui_call(self.gui._close_camera)
        return {"closed": True, "state": "closed"}

    def close_preview_window(self) -> dict:
        self.gui._ui_call(self.gui._close_preview_window)
        return {"closed": True, "state": "closed"}

    def latest_frame(self):
        return camera_service().get_frame()

    def latest_detections(self) -> List[dict]:
        return self.gui._latest_detections()

    def last_detection_age(self) -> float:
        return self.gui._last_detection_age()

    def detection_enabled(self) -> bool:
        return bool(self.gui._object_detection_enabled)

    def detection_stats(self) -> dict:
        return self.gui._detection_stats()

    def run_detection(self, frame, threshold: Optional[float] = None):
        detections, _ = self.gui._run_detection(frame, threshold=threshold)
        return detections


# Global GUI instance for tool access
_gui_instance: Optional["DeskBuddyGUI"] = None


def get_gui() -> Optional["DeskBuddyGUI"]:
    """Get the global DeskBuddyGUI instance."""
    return _gui_instance


def set_gui(gui: Optional["DeskBuddyGUI"]) -> None:
    """Set the global DeskBuddyGUI instance."""
    global _gui_instance
    _gui_instance = gui


# ---------------------------------------------------------------------------
# Main GUI
# ---------------------------------------------------------------------------
class DeskBuddyGUI:
    """Main window: live status bar, chat, camera controls, and settings."""

    STATUS_INTERVAL_MS = 500
    QUEUE_INTERVAL_MS = 80

    def __init__(self):
        # --- Settings (loaded before any component reads config) -----------
        self.settings = load_gui_settings()
        self._apply_settings_to_config()

        # --- Tk root -------------------------------------------------------
        self.root = tk.Tk()
        self.root.title("Desk Buddy")
        self.root.geometry("940x760")
        self.root.minsize(780, 600)
        self.root.protocol("WM_DELETE_WINDOW", self._on_main_close)

        # Keyboard shortcuts
        self.root.bind('<F1>', lambda e: self._toggle_chat_window())
        self.root.bind('<Escape>', lambda e: self._toggle_chat_window())
        self.root.bind('<Control-m>', lambda e: self._toggle_chat_window())

        # --- Core state ----------------------------------------------------
        self.buddy: Optional[DeskBuddy] = None
        self._buddy_ready = threading.Event()
        self._buddy_lock = threading.Lock()
        self._buddy_init_error = ""
        self._listening = False
        self._stop_requested = False
        self._mic_active = False
        self._shutting_down = False
        # Auto-start listening on startup (from config)
        self._auto_start_listening = bool(
            self.settings.get("gui", {}).get("auto_start_listening", True)
        )
        # The main window is the chat; at launch it stays hidden so only the
        # animated face is visible. Recognition of Aami or Aadi reveals it.
        self._chat_open = False

        self._face_window: Optional[AnimatedFaceWindow] = None
        self._camera_generation = 0
        self._face_detector: Optional[FaceDetector] = None
        self._object_detector = get_yolo_detector()
        self._object_thread: Optional[threading.Thread] = None
        self._object_lease = None
        self._detection_state = "standby"
        self._detection_error = ""
        self._detection_fps = 0.0
        self._last_detection_at = 0.0
        self._last_photo_path: Optional[str] = None

        # Captured-photo gallery.  The store is the same singleton the photo
        # tools use, so the UI and the LLM never disagree about the folder.
        self.photo_store = None
        photos_enabled = config.get("photos", "enabled", False)
        if photos_enabled:
            try:
                self.photo_store = get_photo_store()
            except Exception as exc:
                logger.error("GUI: photo folder unavailable: %s", exc)
        else:
            logger.info("Photos feature disabled via config")
        self._gallery_images: List[Any] = []
        self._gallery_signature = None
        self._gallery_loading = False
        self._last_failed_text = ""
        self._text_turn_active = False
        self._streaming_reply = False
        self._provider_refresh_tick = 0
        self._last_provider_selection = ""

        self._last_detections: List[dict] = []
        self._last_faces: List[dict] = []
        self._state_lock = threading.Lock()

        # Watch mode state: tracks a watch in progress and whether we've
        # already spoken about the found object.
        self._watch_active = False
        self._watch_target = ""
        self._watch_spoken = False

        # Curiosity: Desk Buddy may ask about unfamiliar objects it sees.
        self._curiosity_pending: Optional[dict] = None
        self._curiosity_lock = threading.Lock()
        self._last_curiosity_at = 0.0

        # Greeting state is reset every time the camera is explicitly opened.
        self._greet_lock = threading.Lock()
        self._greeted_labels: set[str] = set()
        self._label_streak: Dict[str, int] = {}
        self._greeting_in_progress = False

        # Live settings mirror the widgets so background threads can read them
        # without touching Tk variables.
        self._face_recognition_enabled = True
        self._object_detection_enabled = True
        self._detection_interval = float(
            self.settings["vision"]["detection_interval"]
        )
        self._greeting_enabled = bool(
            self.settings["advanced"]["greeting_enabled"]
        )
        self._greeting_confirmations = int(
            self.settings["advanced"]["greeting_confirmations"]
        )

        # --- UI queue (worker threads -> Tk main thread) --------------------
        self._ui_queue: "queue.Queue[Callable[[], None]]" = queue.Queue()

        # --- Tk variables ---------------------------------------------------
        self.status_var = tk.StringVar(value="Starting Desk Buddy...")
        self.camera_detail_var = tk.StringVar(value="")
        self._create_variables()

        # --- Widgets --------------------------------------------------------
        self._create_widgets()

        # --- Background services -------------------------------------------
        self._object_thread = threading.Thread(
            target=self._object_loop, name="gui-object-detector", daemon=True
        )
        self._object_thread.start()

        threading.Thread(
            target=self._buddy_init_worker, name="gui-buddy-init", daemon=True
        ).start()

        self._poll_ui_queue()
        self._refresh_status_now()
        self.root.after(self.STATUS_INTERVAL_MS, self._update_status_bar)

        # Start face window BEFORE hiding main window (Toplevel needs visible parent)
        self._auto_start_camera()

        # Requirement: at launch only the face window is shown. The chat window is
        # revealed once Aami or Aadi is recognised.
        self.root.withdraw()
        
        # Ensure face window stays on top and visible
        self.root.after(500, self._ensure_face_visible)

        self._append(
            "Desk Buddy: Ready. The camera starts automatically.\n"
            "Try: Open Camera, Take Picture, or type a message.\n",
            "system",
        )
        set_gui(self)

    def _ensure_face_visible(self) -> None:
        """Ensure face window stays visible and camera stays running."""
        if self._shutting_down:
            return
        
        def _check_and_show():
            try:
                # Keep camera service running
                svc = camera_service()
                if not svc.is_open:
                    svc.start()
                
                # Keep face window visible
                if self._face_window is not None and self._face_window.is_running():
                    self._face_window.show()
                    self._face_window.lift()
            except Exception as exc:
                logger.debug(f"_ensure_face_visible: {exc}")
        
        self._ui_call(_check_and_show)
        
        # Re-schedule
        if not self._shutting_down:
            self.root.after(5000, self._ensure_face_visible)

    # ------------------------------------------------------------------ vars
    def _create_variables(self) -> None:
        self.var_input_mode = tk.StringVar(
            value=self.settings["audio"]["input_mode"]
        )
        self.var_tts_enabled = tk.BooleanVar(
            value=self.settings["audio"]["tts_enabled"]
        )
        self.var_cooldown = tk.IntVar(
            value=self.settings["audio"]["cooldown_ms"]
        )
        self.var_temperature = tk.DoubleVar(
            value=self.settings["llm"]["temperature"]
        )
        self.var_max_tokens = tk.IntVar(
            value=self.settings["llm"]["max_new_tokens"]
        )
        self.var_model = tk.StringVar(value=self.settings["llm"]["ollama_model"])
        self.var_detection_interval = tk.DoubleVar(
            value=self.settings["vision"]["detection_interval"]
        )
        self.var_detection_threshold = tk.DoubleVar(
            value=self.settings["vision"].get("detection_threshold", 0.25)
        )
        self.var_face_threshold = tk.DoubleVar(
            value=self.settings["vision"]["face_threshold"]
        )
        self.photo_count_var = tk.StringVar(value="Photos: 0")
        self.model_status_var = tk.StringVar(value="Models: checking...")
        self.detection_stats_var = tk.StringVar(value="Detection: idle")
        self.current_search_var = tk.StringVar(value="Search: idle")
        self.watch_status_var = tk.StringVar(value="Watch: idle")
        self.curiosity_var = tk.BooleanVar(
            value=bool(config.get("curiosity", "enabled", False))
        )
        self.provider_active_var = tk.StringVar(value="Active provider: checking...")
        self.provider_reason_var = tk.StringVar(value="Switch status: no switch yet.")
        self.var_provider_choice = tk.StringVar(value="")
        self.var_provider_model = tk.StringVar(value="")
        self.var_provider_key = tk.StringVar(value="")
        self.provider_key_status_var = tk.StringVar(value="Saved key: (not set)")
        self.provider_test_var = tk.StringVar(value="")

    # --------------------------------------------------------------- widgets
    def _create_widgets(self) -> None:
        self._create_status_bar()

        # Control row (always visible, above the tabs).
        controls = ttk.Frame(self.root, padding=(10, 4))
        controls.pack(fill=tk.X)

        self.start_btn = ttk.Button(
            controls, text="Start Listening", command=self._toggle_listening
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.open_camera_btn = ttk.Button(
            controls, text="Open Camera", command=self._open_camera_window
        )
        self.open_camera_btn.pack(side=tk.LEFT, padx=6)

        self.close_camera_btn = ttk.Button(
            controls, text="Close Camera", command=self._close_camera
        )
        self.close_camera_btn.pack(side=tk.LEFT, padx=6)

        self.cancel_btn = ttk.Button(
            controls, text="Cancel", command=self._on_cancel, state=tk.DISABLED
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=6)

        self.curiosity_chk = ttk.Checkbutton(
            controls, text="Curious", variable=self.curiosity_var,
            command=self._on_curiosity_toggle,
        )
        self.curiosity_chk.pack(side=tk.LEFT, padx=(10, 6))

        # Movement control buttons
        self.move_forward_btn = ttk.Button(
            controls, text="↑ Forward", command=lambda: self._move_car("forward")
        )
        self.move_forward_btn.pack(side=tk.LEFT, padx=6)

        self.move_backward_btn = ttk.Button(
            controls, text="↓ Backward", command=lambda: self._move_car("backward")
        )
        self.move_backward_btn.pack(side=tk.LEFT, padx=6)

        self.move_left_btn = ttk.Button(
            controls, text="← Left", command=lambda: self._move_car("left")
        )
        self.move_left_btn.pack(side=tk.LEFT, padx=6)

        self.move_right_btn = ttk.Button(
            controls, text="Right →", command=lambda: self._move_car("right")
        )
        self.move_right_btn.pack(side=tk.LEFT, padx=6)

        self.stop_car_btn = ttk.Button(
            controls, text="■ Stop", command=lambda: self._move_car("stop")
        )
        self.stop_car_btn.pack(side=tk.LEFT, padx=6)

        self.toggle_chat_btn = ttk.Button(
            controls, text="☰ Chat", command=self._toggle_chat_window
        )
        self.toggle_chat_btn.pack(side=tk.LEFT, padx=6)

        self.take_picture_btn = ttk.Button(
            controls, text="Take Picture", command=self._take_picture
        )
        self.take_picture_btn.pack(side=tk.LEFT, padx=6)

        self.save_picture_btn = ttk.Button(
            controls, text="Save Picture", command=self._save_picture
        )
        self.save_picture_btn.pack(side=tk.LEFT, padx=6)

        self.refresh_btn = ttk.Button(
            controls, text="Refresh Status", command=self._on_refresh_status
        )
        self.refresh_btn.pack(side=tk.RIGHT, padx=6)

        self.retry_btn = ttk.Button(
            controls, text="Retry", command=self._on_retry, state=tk.DISABLED
        )
        self.retry_btn.pack(side=tk.RIGHT, padx=6)

        # Tabs.
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 6))
        self.notebook = notebook

        audio_tab = ttk.Frame(notebook, padding=10)
        notebook.add(audio_tab, text="Audio")
        self._create_audio_tab(audio_tab)

        llm_tab = ttk.Frame(notebook, padding=10)
        notebook.add(llm_tab, text="LLM")
        self._create_llm_tab(llm_tab)

        vision_tab = ttk.Frame(notebook, padding=10)
        notebook.add(vision_tab, text="Vision")
        self._create_vision_tab(vision_tab)

        photos_tab = ttk.Frame(notebook, padding=10)
        notebook.add(photos_tab, text="Photos")
        self._create_photos_tab(photos_tab)

        providers_tab = ttk.Frame(notebook, padding=10)
        notebook.add(providers_tab, text="Providers")
        self._create_providers_tab(providers_tab)

        companion_tab = ttk.Frame(notebook, padding=10)
        notebook.add(companion_tab, text="Companion")
        self._create_companion_tab(companion_tab)

        notebook.bind("<<NotebookTabChanged>>", self._on_notebook_tab_changed)

        # Conversation.
        conv_frame = ttk.LabelFrame(
            self.root, text="Conversation", padding=8
        )
        conv_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        self.conversation = tk.Text(
            conv_frame,
            height=10,
            state=tk.DISABLED,
            bg="#f7f7f7",
            font=("Helvetica", 10),
            wrap=tk.WORD,
        )
        self.conversation.pack(fill=tk.BOTH, expand=True)
        self.conversation.tag_config("buddy", foreground="#0057b8")
        self.conversation.tag_config("user", foreground="#1a1a1a")
        self.conversation.tag_config("system", foreground="#666666")
        self.conversation.tag_config("error", foreground="#b00020")

        # Input.
        input_frame = ttk.Frame(self.root, padding=(10, 4, 10, 4))
        input_frame.pack(fill=tk.X)

        self.text_input = tk.Text(input_frame, height=3, font=("Helvetica", 10))
        self.text_input.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.text_input.bind("<Control-Return>", self._on_send_text)

        self.send_btn = ttk.Button(
            input_frame, text="Send", command=self._on_send_text
        )
        self.send_btn.pack(side=tk.RIGHT, padx=(6, 0))

        # Bottom status line.
        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        bottom.pack(fill=tk.X)
        ttk.Label(
            bottom,
            textvariable=self.status_var,
            font=("Helvetica", 10, "bold"),
        ).pack(side=tk.LEFT)

    def _create_status_bar(self) -> None:
        bar = ttk.Frame(self.root, relief=tk.SUNKEN, borderwidth=1, padding=4)
        bar.pack(fill=tk.X, side=tk.TOP)

        indicators = [
            ("camera", "Camera"),
            ("mic", "Mic"),
            ("llm", "LLM"),
            ("face_detection", "Face Detection"),
            ("object_detection", "Object Detection"),
            ("face_recognition", "Face Recognition"),
        ]
        self._status_labels: Dict[str, ttk.Label] = {}
        for index, (key, title) in enumerate(indicators):
            ttk.Label(bar, text=f"{title}:").grid(
                row=0, column=index * 2, sticky="w", padx=(6, 2)
            )
            label = ttk.Label(bar, text="Off", foreground="#b00020")
            label.grid(row=0, column=index * 2 + 1, sticky="w", padx=(0, 10))
            self._status_labels[key] = label

        bar.grid_columnconfigure(len(indicators) * 2, weight=1)

        self.camera_detail_lbl = ttk.Label(
            self.root,
            textvariable=self.camera_detail_var,
            foreground="#b26a00",
            wraplength=900,
        )
        self.camera_detail_lbl.pack(fill=tk.X, padx=12)

    # ------------------------------------------------------------- audio tab
    def _create_audio_tab(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Input mode:").grid(
            row=0, column=0, sticky="w", pady=2
        )
        ttk.Radiobutton(
            parent,
            text="Voice (microphone)",
            variable=self.var_input_mode,
            value="voice",
            command=self._on_input_mode_changed,
        ).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Radiobutton(
            parent,
            text="Text (keyboard)",
            variable=self.var_input_mode,
            value="text",
            command=self._on_input_mode_changed,
        ).grid(row=0, column=2, sticky="w", padx=6)

        ttk.Checkbutton(
            parent,
            text="Speak replies aloud (TTS)",
            variable=self.var_tts_enabled,
            command=self._on_tts_toggle,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(parent, text="Cooldown after speaking (ms):").grid(
            row=2, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=0,
            to=2000,
            increment=50,
            width=8,
            textvariable=self.var_cooldown,
        ).grid(row=2, column=1, sticky="w", padx=6)

        self.test_mic_btn = ttk.Button(
            parent, text="Test Microphone", command=self._on_test_microphone
        )
        self.test_mic_btn.grid(row=3, column=0, sticky="w", pady=(8, 2))

        self.apply_settings_btn = ttk.Button(
            parent, text="Apply Settings", command=self._on_apply_settings
        )
        self.apply_settings_btn.grid(row=3, column=2, sticky="e", pady=(8, 2))

    # --------------------------------------------------------------- LLM tab
    def _create_llm_tab(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Temperature:").grid(
            row=0, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=0.0,
            to=2.0,
            increment=0.05,
            width=8,
            textvariable=self.var_temperature,
        ).grid(row=0, column=1, sticky="w", padx=6)

        ttk.Label(parent, text="Max new tokens:").grid(
            row=1, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=16,
            to=1024,
            increment=16,
            width=8,
            textvariable=self.var_max_tokens,
        ).grid(row=1, column=1, sticky="w", padx=6)

        ttk.Label(parent, text="Local conversation model:").grid(
            row=2, column=0, sticky="w", pady=2
        )
        ttk.Combobox(
            parent,
            textvariable=self.var_model,
            values=[
                "qwen3.5:4b",
                "qwen3:4b",
                "qwen3:1.7b",
                "llama3.2:1b-instruct-q4_K_M",
                "gemma3:1b",
                "phi3:mini",
            ],
            width=34,
        ).grid(row=2, column=1, sticky="w", padx=6)

        self.apply_llm_btn = ttk.Button(
            parent, text="Apply LLM Settings", command=self._on_apply_llm_settings
        )
        self.apply_llm_btn.grid(row=3, column=1, sticky="e", pady=(8, 2))

    # ------------------------------------------------------------ vision tab
    def _create_vision_tab(self, parent: ttk.Frame) -> None:
        ttk.Label(
            parent,
            text="Face detection and recognition: Always ON",
            foreground="#1b7f3b",
            font=("Helvetica", 10, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=2)

        ttk.Label(
            parent,
            text="Object detection: Always ON",
            foreground="#1b7f3b",
            font=("Helvetica", 10, "bold"),
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=2)

        ttk.Label(parent, text="Object detection interval (s):").grid(
            row=2, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=0.1,
            to=3.0,
            increment=0.1,
            width=8,
            textvariable=self.var_detection_interval,
        ).grid(row=2, column=1, sticky="w", padx=6)

        ttk.Label(parent, text="Detection confidence threshold:").grid(
            row=3, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=0.05,
            to=0.95,
            increment=0.01,
            width=8,
            textvariable=self.var_detection_threshold,
            command=self._on_detection_threshold_changed,
        ).grid(row=3, column=1, sticky="w", padx=6)

        ttk.Label(parent, text="Face recognition threshold:").grid(
            row=4, column=0, sticky="w", pady=2
        )
        ttk.Spinbox(
            parent,
            from_=0.05,
            to=1.0,
            increment=0.01,
            width=8,
            textvariable=self.var_face_threshold,
        ).grid(row=4, column=1, sticky="w", padx=6)

        ttk.Label(
            parent,
            text="Detection runs only while the camera preview is open.",
            foreground="#666666",
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 2))

        ttk.Label(
            parent,
            textvariable=self.detection_stats_var,
            foreground="#444444",
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 2))

        ttk.Label(
            parent,
            textvariable=self.current_search_var,
            foreground="#444444",
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(2, 2))

        ttk.Label(
            parent,
            textvariable=self.watch_status_var,
            foreground="#444444",
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=(2, 2))

        ttk.Label(
            parent,
            text=(
                "Open vocabulary: Grounding DINO is loaded on demand for "
                "objects outside the 80 COCO categories (batteries, chargers, "
                "tools, plants, ...); it shares RAM with DEIMv2 and unloads "
                "when idle. The vision-language model (vision.vlm_model in "
                "config.yaml) examines the camera view for scene questions."
            ),
            foreground="#666666",
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=(4, 2))

        ttk.Label(
            parent, text="Loaded models (shared, on demand):",
            font=("Helvetica", 9, "bold"),
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(8, 2))
        ttk.Label(
            parent,
            textvariable=self.model_status_var,
            foreground="#444444",
            justify=tk.LEFT,
        ).grid(row=11, column=0, columnspan=2, sticky="w")

        self.reset_greeting_btn = ttk.Button(
            parent, text="Reset Greeting State", command=self._on_reset_greeting
        )
        self.reset_greeting_btn.grid(row=12, column=0, sticky="w", pady=(8, 2))

    # ------------------------------------------------------------ photos tab
    def _create_photos_tab(self, parent: ttk.Frame) -> None:
        photos_enabled = config.get("photos", "enabled", False)
        if not photos_enabled:
            ttk.Label(
                parent,
                text="Photos feature is disabled. Enable 'photos.enabled' in config.yaml to use this feature.",
                foreground="#b00020",
                wraplength=800,
            ).pack(pady=20)
            return

        toolbar = ttk.Frame(parent)
        toolbar.pack(fill=tk.X)

        ttk.Label(
            toolbar,
            textvariable=self.photo_count_var,
            font=("Helvetica", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.delete_all_photos_btn = ttk.Button(
            toolbar, text="Delete All", command=self._on_delete_all_photos
        )
        self.delete_all_photos_btn.pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            toolbar, text="Refresh", command=lambda: self._refresh_gallery(force=True)
        ).pack(side=tk.RIGHT, padx=4)

        self.photo_empty_label = ttk.Label(
            parent,
            text="No photos yet. Take a picture to get started.",
            foreground="#666666",
        )
        self.photo_empty_label.pack(fill=tk.X, pady=10)

        self.photo_container = ttk.Frame(parent)
        self.photo_container.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self.photo_canvas = tk.Canvas(
            self.photo_container, highlightthickness=0, height=280
        )
        scrollbar = ttk.Scrollbar(
            self.photo_container, orient=tk.VERTICAL, command=self.photo_canvas.yview
        )
        self.photo_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.photo_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.photo_grid = ttk.Frame(self.photo_canvas)
        self._photo_window = self.photo_canvas.create_window(
            (0, 0), window=self.photo_grid, anchor="nw"
        )
        self.photo_grid.bind(
            "<Configure>",
            lambda _e: self.photo_canvas.configure(
                scrollregion=self.photo_canvas.bbox("all")
            ),
        )
        self.photo_canvas.bind(
            "<Configure>",
            lambda e: self.photo_canvas.itemconfigure(
                self._photo_window, width=e.width
            ),
        )
        self.root.after(400, lambda: self._refresh_gallery(force=True))

    # --------------------------------------------------------- providers tab
    def _create_providers_tab(self, parent: ttk.Frame) -> None:
        ttk.Label(
            parent,
            textvariable=self.provider_active_var,
            font=("Helvetica", 10, "bold"),
        ).pack(fill=tk.X)
        ttk.Label(
            parent,
            textvariable=self.provider_reason_var,
            foreground="#b26a00",
            wraplength=820,
        ).pack(fill=tk.X, pady=(0, 6))

        columns = ("priority", "name", "model", "status", "active")
        self.provider_tree = ttk.Treeview(
            parent, columns=columns, show="headings", height=6
        )
        headings = {
            "priority": ("Priority", 60),
            "name": ("Provider", 150),
            "model": ("Model", 260),
            "status": ("Status", 150),
            "active": ("Active", 60),
        }
        for key, (title, width) in headings.items():
            self.provider_tree.heading(key, text=title)
            self.provider_tree.column(key, width=width, anchor="w")
        self.provider_tree.pack(fill=tk.BOTH, expand=True)
        self.provider_tree.bind("<<TreeviewSelect>>", self._on_provider_selected)

        buttons = ttk.Frame(parent)
        buttons.pack(fill=tk.X, pady=(6, 4))
        ttk.Button(
            buttons, text="Enable / Disable", command=self._on_provider_toggle
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            buttons, text="Move Up", command=lambda: self._on_provider_move(-1)
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Move Down", command=lambda: self._on_provider_move(1)
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Set Active", command=self._on_provider_set_active
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Test Connection", command=self._on_provider_test
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            buttons, text="Save Settings", command=self._on_provider_save
        ).pack(side=tk.LEFT, padx=4)

        editor = ttk.LabelFrame(parent, text="Provider settings", padding=8)
        editor.pack(fill=tk.X, pady=(4, 0))

        ttk.Label(editor, text="Provider:").grid(row=0, column=0, sticky="w")
        self.provider_choice_combo = ttk.Combobox(
            editor, textvariable=self.var_provider_choice, state="readonly", width=18
        )
        self.provider_choice_combo.grid(row=0, column=1, sticky="w", padx=6)
        self.provider_choice_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_provider_selected()
        )

        ttk.Label(editor, text="Model:").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.provider_model_combo = ttk.Combobox(
            editor, textvariable=self.var_provider_model, width=34
        )
        self.provider_model_combo.grid(row=0, column=3, sticky="w", padx=6)
        ttk.Button(
            editor, text="Save Model", command=self._on_provider_save_model
        ).grid(row=0, column=4, sticky="w", padx=4)

        ttk.Label(editor, text="API key:").grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        self.provider_key_entry = ttk.Entry(
            editor, textvariable=self.var_provider_key, show="*", width=40
        )
        self.provider_key_entry.grid(
            row=1, column=1, columnspan=3, sticky="we", padx=6, pady=(8, 0)
        )
        ttk.Button(
            editor, text="Save Key Securely", command=self._on_provider_save_key
        ).grid(row=1, column=4, sticky="w", padx=4, pady=(8, 0))

        ttk.Label(
            editor, textvariable=self.provider_key_status_var, foreground="#666666"
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(
            editor, textvariable=self.provider_test_var, foreground="#0057b8"
        ).grid(row=2, column=3, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(
            parent,
            text=(
                "API keys are read from environment variables first, then from "
                "the local 0600 key file. Saved keys are always masked."
            ),
            foreground="#666666",
            wraplength=820,
        ).pack(fill=tk.X, pady=(6, 0))

    def _create_companion_tab(self, parent: ttk.Frame) -> None:
        """Create the Companion system status and control tab."""
        # Master enable/disable
        master_frame = ttk.LabelFrame(parent, text="Companion System", padding=10)
        master_frame.pack(fill=tk.X, pady=(0, 10))

        self.companion_enabled_var = tk.BooleanVar(
            value=config.get("companion", "enabled", True)
        )
        ttk.Checkbutton(
            master_frame,
            text="Enable Companion System",
            variable=self.companion_enabled_var,
            command=self._on_companion_toggle,
        ).pack(anchor=tk.W)

        # Status display
        status_frame = ttk.LabelFrame(parent, text="Status", padding=10)
        status_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.companion_status_text = tk.Text(
            status_frame,
            height=15,
            state=tk.DISABLED,
            bg="#f7f7f7",
            font=("Consolas", 9),
            wrap=tk.WORD,
        )
        self.companion_status_text.pack(fill=tk.BOTH, expand=True)

        # Controls
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X)

        ttk.Button(
            control_frame,
            text="Refresh Status",
            command=self._refresh_companion_status,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            control_frame,
            text="Trigger Morning Greeting",
            command=self._trigger_morning_greeting,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            control_frame,
            text="Trigger Evening Summary",
            command=self._trigger_evening_summary,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            control_frame,
            text="Trigger Science Fact",
            command=self._trigger_science_fact,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            control_frame,
            text="View Achievements",
            command=self._show_achievements,
        ).pack(side=tk.LEFT, padx=6)

    def _refresh_companion_status(self) -> None:
        """Refresh the companion status display."""
        buddy = self.buddy
        if buddy is None or not getattr(buddy, '_companion_initialized', False):
            self._update_companion_text("Companion system not initialized.")
            return

        try:
            companion = buddy._companion
            if companion is None:
                self._update_companion_text("Companion coordinator not available.")
                return

            status = companion.get_status()

            lines = []
            lines.append("=== COMPANION SYSTEM STATUS ===")
            lines.append(f"Initialized: {status.get('initialized', False)}")
            lines.append(f"Running: {status.get('running', False)}")
            lines.append(f"System Busy: {status.get('system_busy', False)}")
            lines.append("")

            # Memory
            mem = status.get('memory', {})
            lines.append("--- MEMORY ---")
            lines.append(f"Total memories: {mem.get('total', 0)} / {mem.get('capacity', 500)}")
            for cat, count in mem.get('by_category', {}).items():
                lines.append(f"  {cat}: {count}")
            lines.append("")

            # Personality
            pers = status.get('personality', {})
            lines.append("--- PERSONALITY ---")
            for trait, value in pers.get('traits', {}).items():
                lines.append(f"  {trait}: {value:.0%}")
            lines.append(f"  Top interests: {', '.join(pers.get('top_interests', []))}")
            lines.append(f"  Interactions: {pers.get('interaction_count', 0)}")
            lines.append("")

            # Curiosity
            cur = status.get('curiosity', {})
            lines.append("--- CURIOSITY ---")
            lines.append(f"  Can ask: {cur.get('can_ask', False)}")
            lines.append(f"  Pending question: {cur.get('pending', False)}")
            lines.append(f"  Questions this hour: {cur.get('questions_this_hour', 0)}")
            lines.append(f"  Cooldown remaining: {cur.get('cooldown_remaining', 0):.0f}s")
            lines.append("")

            # Activities
            acts = status.get('activities', [])
            lines.append("--- ACTIVITIES ---")
            for act in acts:
                lines.append(f"  {act['name']}: enabled={act['enabled']}, "
                             f"next in {act['time_until_next']:.0f}s")
            lines.append("")

            # Daily
            daily = status.get('daily', {})
            lines.append("--- DAILY ROUTINES ---")
            lines.append(f"  Day: {daily.get('day_number', 0)}")
            lines.append(f"  Morning greeted: {daily.get('greeted_today', False)}")
            lines.append(f"  Evening summarized: {daily.get('summarized_today', False)}")
            lines.append("")

            # Achievements
            ach = status.get('achievements', {})
            lines.append("--- ACHIEVEMENTS ---")
            lines.append(f"  Unlocked: {ach.get('unlocked', 0)} / {ach.get('total', 0)} "
                         f"({ach.get('percentage', 0)}%)")
            for cat, counts in ach.get('by_category', {}).items():
                lines.append(f"  {cat}: {counts['unlocked']}/{counts['total']}")

            self._update_companion_text("\n".join(lines))

        except Exception as exc:
            logger.error("Failed to refresh companion status: %s", exc)
            self._update_companion_text(f"Error refreshing status: {exc}")

    def _update_companion_text(self, text: str) -> None:
        """Update the companion status text widget."""
        def _do_update():
            self.companion_status_text.config(state=tk.NORMAL)
            self.companion_status_text.delete(1.0, tk.END)
            self.companion_status_text.insert(tk.END, text)
            self.companion_status_text.config(state=tk.DISABLED)
        self._ui_call(_do_update)

    def _on_companion_toggle(self) -> None:
        """Handle companion enable/disable toggle."""
        enabled = self.companion_enabled_var.get()
        config.set("companion", "enabled", enabled)
        config.save()
        buddy = self.buddy
        if buddy is not None:
            if enabled and not getattr(buddy, '_companion_initialized', False):
                self._init_companion(buddy)
            elif not enabled and getattr(buddy, '_companion_initialized', False):
                buddy._companion.stop()
                buddy._companion_initialized = False
        self._refresh_companion_status()

    def _trigger_morning_greeting(self) -> None:
        """Manually trigger morning greeting."""
        buddy = self.buddy
        if buddy is not None and getattr(buddy, '_companion_initialized', False):
            buddy._companion.daily.force_morning_greeting()
            self._append("Desk Buddy: Triggered morning greeting.\n", "system")

    def _trigger_evening_summary(self) -> None:
        """Manually trigger evening summary."""
        buddy = self.buddy
        if buddy is not None and getattr(buddy, '_companion_initialized', False):
            buddy._companion.daily.force_evening_summary()
            self._append("Desk Buddy: Triggered evening summary.\n", "system")

    def _trigger_science_fact(self) -> None:
        """Manually trigger a science fact activity."""
        buddy = self.buddy
        if buddy is not None and getattr(buddy, '_companion_initialized', False):
            buddy._companion.activities.trigger_activity("science_fact")
            self._append("Desk Buddy: Triggered science fact.\n", "system")

    def _show_achievements(self) -> None:
        """Show achievements in a dialog."""
        buddy = self.buddy
        if buddy is None or not getattr(buddy, '_companion_initialized', False):
            return

        ach = buddy._companion.achievements
        unlocked = ach.get_unlocked()
        recent = ach.get_recent_unlocks(10)

        dialog = tk.Toplevel(self.root)
        dialog.title("Achievements")
        dialog.geometry("500x400")
        dialog.transient(self.root)

        text = tk.Text(dialog, wrap=tk.WORD, font=("Consolas", 9))
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lines = ["=== ACHIEVEMENTS ===", ""]
        for a in recent:
            tier_names = {1: "🥉 Bronze", 2: "🥈 Silver", 3: "🥇 Gold", 4: "💎 Platinum"}
            tier = tier_names.get(a.tier, "⭐")
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(a.unlocked_at))
            lines.append(f"{tier} {a.name}")
            lines.append(f"    {a.description}")
            lines.append(f"    Unlocked: {when}")
            lines.append("")

        if not recent:
            lines.append("No achievements unlocked yet.")
            lines.append("")
            lines.append(f"Progress: {ach.get_progress_summary()['unlocked']} / {ach.get_progress_summary()['total']}")

        text.insert(tk.END, "\n".join(lines))
        text.config(state=tk.DISABLED)

        ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=10)

    def _on_notebook_tab_changed(self, _event=None) -> None:
        try:
            tab = self.notebook.tab(self.notebook.select(), "text")
        except tk.TclError:
            return
        if tab == "Photos":
            self._refresh_gallery(force=True)
        elif tab == "Providers":
            self._refresh_providers()
        elif tab == "Companion":
            self._refresh_companion_status()

    # --------------------------------------------------------------- status
    def _compute_status(self) -> Dict[str, str]:
        svc = camera_service()
        window_alive = self._face_window_alive()

        if window_alive and svc.is_open:
            camera_text, camera_color = "Running", "#1b7f3b"
            detail = ""
        elif window_alive:
            error = svc.last_error
            if error:
                camera_text, camera_color = "Error", "#b00020"
                detail = f"Camera error: {error} — retrying automatically."
            else:
                camera_text, camera_color = "Starting", "#b26a00"
                detail = "Camera starting — waiting for the first frame..."
        else:
            camera_text, camera_color = "Off", "#b00020"
            detail = ""

        if self._listening and self._mic_active:
            mic_text, mic_color = "Listening", "#1b7f3b"
        elif self._listening:
            mic_text, mic_color = "On", "#b26a00"
        else:
            mic_text, mic_color = "Off", "#b00020"

        buddy = self.buddy
        if buddy is None:
            if self._buddy_ready.is_set():
                llm_text, llm_color = "Off", "#b00020"
            else:
                llm_text, llm_color = "Starting", "#b26a00"
        elif getattr(buddy.llm, "_fallback_mode", False):
            llm_text, llm_color = "Fallback", "#b26a00"
        elif getattr(buddy.llm, "_initialized", False):
            llm_text, llm_color = "Ready", "#1b7f3b"
        else:
            llm_text, llm_color = "Starting", "#b26a00"

        detector = self._face_detector
        face_running = bool(detector is not None and detector.is_running)
        fd_text, fd_color = (
            ("On", "#1b7f3b") if face_running else ("Off", "#b00020")
        )

        if not face_running:
            fr_text, fr_color = "Off", "#b00020"
        else:
            with self._state_lock:
                faces = list(self._last_faces)
            confident = [
                f.get("label")
                for f in faces
                if f.get("label") and f.get("confident")
            ]
            if confident:
                fr_text, fr_color = confident[0], "#1b7f3b"
            else:
                fr_text, fr_color = "Scanning", "#b26a00"

        object_worker_alive = bool(
            self._object_thread is not None and self._object_thread.is_alive()
        )
        if not self._object_detection_enabled:
            od_text, od_color = "Off", "#b00020"
        elif self._detection_state == "error":
            od_text, od_color = "Error", "#b00020"
        elif self._detection_state == "loading":
            od_text, od_color = "Loading...", "#b26a00"
        elif not object_worker_alive:
            od_text, od_color = "Off", "#b00020"
        elif window_alive and svc.is_open:
            fps = self._detection_fps
            od_text = f"On ({fps:.1f} FPS)" if fps else "On"
            od_color = "#1b7f3b"
        else:
            od_text, od_color = "Standby", "#b26a00"

        return {
            "camera": camera_text,
            "camera_color": camera_color,
            "detail": detail,
            "mic": mic_text,
            "mic_color": mic_color,
            "llm": llm_text,
            "llm_color": llm_color,
            "face_detection": fd_text,
            "face_detection_color": fd_color,
            "face_recognition": fr_text,
            "face_recognition_color": fr_color,
            "object_detection": od_text,
            "object_detection_color": od_color,
        }

    def _refresh_status_now(self) -> None:
        try:
            status = self._compute_status()
            for key in (
                "camera",
                "mic",
                "llm",
                "face_detection",
                "object_detection",
                "face_recognition",
            ):
                label = self._status_labels.get(key)
                if label is not None:
                    label.config(
                        text=status[key], foreground=status[f"{key}_color"]
                    )
            self.camera_detail_var.set(status["detail"])
            self.detection_stats_var.set(self._detection_stats_line())
            try:
                self.model_status_var.set(get_model_manager().status_text())
            except Exception:
                self.model_status_var.set("Models: unavailable")
            # Object memory count + current search / yellow target box.
            try:
                tools = self._camera_tools()
                if tools is not None:
                    box, label = tools.get_target_box()
                    active = bool(tools._active_operation)
                    self.cancel_btn.config(
                        state=tk.NORMAL if active or tools._watch_active else tk.DISABLED
                    )
                    if active:
                        self.current_search_var.set(
                            f"Search: {tools._active_operation}"
                        )
                    else:
                        self.current_search_var.set("Search: idle")
                    # Watch mode: check if the watched object has been found.
                    watch = tools.get_watch_state()
                    if watch["active"]:
                        self.watch_status_var.set(
                            f"Watch: looking for {watch['target']}..."
                        )
                    elif watch["found"] and watch["label"]:
                        self.watch_status_var.set(
                            f"Watch: found {watch['label']}!"
                        )
                        if not self._watch_spoken:
                            self._watch_spoken = True
                            buddy = self.buddy
                            tts = getattr(buddy, "tts", None) if buddy is not None else None
                            if tts is not None:
                                threading.Thread(
                                    target=self._speak_phrase,
                                    args=(
                                        tts,
                                        f"I found your {watch['label']}!",
                                    ),
                                    name="gui-watch-found-tts",
                                    daemon=True,
                                ).start()
                            self._append(
                                f"Desk Buddy: I found your {watch['label']}!\n",
                                "buddy",
                            )
                    else:
                        self.watch_status_var.set("Watch: idle")
                    if self._face_window_alive():
                        win = self._face_window
                        if box is not None:
                            win.set_target_box(box, label)
                        else:
                            win.clear_target_box()
            except Exception:
                pass
        except tk.TclError:
            pass

    def _update_status_bar(self) -> None:
        if self._shutting_down:
            return
        
        # Monitor face window - if it died externally, trigger close callback
        if self._face_window is not None and not self._face_window_alive():
            self._ui_call(self._on_face_window_closed)
        
        self._refresh_status_now()
        # Keep the Providers tab and gallery in sync with the real state
        # without hammering the filesystem or the network.
        self._provider_refresh_tick += 1
        if self._provider_refresh_tick % 8 == 0:
            try:
                tab = self.notebook.tab(self.notebook.select(), "text")
            except tk.TclError:
                tab = ""
            if tab == "Providers":
                self._refresh_providers()
            elif tab == "Photos":
                self._refresh_gallery()
        try:
            self.root.after(self.STATUS_INTERVAL_MS, self._update_status_bar)
        except tk.TclError:
            pass

    def _on_refresh_status(self) -> None:
        self._refresh_status_now()
        status = self._compute_status()
        summary = (
            f"Camera: {status['camera']}; Mic: {status['mic']}; "
            f"LLM: {status['llm']}; Face detection: {status['face_detection']}; "
            f"Object detection: {status['object_detection']}; "
            f"Face recognition: {status['face_recognition']}."
        )
        self._append(f"Desk Buddy: {summary}\n", "system")
        self._set_status("Status refreshed")

    # ------------------------------------------------------------ photo gallery
    def _refresh_gallery(self, force: bool = False) -> None:
        store = self.photo_store
        if store is None:
            return
        if self._gallery_loading:
            return
        try:
            signature = store.folder_signature()
        except Exception as exc:
            logger.error("Gallery signature failed: %s", exc)
            return
        if not force and signature == self._gallery_signature:
            return
        self._gallery_signature = signature
        self._gallery_loading = True
        threading.Thread(
            target=self._load_gallery_worker,
            args=(signature,),
            name="gui-photo-gallery",
            daemon=True,
        ).start()

    def _load_gallery_worker(self, signature) -> None:
        store = self.photo_store
        photos: List[PhotoInfo] = []
        items = []
        if store is not None:
            try:
                photos = store.list_photos(limit=200)
            except Exception as exc:
                logger.error("Could not list photos: %s", exc)
            for photo in photos:
                try:
                    items.append((photo, store.thumbnail(photo.filename, (160, 120))))
                except Exception as exc:
                    logger.debug("Thumbnail failed for %s: %s", photo.filename, exc)
        self._ui_call(self._render_gallery, signature, photos, items)

    def _render_gallery(self, signature, photos, items) -> None:
        self._gallery_loading = False
        if signature != self._gallery_signature:
            # A newer refresh is already queued.
            return
        for child in self.photo_grid.winfo_children():
            child.destroy()
        self._gallery_images.clear()

        count = len(photos)
        self.photo_count_var.set(f"Photos: {count}")
        if count == 0:
            self.photo_empty_label.pack(
                fill=tk.X, pady=10, before=self.photo_container
            )
            return
        self.photo_empty_label.pack_forget()

        columns = 4
        for index, (photo, image) in enumerate(items):
            try:
                tk_image = ImageTk.PhotoImage(image)
            except Exception as exc:
                logger.debug("Could not render thumbnail: %s", exc)
                continue
            self._gallery_images.append(tk_image)
            card = ttk.Frame(self.photo_grid, padding=4)
            card.grid(
                row=index // columns,
                column=index % columns,
                padx=4,
                pady=4,
                sticky="n",
            )
            preview = tk.Label(
                card, image=tk_image, cursor="hand2", relief="solid", borderwidth=1
            )
            preview.pack()
            preview.bind(
                "<Button-1>",
                lambda _e, path=photo.path: self._show_photo_viewer(path),
            )
            ttk.Label(card, text=photo.filename, wraplength=155).pack(pady=(2, 0))
            ttk.Label(
                card, text=photo.capture_time, foreground="#666666"
            ).pack()
            ttk.Button(
                card,
                text="Delete",
                command=lambda name=photo.filename: self._on_delete_photo(name),
            ).pack(pady=(2, 0))

    def _on_delete_photo(self, filename: str) -> None:
        if self.photo_store is None:
            return
        if not messagebox.askyesno(
            "Delete photo", f"Delete {filename} permanently?", parent=self.root
        ):
            return
        result = self.photo_store.delete_photo(filename)
        if result.ok:
            self._append(f"Desk Buddy: Deleted {filename}.\n", "buddy")
            self._set_status(f"Deleted {filename}")
        else:
            self._append(
                f"Desk Buddy: Could not delete {filename}: {result.error}\n",
                "error",
            )
        self._refresh_gallery(force=True)

    def _on_delete_all_photos(self) -> None:
        store = self.photo_store
        if store is None:
            return
        try:
            count = store.count()
        except Exception as exc:
            self._set_status(f"Could not count photos: {exc}")
            return
        if count == 0:
            self._set_status("There are no photos to delete")
            return
        if not messagebox.askyesno(
            "Delete all photos",
            f"Permanently delete all {count} captured photos?",
            parent=self.root,
        ):
            return
        result = store.delete_all()
        if result.failed:
            self._append(
                f"Desk Buddy: Deleted {result.deleted_count} photos; "
                f"{len(result.failed)} could not be deleted.\n",
                "error",
            )
        else:
            self._append(
                f"Desk Buddy: Deleted all {result.deleted_count} captured photos.\n",
                "buddy",
            )
        self._set_status(f"Deleted {result.deleted_count} photos")
        self._refresh_gallery(force=True)

    def _show_photo_viewer(self, path: str) -> None:
        try:
            with Image.open(path) as image:
                display = image.copy()
            display.thumbnail((900, 680))
            window = tk.Toplevel(self.root)
            window.title(Path(path).name)
            photo = ImageTk.PhotoImage(display)
            label = tk.Label(window, image=photo)
            label.image = photo
            label.pack()
            ttk.Label(window, text=path, foreground="#666666").pack(pady=4)
            ttk.Button(window, text="Close", command=window.destroy).pack(pady=4)
        except Exception as exc:
            logger.error("Could not open photo viewer: %s", exc)
            self._append(f"Desk Buddy: Could not open that photo: {exc}\n", "error")

    # ------------------------------------------------------- provider settings
    def _provider_manager(self):
        buddy = self.buddy
        if buddy is not None:
            manager = getattr(buddy.llm, "provider_manager", None)
            if manager is not None:
                return manager
        try:
            return get_provider_manager()
        except Exception:
            return None

    def _refresh_providers(self) -> None:
        manager = self._provider_manager()
        if manager is None or not hasattr(self, "provider_tree"):
            return
        try:
            rows = manager.statuses()
        except Exception as exc:
            logger.error("Could not read provider statuses: %s", exc)
            return
        selected = ""
        try:
            selection = self.provider_tree.selection()
            if selection:
                selected = selection[0]
        except tk.TclError:
            pass

        for item in self.provider_tree.get_children():
            self.provider_tree.delete(item)
        for row in rows:
            self.provider_tree.insert(
                "",
                tk.END,
                iid=row["id"],
                values=(
                    row.get("priority", ""),
                    row.get("name", row["id"]),
                    row.get("model", ""),
                    row.get("status", ""),
                    "yes" if row.get("active") else "",
                ),
            )
        if selected and selected in manager.providers:
            try:
                self.provider_tree.selection_set(selected)
            except tk.TclError:
                pass

        ids = [row["id"] for row in rows]
        self.provider_choice_combo["values"] = ids
        active = manager.active_info()
        self.provider_active_var.set(
            f"Active provider: {active.get('provider', 'none')} / "
            f"{active.get('model', 'none')}"
        )
        reason = (
            manager.last_switch_reason
            or active.get("last_switch_reason")
            or "No automatic switch yet."
        )
        self.provider_reason_var.set(f"Switch status: {reason}")
        if not self.var_provider_choice.get() and ids:
            self.var_provider_choice.set(ids[0])
        self._on_provider_selected()

    def _selected_provider_id(self) -> str:
        manager = self._provider_manager()
        if manager is None:
            return ""
        try:
            selection = self.provider_tree.selection()
        except tk.TclError:
            selection = ()
        if selection:
            return selection[0]
        return self.var_provider_choice.get().strip()

    def _on_provider_selected(self, _event=None) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        provider = manager.get(provider_id)
        if provider is None:
            return
        changed = provider_id != self._last_provider_selection
        self._last_provider_selection = provider_id
        self.var_provider_choice.set(provider_id)
        self.var_provider_model.set(provider.model)
        self.provider_model_combo["values"] = list(provider.models or [provider.model])
        self.provider_key_status_var.set(f"Saved key: {provider.masked_key}")
        if changed:
            # Only clear the entry when switching providers; periodic status
            # refreshes must not erase a key the user is typing.
            self.var_provider_key.set("")

    def _on_provider_toggle(self) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        provider = manager.get(provider_id)
        if provider is None:
            return
        manager.set_enabled(provider_id, not provider.enabled)
        manager.save_configuration()
        self._refresh_providers()
        self._append(
            f"Desk Buddy: {provider.name} "
            f"{'enabled' if provider.enabled else 'disabled'}.\n",
            "system",
        )

    def _on_provider_move(self, delta: int) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        manager.move_provider(provider_id, delta)
        manager.save_configuration()
        self._refresh_providers()

    def _on_provider_set_active(self) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        provider = manager.get(provider_id)
        if provider is None:
            return
        manager.set_enabled(provider_id, True)
        manager.set_preferred(provider_id)
        manager.clear_cooldowns()
        manager.save_configuration()
        self._refresh_providers()
        self._append(
            f"Desk Buddy: Manual provider switch to {provider.name} "
            f"({provider.model}).\n",
            "buddy",
        )
        self._set_status(f"Active provider: {provider.name}")

    def _on_provider_test(self) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        self.provider_test_var.set("Testing connection...")
        threading.Thread(
            target=self._provider_test_worker,
            args=(manager, provider_id),
            name="gui-provider-test",
            daemon=True,
        ).start()

    def _provider_test_worker(self, manager, provider_id: str) -> None:
        result = manager.test_provider(provider_id)
        if result.get("ok"):
            message = result.get("message", "Connection OK.")
        else:
            message = "Connection failed: " + str(result.get("error", "unknown"))
        self._ui_call(self._finish_provider_test, message)

    def _finish_provider_test(self, message: str) -> None:
        self.provider_test_var.set(message)
        self._append(f"Desk Buddy: {message}\n", "system")
        self._refresh_providers()

    def _on_provider_save_model(self) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        model = self.var_provider_model.get().strip()
        if not model:
            self._set_status("Enter a model name first")
            return
        manager.update_provider(provider_id, model=model)
        manager.save_configuration()
        self._refresh_providers()
        self._append(
            f"Desk Buddy: Model for {provider_id} set to {model}.\n", "system"
        )

    def _on_provider_save_key(self) -> None:
        manager = self._provider_manager()
        provider_id = self._selected_provider_id()
        if manager is None or not provider_id:
            return
        key = self.var_provider_key.get().strip()
        if not key:
            self._set_status("Enter an API key first")
            return
        if not manager.set_api_key(provider_id, key):
            self._set_status("Could not save the API key")
            return
        self.var_provider_key.set("")
        provider = manager.get(provider_id)
        self.provider_key_status_var.set(
            f"Saved key: {provider.masked_key if provider else '(set)'}"
        )
        self._append(
            f"Desk Buddy: API key saved securely for {provider_id} "
            f"(masked {provider.masked_key if provider else '••••'}).\n",
            "system",
        )
        self._set_status("API key saved securely")
        self._refresh_providers()

    def _on_provider_save(self) -> None:
        manager = self._provider_manager()
        if manager is None:
            return
        saved = manager.save_configuration()
        self._set_status(
            "Provider settings saved" if saved else "Could not save provider settings"
        )

    # -------------------------------------------------------------- retry
    def _on_retry(self) -> None:
        if self._text_turn_active:
            self._set_status("Wait for the current reply")
            return
        if self._listening:
            self._set_status("Stop listening before retrying")
            return
        buddy = self.buddy
        text = ""
        if buddy is not None:
            text = getattr(buddy, "_last_failed_text", "") or ""
        if not text:
            text = self._last_failed_text
        if not text:
            self.retry_btn.config(state=tk.DISABLED)
            self._set_status("Nothing to retry")
            return
        self.retry_btn.config(state=tk.DISABLED)
        self._streaming_reply = False
        self._set_text_busy(True)
        self._set_status("Retrying...")
        threading.Thread(
            target=self._retry_worker, args=(text,), name="gui-retry", daemon=True
        ).start()

    def _retry_worker(self, text: str) -> None:
        buddy = self._ensure_buddy_blocking(30.0)
        if buddy is None:
            self._ui_call(self._finish_retry, None)
            return
        try:
            response = buddy.retry_last_request()
        except Exception as exc:
            logger.error("Retry failed: %s", exc)
            response = f"Sorry, the retry failed: {exc}"
        self._ui_call(self._finish_retry, response)

    def _finish_retry(self, response: Optional[str]) -> None:
        if self._streaming_reply:
            self._finish_streamed_reply()
        elif response:
            self._append(f"Desk Buddy: {response}\n", "buddy")
        buddy = self.buddy
        failed = bool(buddy is not None and getattr(buddy, "_last_failed_text", None))
        self.retry_btn.config(state=tk.DISABLED if not failed else tk.NORMAL)
        self._set_text_busy(False)
        self._set_status("Still starting up" if buddy is None else "Ready")

    # ----------------------------------------------------------- UI plumbing
    def _ui_call(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Run ``func`` on the Tk main thread (safe from any thread)."""
        self._ui_queue.put(lambda: func(*args, **kwargs))

    def _poll_ui_queue(self) -> None:
        if self._shutting_down:
            return
        for _ in range(100):
            try:
                task = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                task()
            except Exception as exc:  # never let a callback kill the loop
                logger.error("GUI callback failed: %s", exc)
        try:
            self.root.after(self.QUEUE_INTERVAL_MS, self._poll_ui_queue)
        except tk.TclError:
            pass

    def _set_status(self, text: str) -> None:
        try:
            self.status_var.set(text)
        except tk.TclError:
            pass

    def _append(self, text: str, tag: str = "buddy") -> None:
        if not text:
            return
        try:
            self.conversation.config(state=tk.NORMAL)
            self.conversation.insert(tk.END, text, tag)
            self.conversation.see(tk.END)
            self.conversation.config(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _append_token(self, piece: str) -> None:
        """Show one streamed LLM token without waiting for the whole reply."""
        if not piece:
            return
        try:
            self.conversation.config(state=tk.NORMAL)
            if not self._streaming_reply:
                self._streaming_reply = True
                self._set_status("Replying...")
                self.conversation.insert(tk.END, "Desk Buddy: ", "buddy")
            self.conversation.insert(tk.END, piece, "buddy")
            self.conversation.see(tk.END)
            self.conversation.config(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _finish_streamed_reply(self) -> None:
        """End a live-streamed reply line and reset stream state."""
        self._streaming_reply = False
        try:
            self.conversation.config(state=tk.NORMAL)
            self.conversation.insert(tk.END, "\n")
            self.conversation.see(tk.END)
            self.conversation.config(state=tk.DISABLED)
        except tk.TclError:
            pass

    def _set_text_busy(self, busy: bool) -> None:
        """Allow only one text turn at a time and show it in the UI."""
        self._text_turn_active = busy
        state = tk.DISABLED if busy else tk.NORMAL
        try:
            self.send_btn.config(state=state)
            self.text_input.config(state=state)
            self.start_btn.config(state=state)
            if not busy:
                self.text_input.focus_set()
        except tk.TclError:
            pass

    def _ui_event(self, event: str, payload: Optional[str] = None) -> None:
        """DeskBuddy event callback (runs on a worker thread)."""
        self._ui_call(self._handle_buddy_event, event, payload)

    def _mood_to_emotion(self, mood: str) -> Emotion:
        """Map detected user mood to appropriate robot face emotion."""
        mood_map = {
            'excited': Emotion.EXCITED,
            'happy': Emotion.HAPPY,
            'sad': Emotion.SAD,
            'frustrated': Emotion.ANGRY,
            'worried': Emotion.WORRIED,
            'curious': Emotion.CURIOUS,
            'confused': Emotion.CONFUSED,
            'grateful': Emotion.LOVE,
            'bored': Emotion.BORED,
            'neutral': Emotion.NEUTRAL,
        }
        return mood_map.get(mood, Emotion.NEUTRAL)

    def _handle_buddy_event(self, event: str, payload: Optional[str]) -> None:
        if event == "input":
            if self._streaming_reply:
                self._finish_streamed_reply()
            if payload and payload.strip():
                self._append(f"You: {payload.strip()}\n", "user")
                # Detect user mood from their input and show appropriate face
                if self.buddy is not None:
                    user_mood = self.buddy._detect_user_mood(payload.strip())
                    emotion = self._mood_to_emotion(user_mood)
                    self._ui_call(lambda: self._face_window.set_emotion(emotion) if self._face_window else None)
            # User is speaking - face listens
            self._ui_call(lambda: self._face_window.set_listening(True) if self._face_window else None)
        elif event == "token":
            if payload:
                self._append_token(payload)
        elif event == "output":
            if self._streaming_reply:
                # Tokens were already shown live; just end the line.
                self._finish_streamed_reply()
            elif payload and payload.strip():
                self._append(f"Desk Buddy: {payload.strip()}\n", "buddy")
            # Done speaking - keep the response emotion on the face
            self._ui_call(lambda: self._face_window.set_speaking(False) if self._face_window else None)
            # Don't reset to neutral - keep the response emotion
        elif event == "response_emotion":
            # LLM determined its response emotion - update face to match
            if payload and self._face_window:
                try:
                    response_emotion = VoiceEmotion(payload.lower())
                    face_emotion = get_face_for_voice_emotion(response_emotion.value)
                    self._ui_call(lambda: self._face_window.set_emotion(face_emotion) if self._face_window else None)
                except ValueError:
                    pass
        elif event == "listening":
            self._mic_active = True
            self._set_status("Listening...")
            # Face looks attentive
            self._ui_call(lambda: self._face_window.set_listening(True) if self._face_window else None)
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.LISTENING) if self._face_window else None)
        elif event == "transcribing":
            self._mic_active = False
            self._set_status("Transcribing...")
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.CURIOUS) if self._face_window else None)
        elif event == "thinking":
            self._mic_active = False
            self._set_status("Thinking...")
            # Face shows thinking expression
            self._ui_call(lambda: self._face_window.set_thinking(True) if self._face_window else None)
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.THINKING) if self._face_window else None)
        elif event == "sending_llm":
            self._mic_active = False
            self._set_status("Thinking...")
            self._ui_call(lambda: self._face_window.set_thinking(True) if self._face_window else None)
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.THINKING) if self._face_window else None)
        elif event == "speaking":
            self._mic_active = False
            self._set_status("Speaking...")
            # Face shows speaking animation but keeps its current emotion (response emotion)
            self._ui_call(lambda: self._face_window.set_speaking(True) if self._face_window else None)
            # Don't override emotion - keep response emotion while speaking
        elif event == "idle":
            self._mic_active = False
            if self._listening:
                self._set_status("Listening...")
                self._ui_call(lambda: self._face_window.set_listening(True) if self._face_window else None)
                self._ui_call(lambda: self._face_window.set_emotion(Emotion.LISTENING) if self._face_window else None)
            else:
                self._set_status("Ready")
                # Keep current emotion (response emotion or user emotion) instead of resetting to neutral
                self._ui_call(lambda: self._face_window.set_listening(False) if self._face_window else None)
                self._ui_call(lambda: self._face_window.set_thinking(False) if self._face_window else None)
                self._ui_call(lambda: self._face_window.set_speaking(False) if self._face_window else None)
                # Don't reset emotion - let it persist until next interaction
        elif event == "error":
            self._mic_active = False
            self._set_status(f"Error: {payload or 'unknown error'}")
            self._append(f"Desk Buddy: {payload or 'An error occurred.'}\n", "error")
            # Show confused/sad emotion on error
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.CONFUSED) if self._face_window else None)
        elif event == "user_emotion":
            # User's voice emotion detected - mirror it on the face
            if payload and self._face_window:
                try:
                    voice_emotion = VoiceEmotion(payload.lower())
                    face_emotion = get_face_for_voice_emotion(voice_emotion.value)
                    self._ui_call(lambda: self._face_window.set_emotion(face_emotion) if self._face_window else None)
                except ValueError:
                    pass
        elif event == "provider_unavailable":
            self._mic_active = False
            buddy = self.buddy
            if buddy is not None:
                self._last_failed_text = (
                    getattr(buddy, "_last_failed_text", "") or ""
                )
            if self._last_failed_text:
                self.retry_btn.config(state=tk.NORMAL)
            self._set_status("AI providers unavailable — press Retry")
            if payload:
                self._append(f"Desk Buddy: {payload}\n", "error")
            self._ui_call(lambda: self._face_window.set_emotion(Emotion.SAD) if self._face_window else None)

    # --------------------------------------------------------------- buddy
    def _create_buddy(self) -> DeskBuddy:
        with self._buddy_lock:
            if self.buddy is None:
                buddy = DeskBuddy(ui_callback=self._ui_event)
                buddy.camera_command_handler = self._camera_command_from_text
                buddy.curiosity_response_handler = self._handle_curiosity_response
                if buddy.photo_tools is not None and self.photo_store is not None:
                    # Tools must drive the live preview and gallery, not a
                    # headless fallback.
                    buddy.photo_store = self.photo_store
                    buddy.photo_tools.store = self.photo_store
                    buddy.photo_tools.adapter = GuiPhotoAdapter(
                        self, self.photo_store
                    )
                if buddy.camera_tools is not None:
                    # Camera tools must open/close the real preview and read
                    # the same detections the UI displays.
                    buddy.camera_tools.set_host(GuiCameraHost(self))
                self.buddy = buddy
                self._apply_settings_to_live_buddy(buddy)
                self._ui_call(self._refresh_providers)
            return self.buddy

    def _buddy_init_worker(self) -> None:
        try:
            buddy = self._create_buddy()
            buddy.start_background()
            
            # Initialize companion system
            self._init_companion(buddy)
            
            self._buddy_init_error = ""
            logger.info("GUI: DeskBuddy components initialised")
        except Exception as exc:
            self._buddy_init_error = str(exc)
            logger.error("GUI: DeskBuddy initialisation failed: %s", exc)
        finally:
            self._buddy_ready.set()
            self._ui_call(self._refresh_status_now)
            # Auto-start listening if enabled in config
            if self._auto_start_listening:
                self._ui_call(self._start_listening)

    def _init_companion(self, buddy: DeskBuddy) -> None:
        """Initialize companion system with GUI speak callback."""
        try:
            if config.get("companion", "enabled", True):
                from desk_buddy.companion import get_companion_coordinator
                
                def speak_callback(text: str) -> None:
                    """Callback for companion to speak text via GUI."""
                    self._ui_call(self._append, f"Desk Buddy: {text}\n", "buddy")
                    if buddy is not None and buddy.tts is not None:
                        try:
                            buddy._speak(text)
                        except Exception:
                            pass

                companion = get_companion_coordinator()
                companion.initialize(speak_callback)
                companion.start()
                logger.info("GUI: Companion system initialized and started")
            else:
                logger.info("GUI: Companion system disabled in config")
        except Exception as exc:
            logger.error("GUI: Failed to initialize companion system: %s", exc)

    def _ensure_buddy_blocking(self, timeout: float = 30.0) -> Optional[DeskBuddy]:
        self._buddy_ready.wait(timeout)
        return self.buddy

    def _apply_settings_to_live_buddy(self, buddy: DeskBuddy) -> None:
        """Apply saved settings to a buddy instance (safe off the Tk thread)."""
        try:
            audio = self.settings.get("audio", {})
            llm = self.settings.get("llm", {})
            buddy.llm.temperature = float(llm.get("temperature", 0.7))
            buddy.llm.max_new_tokens = int(llm.get("max_new_tokens", 80))
            model = str(llm.get("ollama_model", "")).strip()
            if model:
                buddy.llm.ollama_model = model
            buddy.tts.enabled = bool(audio.get("tts_enabled", True))
        except Exception as exc:
            logger.debug("Could not apply live settings to buddy: %s", exc)

    # ------------------------------------------------------- listening state
    def _toggle_listening(self) -> None:
        if self._listening:
            self._stop_listening()
        else:
            self._start_listening()

    def _start_listening(self) -> None:
        if self._listening:
            return
        if self._text_turn_active:
            self._set_status("Wait for the current reply")
            return
        self._listening = True
        self._stop_requested = False
        self.start_btn.config(text="Stop Listening")
        self._set_status("Starting listening...")
        threading.Thread(
            target=self._listening_worker, name="gui-voice-loop", daemon=True
        ).start()

    def _listening_worker(self) -> None:
        try:
            buddy = self._ensure_buddy_blocking(60.0)
            if buddy is None:
                self._ui_call(
                    self._append,
                    "Desk Buddy: Voice components are not ready yet. "
                    "Check the terminal log and try again.\n",
                    "error",
                )
                return
            if self._stop_requested:
                return
            if not getattr(buddy, "_running", False):
                buddy.start_background()
            if self._stop_requested:
                buddy.stop()
                return
            self._ui_call(self._set_status, "Listening...")
            buddy._run_loop()
        except Exception as exc:
            logger.error("Voice loop failed: %s", exc)
            self._ui_call(
                self._append,
                f"Desk Buddy: Voice loop error: {exc}\n",
                "error",
            )
        finally:
            self._ui_call(self._on_listening_stopped)

    def _stop_listening(self) -> None:
        self._stop_requested = True
        self._listening = False
        self._mic_active = False
        self.start_btn.config(text="Start Listening")
        self._set_status("Stopping listening...")
        buddy = self.buddy
        if buddy is not None:
            threading.Thread(
                target=self._stop_buddy_worker, args=(buddy,), daemon=True
            ).start()
        else:
            self._set_status("Stopped listening")

    def _stop_buddy_worker(self, buddy: DeskBuddy) -> None:
        try:
            buddy.stop()
        except Exception as exc:
            logger.debug("Error stopping buddy: %s", exc)
        self._ui_call(self._on_listening_stopped)

    def _on_listening_stopped(self) -> None:
        self._listening = False
        self._mic_active = False
        self.start_btn.config(text="Start Listening")
        if not self._shutting_down:
            self._set_status("Stopped listening")

    # --------------------------------------------------------- text input
    def _on_send_text(self, event=None) -> Optional[str]:
        if self._text_turn_active:
            self._set_status("Wait for the current reply")
            return "break"
        if self._listening:
            self._set_status("Stop listening before typing")
            return "break"

        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            self._set_status("Type a message first")
            return "break"
        self.text_input.delete("1.0", tk.END)
        self._streaming_reply = False
        self._append(f"You: {text}\n", "user")

        # Camera commands work even while the LLM is still loading.
        response = self._camera_command_from_text(text)
        if response is not None:
            self._append(f"Desk Buddy: {response}\n", "buddy")
            return "break"

        # One input at a time: lock the composer until this turn finishes.
        self._set_text_busy(True)
        self._set_status("Thinking...")
        threading.Thread(
            target=self._text_turn_worker, args=(text,), daemon=True
        ).start()
        return "break"

    def _text_turn_worker(self, text: str) -> None:
        buddy = self._ensure_buddy_blocking(60.0)
        if buddy is None:
            self._ui_call(
                self._finish_text_turn,
                "I am still starting up. Please try again.",
                False,
                "error",
            )
            return
        try:
            response = buddy._process_text(text, confidence=1.0)
        except Exception as exc:
            logger.error("Text turn failed: %s", exc)
            response = f"Sorry, something went wrong: {exc}"
        failed = bool(
            buddy is not None
            and getattr(buddy, "_last_failed_text", None)
        )
        self._ui_call(self._finish_text_turn, response, failed)

    def _finish_text_turn(self, response: Optional[str], failed: bool,
                          tag: str = "buddy") -> None:
        if self._streaming_reply:
            # Tokens were already appended live; don't duplicate the reply.
            self._finish_streamed_reply()
        elif response:
            self._append(f"Desk Buddy: {response}\n", tag)
        try:
            self.retry_btn.config(state=tk.NORMAL if failed else tk.DISABLED)
        except tk.TclError:
            pass
        self._set_text_busy(False)
        if not self._shutting_down:
            self._set_status("Ready")

    # ------------------------------------------------------- camera control
    def _face_window_alive(self) -> bool:
        window = self._face_window
        if window is None:
            return False
        try:
            return window.is_running()
        except (RuntimeError, tk.TclError):
            return False

    def _camera_status_dict(self) -> dict:
        svc = camera_service()
        if self._face_window_alive() and svc.is_open:
            state = "running"
        elif self._face_window_alive() or svc.is_active:
            state = "starting" if not svc.last_error else "error"
        else:
            state = "closed"
        return {
            "state": state,
            "running": bool(svc.is_open),
            "face_open": self._face_window_alive(),
            "detail": svc.last_error or "",
        }

    def _application_status_dict(self) -> dict:
        detector = self._face_detector
        return {
            "camera": self._camera_status_dict(),
            "microphone": "listening" if self._listening else "idle",
            "face_detection": (
                "on" if detector is not None and detector.is_running else "off"
            ),
            "face_recognition": (
                "on" if self._face_recognition_enabled else "off"
            ),
            "object_detection": (
                "on" if self._object_detection_enabled else "off"
            ),
            "photo_count": (
                self.photo_store.count() if self.photo_store is not None else 0
            ),
        }

    def _show_chat(self) -> None:
        """Reveal the main chat window (idempotent).

        Keeps the camera preview window open so both UIs are visible.
        """
        if self._chat_open:
            return
        self._chat_open = True
        # Keep camera preview window open - both UIs separate
        try:
            self.root.deiconify()
            self.root.lift()
        except tk.TclError:
            pass

    def _toggle_chat_window(self) -> None:
        """Toggle main chat window visibility."""
        try:
            if self._chat_open:
                self.root.withdraw()
                self._chat_open = False
            else:
                self.root.deiconify()
                self.root.lift()
                self._chat_open = True
        except tk.TclError:
            pass

    def _auto_start_camera(self) -> None:
        if self._shutting_down:
            return
        # Read from config.yaml for gui settings
        auto_open = config.get("gui", "auto_open_camera", False)
        show_face = config.get("gui", "show_camera_window", False)
        animated_face_enabled = config.get("gui", "animated_face_enabled", True)
        face_mode = config.get("gui", "face_mode", "animated")
        
        # Always start camera service for background detection (continuous detection)
        if auto_open:
            camera_service().start()
        
        # Start face window if enabled
        if auto_open and animated_face_enabled:
            self._start_face_window(face_mode)
            if show_face:
                # Defer showing until event loop processes window creation
                self.root.after(100, self._show_face)
        # Chat window stays hidden until Aadi/Aami is detected

    def _start_face_window(self, face_mode: str) -> None:
        """Start the face window at startup based on face_mode."""
        if self._shutting_down:
            return
        try:
            if face_mode == "robot":
                compact = config.get("gui", "robot_face_compact", True)
            else:
                compact = config.get("gui", "animated_face_compact", True)
            self._face_window = start_face_window(self.root, compact=compact)
            
            # Initially hide it unless configured to show
            show_face = config.get("gui", "show_camera_window", False)
            if not show_face:
                self._face_window.hide()
            
            # Start face detection since camera service is running
            auto_open = config.get("gui", "auto_open_camera", False)
            if auto_open and self._face_recognition_enabled:
                self._start_face_detection()
        except Exception as exc:
            logger.error("Could not start face window: %s", exc)

    def _show_face(self) -> None:
        """Show the face window."""
        if self._face_window is not None and self._face_window.is_running():
            self._face_window.show()
            self._set_status("Face window shown")

    def _hide_face(self) -> None:
        """Hide the face window."""
        if self._face_window is not None and self._face_window.is_running():
            self._face_window.hide()
            self._set_status("Face window hidden")

    def _open_camera_window(self, compact: bool = False) -> None:
        """Show the face window and start camera/detection."""
        if self._shutting_down:
            return
        if self._face_window is not None and self._face_window.is_running():
            # Face window is already running, just show it
            self._show_face()
            if compact != self._face_window.compact:
                self._face_window.set_compact(compact)
            self._set_status("Face window is already open")
            return

        self._camera_generation += 1
        self._reset_greeting_state()
        try:
            face_mode = config.get("gui", "face_mode", "animated")
            if face_mode == "robot":
                cfg_compact = config.get("gui", "robot_face_compact", True)
            else:
                cfg_compact = config.get("gui", "animated_face_compact", True)
            self._face_window = start_face_window(self.root, compact=cfg_compact)
        except Exception as exc:
            logger.error("Could not start face window: %s", exc)
            self._show_chat()
            self._set_status(f"Face window error: {exc}")
            self._append(f"Desk Buddy: Face window error: {exc}\n", "error")
            return

        self._set_status("Face window starting...")
        self._start_face_detection()
        self._refresh_status_now()

    def _close_face_window(self) -> None:
        """Hide the face window.

        The shared camera keeps running in the background so the AI can still
        see through it (on-demand searches and snapshots still work). Only the
        face overlay is removed.
        """
        window = self._face_window
        if window is None or not window.is_running():
            self._face_window = None
            return
        try:
            window.hide()
        except Exception as exc:
            logger.debug(f"Face hide failed: {exc}")
        self._set_status("Face window hidden (camera still running)")

    def _close_camera(self) -> None:
        """Close the face window and release the shared camera."""
        window = self._face_window
        if window is None or not window.is_running():
            self._face_window = None
            self._set_status("Camera is already closed")
            return
        try:
            window.stop()
        except Exception as exc:
            logger.debug("Error closing face window: %s", exc)
        self._on_face_window_closed()
        self._set_status("Camera closed")

    # ---------------------------------------------------------------- cancel
    def _camera_tools(self):
        """Return the LLM camera tool executor, if available."""
        with self._buddy_lock:
            buddy = self.buddy
        if buddy is None:
            return None
        return getattr(buddy, "camera_tools", None)

    def _on_cancel(self) -> None:
        """Cancel the current in-progress camera operation (search/track/learn)."""
        tools = self._camera_tools()
        if tools is None:
            self._set_status("No camera operation in progress.")
            return
        try:
            result = tools.cancel_operation()
        except Exception as exc:
            logger.error("Cancel failed: %s", exc)
            self._set_status(f"Cancel error: {exc}")
            return
        self.cancel_btn.config(state=tk.DISABLED)
        self.current_search_var.set("Search: idle")
        window = self._face_window
        if self._face_window_alive():
            try:
                window.clear_target_box()
            except Exception:
                pass
        msg = result.get("message", "Cancelled.")
        self._set_status(msg)
        self._append(f"Desk Buddy: {msg}\n", "system")

    def _on_curiosity_toggle(self) -> None:
        """Enable/disable the curious independent-conversation personality."""
        enabled = bool(self.curiosity_var.get())
        try:
            config.set("curiosity", "enabled", enabled)
            config.set("curiosity", "silence", not enabled)
        except Exception as exc:
            logger.debug("Could not toggle curiosity: %s", exc)
        self._set_status(
            "Curiosity on" if enabled else "Curiosity off (silenced)"
        )

    def _ask_yes_no(self, title: str, message: str) -> bool:
        from tkinter import messagebox
        return bool(messagebox.askyesno(title, message, parent=self.root))

    def _on_face_window_closed(self) -> None:
        """Called when the face window actually terminates (runs on the Tk main thread).

        This happens when the window is destroyed, not when it's hidden.
        """
        self._face_window = None
        self._camera_generation += 1
        generation = self._camera_generation
        detector = self._face_detector
        # A new detector instance is created next time the face opens; the
        # old one is stopped in the teardown thread so its model load cannot
        # race with a fresh start.
        self._face_detector = None
        with self._state_lock:
            self._last_detections = []
            self._last_faces = []
        self._reset_greeting_state()
        self._detection_fps = 0.0
        self._set_detection_state(
            "standby" if self._object_detection_enabled else "off", ""
        )
        # Chat window only opens when Aadi/Aami is detected (not on face close)
        self._set_status("Face window ended")
        self._refresh_status_now()

        def teardown() -> None:
            if detector is not None:
                try:
                    detector.stop()
                except Exception:
                    pass
            if generation == self._camera_generation:
                # Don't stop camera_service here - keep it running in background for continuous detection
                pass

        threading.Thread(
            target=teardown, name="gui-face-teardown", daemon=True
        ).start()

    # ------------------------------------------------------- face detection
    def _start_face_detection(self) -> None:
        if not self._face_recognition_enabled:
            return
        if not self._face_window_alive():
            return
        detector = self._face_detector
        if detector is not None and detector.is_running:
            return
        if detector is None:
            detector = FaceDetector(
                svc=camera_service(), on_faces=self._on_faces
            )
            self._face_detector = detector
        detector.enabled = True
        try:
            detector.threshold = float(self.var_face_threshold.get())
        except (tk.TclError, ValueError):
            pass
        detector.start()
        self._refresh_status_now()

    def _stop_face_detection(self) -> None:
        detector = self._face_detector
        self._face_detector = None
        if detector is None:
            return
        detector.request_stop()
        threading.Thread(
            target=detector.stop, name="gui-face-stop", daemon=True
        ).start()
        self._refresh_status_now()

    def _on_faces(self, faces: List[dict]) -> None:
        """FaceDetector callback (runs on the face-recognition thread)."""
        faces = list(faces or [])
        with self._state_lock:
            self._last_faces = faces
        window = self._face_window
        if window is not None:
            try:
                self._ui_call(window.set_faces, faces)
            except Exception:
                pass

        if not faces:
            return
        # The camera may have been closed between the detector's frame read
        # and this callback; never greet or reopen anything after a close.
        if self._face_window is None:
            return

        # Only the two known people count as a detection. Unknown faces never
        # open the chat or trigger a greeting.
        label = ""
        for face in faces:
            candidate = str(face.get("label") or "")
            if face.get("confident") and candidate in ("Aadi", "Aami"):
                label = candidate
                break
        if not label:
            return

        # Requirement: the chat opens when Aami or Aadi is detected. The
        # face window stays visible; only the main window is revealed.
        self._ui_call(self._show_chat)

        # Show happy emotion on face when known person detected
        self._ui_call(lambda: self._face_window.set_emotion(Emotion.HAPPY) if self._face_window else None)

        if not self._greeting_enabled:
            return
        required = max(1, int(self._greeting_confirmations))
        start_greeting = False
        with self._greet_lock:
            if self._greeting_in_progress:
                return
            if label in self._greeted_labels:
                return
            for other in list(self._label_streak):
                if other != label:
                    self._label_streak[other] = 0
            self._label_streak[label] = self._label_streak.get(label, 0) + 1
            if self._label_streak[label] >= required:
                self._greeted_labels.add(label)
                self._greeting_in_progress = True
                start_greeting = True

        if start_greeting:
            threading.Thread(
                target=self._greet_person,
                args=(label,),
                name="gui-greeting",
                daemon=True,
            ).start()

    def _greet_person(self, label: str) -> None:
        greeting = {
            "Aadi": "Hi Aadi!",
            "Aami": "Hi Aami!",
        }.get(label, "Hi!")
        # Reveal the chat first, then show and speak the greeting. The camera
        # preview is intentionally left open.
        self._ui_call(self._show_chat)
        self._ui_call(self._append, f"Desk Buddy: {greeting}\n", "buddy")
        self._ui_call(self._set_status, f"Greeting: {greeting}")

        buddy = self._ensure_buddy_blocking(15.0)
        if buddy is not None:
            try:
                buddy.tts.speak(greeting)
            except Exception as exc:
                logger.error("Greeting TTS failed: %s", exc)
        else:
            time.sleep(0.5)

        with self._greet_lock:
            self._greeting_in_progress = False

    def _reset_greeting_state(self) -> None:
        with self._greet_lock:
            self._greeted_labels.clear()
            self._label_streak.clear()
            self._greeting_in_progress = False

    def _on_reset_greeting(self) -> None:
        self._reset_greeting_state()
        self._set_status("Greeting state reset")
        self._append(
            "Desk Buddy: Greeting state reset. The next recognised face "
            "will be greeted again.\n",
            "system",
        )

    # ---------------------------------------------------- object detection
    def _object_loop(self) -> None:
        """Continuous DEIMv2 detection with a long-lived model lease.

        The detector's ``detect`` acquires a short lease per frame.  Holding an
        extra lease here for as long as the preview is open keeps the model
        loaded between frames; releasing it when detection stops lets the
        shared model manager unload DEIMv2 immediately.
        """
        detector = self._object_detector
        if detector is None:
            return
        lease = None
        while not self._shutting_down:
            face_window_alive = self._face_window_alive()
            active = bool(
                self._object_detection_enabled
                and face_window_alive
                and camera_service().is_open
            )

            if active and lease is None:
                self._set_detection_state("loading", "")
                self._publish_detection([], "loading")
                try:
                    lease = get_model_manager().acquire(
                        MODEL_YOLO26, "live camera detection"
                    )
                except Exception as exc:
                    lease = None
                    with self._state_lock:
                        self._object_lease = None
                    self._set_detection_state("error", str(exc))
                    self._publish_detection([], "error")
                    # The manager has its own failure cooldown; do not spin.
                    self._sleep_while_active(5.0)
                    continue

                # Detection may have been switched off, the preview closed or
                # shutdown may have started while the model was loading.
                if self._shutting_down or not self._detection_is_active():
                    with self._state_lock:
                        self._object_lease = None
                    try:
                        lease.release()
                    except Exception:
                        pass
                    lease = None
                    self._detection_fps = 0.0
                    disabled = not self._object_detection_enabled
                    self._set_detection_state(
                        "off" if disabled else "standby", ""
                    )
                    self._publish_detection(
                        [], "off" if disabled else "standby"
                    )
                    continue

                with self._state_lock:
                    self._object_lease = lease
                self._set_detection_state("running", "")
            elif not active and lease is not None:
                with self._state_lock:
                    self._object_lease = None
                try:
                    lease.release()
                except Exception:
                    pass
                lease = None
                self._detection_fps = 0.0
                disabled = not self._object_detection_enabled
                self._set_detection_state(
                    "off" if disabled else "standby", ""
                )
                self._publish_detection(
                    [], "off" if disabled else "standby"
                )

            if active:
                frame = camera_service().get_frame()
                if frame is not None and not self._shutting_down:
                    started = time.perf_counter()
                    detections = detector.detect(frame)
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    if self._shutting_down:
                        continue
                    now = time.monotonic()
                    previous = self._last_detection_at
                    with self._state_lock:
                        self._last_detections = detections
                        self._last_detection_at = now
                    # Check for unfamiliar objects the curious AI can ask about.
                    self._curiosity_check(frame, detections)
                    if previous:
                        delta = max(1e-3, now - previous)
                        instant = 1.0 / delta
                        self._detection_fps = (
                            instant if self._detection_fps <= 0.0
                            else 0.7 * self._detection_fps + 0.3 * instant
                        )
                    if detector.last_error and not detections:
                        self._set_detection_state("error", detector.last_error)
                    else:
                        self._set_detection_state("running", "")
                    # Continuous detection keeps _last_detections fresh for
                    # on-demand tools, but does NOT draw boxes around every
                    # object. Boxes are only drawn for an active search target
                    # (yellow), set via set_target_box from a find request.

            self._sleep_while_active(max(0.1, float(self._detection_interval)))

        with self._state_lock:
            self._object_lease = None
        if lease is not None:
            try:
                lease.release()
            except Exception:
                pass

    def _detection_is_active(self) -> bool:
        return bool(
            self._object_detection_enabled
            and self._face_window_alive()
            and camera_service().is_open
        )

    def _sleep_while_active(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not self._shutting_down and time.monotonic() < deadline:
            time.sleep(0.05)

    def _set_detection_state(self, state: str, error: str) -> None:
        changed = state != self._detection_state or error != self._detection_error
        self._detection_state = state
        self._detection_error = error
        if changed and state == "error" and error:
            logger.warning("Live object detection error: %s", error)
        elif changed:
            logger.info("Live object detection: %s", state)

    def _publish_detection(
        self,
        detections: List[dict],
        state: str,
        inference_ms: Optional[float] = None,
    ) -> None:
        # No preview process to update; detection state is tracked for camera tools
        pass

    def _latest_detections(self) -> List[dict]:
        with self._state_lock:
            return list(self._last_detections)

    def _last_detection_age(self) -> float:
        with self._state_lock:
            last = self._last_detection_at
        return (time.monotonic() - last) if last else float("inf")

    def _detection_stats(self) -> dict:
        detector = self._object_detector
        return {
            "model": YOLO_DISPLAY_NAME,
            "model_loaded": bool(detector and detector.is_loaded),
            "inference_ms": round(
                float(detector.last_inference_ms) if detector else 0.0, 1
            ),
            "object_count": len(self._latest_detections()),
            "fps": round(self._detection_fps, 2),
            "state": self._detection_state,
            "error": self._detection_error,
        }

    def _detection_stats_line(self) -> str:
        detector = self._object_detector
        if not self._object_detection_enabled:
            return f"{YOLO_DISPLAY_NAME}: disabled"
        if self._detection_state == "error":
            return f"{YOLO_DISPLAY_NAME}: error — {self._detection_error}"
        if self._detection_state == "loading":
            return f"{YOLO_DISPLAY_NAME}: loading model..."
        if self._detection_state == "standby":
            return f"{YOLO_DISPLAY_NAME}: standby (camera closed)"
        inference = float(detector.last_inference_ms) if detector else 0.0
        count = len(self._latest_detections())
        try:
            mem_count = get_object_memory().count()
            mem_suffix = f", memory {mem_count}/20"
        except Exception:
            mem_suffix = ""
        return (
            f"{YOLO_DISPLAY_NAME}: {self._detection_fps:.1f} FPS, "
            f"{inference:.0f} ms inference, {count} object"
            f"{'s' if count != 1 else ''}{mem_suffix}"
        )

    # ---------------------------------------------------------------- curiosity
    def _curiosity_enabled(self) -> bool:
        return bool(self.curiosity_var.get()) and get_personality().can_speak()

    def _curiosity_check(self, frame, detections: List[dict]) -> None:
        """When an unfamiliar object is seen and curiosity allows, ask 'What is that?'"""
        try:
            if not self._curiosity_enabled():
                return
            if not get_personality().ask_about_unknown:
                return
            now = time.monotonic()
            if now - self._last_curiosity_at < 8.0:
                return  # don't re-ask too often
            with self._curiosity_lock:
                if self._curiosity_pending is not None:
                    return  # already waiting for an answer
            memory = get_object_memory()
            known = set(memory.names())
            for det in detections:
                label = str(det.get("label") or "").strip().lower()
                if not label or label in ("object", "person"):
                    continue
                if label in known:
                    continue
                box = det.get("box")
                if not box:
                    continue
                crop = crop_detection(frame, box)
                if crop is None:
                    continue
                # Confirm it's truly unfamiliar via the memory embedding.
                match, _score = memory.recognize(crop)
                if match is not None:
                    continue
                with self._curiosity_lock:
                    if self._curiosity_pending is not None:
                        return
                    self._curiosity_pending = {
                        "label": label,
                        "box": [float(v) for v in box],
                        "crop": crop.copy(),
                        "at": now,
                    }
                self._last_curiosity_at = now
                self._ask_about_unfamiliar(label)
                return
        except Exception as exc:
            logger.debug("Curiosity check failed: %s", exc)

    def _ask_about_unfamiliar(self, label: str) -> None:
        """Speak 'What is that?' once and record the remark for cooldown."""
        get_personality().record_remark()
        phrase = f"What is that {label}?"
        buddy = self.buddy
        tts = getattr(buddy, "tts", None) if buddy is not None else None
        if tts is not None:
            threading.Thread(
                target=self._speak_phrase, args=(tts, phrase),
                name="gui-curiosity-tts", daemon=True,
            ).start()
        self._ui_call(self._append, f"Desk Buddy: {phrase}\n", "buddy")
        self._ui_call(self._set_status, f"Curious: what is that {label}?")

    @staticmethod
    def _speak_phrase(tts, phrase: str) -> None:
        try:
            tts.speak(phrase)
        except Exception as exc:  # never crash the curiosity path
            logger.debug("Curiosity TTS failed: %s", exc)

    def _handle_curiosity_response(self, text: str) -> Optional[str]:
        """If the user is naming a pending unfamiliar object, save it to memory.

        Returns a spoken/displayed response string when handled, else ``None``.
        Only the object's name is saved ("That's a battery" -> "battery").
        """
        with self._curiosity_lock:
            pending = self._curiosity_pending
        if pending is None:
            return None
        name = extract_object_name(text)
        if not name:
            return None
        with self._curiosity_lock:
            crop = self._curiosity_pending.get("crop") if self._curiosity_pending else None
            self._curiosity_pending = None
        if crop is None:
            return None
        tools = self._camera_tools()
        if tools is None:
            return "I couldn't save that — camera tools are unavailable."
        try:
            result = tools.execute(
                "learn_object",
                {
                    "name": name,
                    "description": f"Learned via curiosity: {pending.get('label')}",
                },
            )
        except Exception as exc:
            logger.error("Curiosity learn failed: %s", exc)
            return f"I couldn't remember '{name}': {exc}"
        if not result.get("ok"):
            return result.get("error", f"Could not remember '{name}'.")
        self._ui_call(self._set_status, f"Remembered {name}")
        self._refresh_status_now()
        return f"Got it — that's a {name}. I'll remember it."

    def _run_detection(self, frame, threshold: Optional[float] = None):
        """Run one detection pass for the camera tools (GUI thread-safe)."""
        detector = self._object_detector
        if detector is None or frame is None:
            return [], 0.0
        started = time.perf_counter()
        detections = detector.detect(frame, threshold=threshold)
        elapsed = (time.perf_counter() - started) * 1000.0
        now = time.monotonic()
        with self._state_lock:
            self._last_detections = list(detections)
            self._last_detection_at = now
        return detections, elapsed

    # ------------------------------------------------------- camera actions
    def _on_camera_detection_toggle(self, enabled: bool) -> None:
        """Detection checkbox in the camera preview window."""
        try:
            self.var_object_enabled.set(bool(enabled))
        except tk.TclError:
            pass
        self._on_object_toggle()

    def _move_car(self, direction: str) -> None:
        """Send a movement command to the car."""
        # Run car command in background to avoid blocking UI
        def _run_car_command():
            buddy = self.buddy
            if buddy is None or buddy.car_tools is None:
                self._ui_call(lambda: self._append("Desk Buddy: Car not initialized.\n", "error"))
                self._ui_call(lambda: self._set_status("Car not available"))
                return
            if direction == "stop":
                result = buddy.car_tools.execute("car_stop", {}, user_message="stop")
            else:
                result = buddy.car_tools.execute("car_move", {"direction": direction}, user_message=f"move {direction}")
            
            if result.get("ok"):
                self._ui_call(lambda: self._append(f"Desk Buddy: {result.get('message', f'Moving {direction}')}\n", "buddy"))
                self._ui_call(lambda: self._set_status(result.get('message', f'Moving {direction}')))
            else:
                self._ui_call(lambda: self._append(f"Desk Buddy: {result.get('error', 'Command failed')}\n", "error"))
                self._ui_call(lambda: self._set_status(f"Car error: {result.get('error', 'Unknown')}"))
        
        threading.Thread(target=_run_car_command, name="gui-car-move", daemon=True).start()

    def _take_picture(self) -> None:
        """Capture the current frame into ``captured_photos``."""
        if not camera_service().is_open:
            self._append(
                "Desk Buddy: Camera is not running yet — opening it now.\n",
                "system",
            )
            self._open_camera_window()
            self.root.after(600, lambda: self._take_picture_retry(0))
            return
        self._capture_now()

    def _take_picture_retry(self, attempt: int) -> None:
        if self._shutting_down:
            return
        if camera_service().is_open:
            self._capture_now()
            return
        if attempt >= 5:
            self._set_status("Camera did not start — picture not taken")
            self._append(
                "Desk Buddy: The camera did not start in time, so no picture "
                "was taken. Check the camera connection.\n",
                "error",
            )
            return
        self._set_status("Waiting for the camera...")
        self.root.after(700, lambda: self._take_picture_retry(attempt + 1))

    def _capture_now(self) -> None:
        """Take a picture on a background worker so the UI stays responsive."""
        if self.photo_store is None:
            self._set_status("Photo folder is unavailable")
            self._append(
                "Desk Buddy: The captured-photo folder is unavailable, so no "
                "picture was taken.\n",
                "error",
            )
            return
        self._set_status("Taking picture...")
        threading.Thread(
            target=self._capture_worker, name="gui-capture", daemon=True
        ).start()

    def _capture_worker(self) -> None:
        try:
            info = self._capture_photo_sync()
        except Exception as exc:
            logger.error("Take picture failed: %s", exc)
            self._ui_call(self._capture_failed, str(exc))
            return
        self._ui_call(self._on_photo_saved, info)

    def _capture_photo_sync(self) -> PhotoInfo:
        """Capture + save in ``captured_photos``; safe on any worker thread."""
        store = self.photo_store
        if store is None:
            raise PhotoStorageError("The captured-photo folder is unavailable.")

        # Make sure the preview/service is running.  The actual save happens
        # here on the worker thread, never on the Tk thread.
        if not camera_service().is_open:
            self._ui_call(self._open_camera_window)
        if not camera_service().is_open:
            camera_service().start()

        deadline = time.monotonic() + 6.0
        frame = None
        while time.monotonic() < deadline:
            frame = camera_service().get_frame()
            if frame is not None:
                break
            time.sleep(0.1)
        if frame is None:
            raise PhotoStorageError(
                "The camera has no frame yet, so no picture was taken. "
                "Try again in a moment."
            )
        return store.save_frame(frame)

    def _capture_photo_for_tool(self) -> PhotoInfo:
        """Adapter entry point used by the LLM take_picture tool."""
        info = self._capture_photo_sync()
        self._ui_call(self._on_photo_saved, info)
        return info

    def _capture_failed(self, error: str) -> None:
        self._set_status(f"Picture error: {error}")
        self._append(f"Desk Buddy: Picture error: {error}\n", "error")

    def _on_photo_saved(self, info: PhotoInfo) -> None:
        self._last_photo_path = info.path
        self._set_status(f"Photo saved: {info.filename}")
        self._append(
            f"Desk Buddy: Photo saved as {info.filename} "
            f"(taken {info.display_time}) in {info.location}.\n",
            "buddy",
        )
        self._refresh_gallery(force=True)

    def _save_picture(self) -> None:
        """Export a photo to a user-chosen file.

        The captured copy always stays in ``captured_photos``; this dialog only
        writes an extra copy wherever the user asks.
        """
        initial = ""
        if self._last_photo_path and os.path.exists(self._last_photo_path):
            initial = Path(self._last_photo_path).name
        try:
            save_path = filedialog.asksaveasfilename(
                parent=self.root,
                title="Save Picture",
                defaultextension=".jpg",
                initialfile=initial or "desk_buddy_photo.jpg",
                filetypes=[("JPEG image", "*.jpg"), ("All files", "*.*")],
            )
        except tk.TclError as exc:
            self._set_status(f"Save dialog error: {exc}")
            return
        if not save_path:
            self._set_status("Save cancelled")
            return

        self._set_status("Saving picture...")
        threading.Thread(
            target=self._export_photo_worker,
            args=(save_path,),
            name="gui-photo-export",
            daemon=True,
        ).start()

    def _export_photo_worker(self, save_path: str) -> None:
        source = self._last_photo_path
        if not source or not os.path.exists(source):
            try:
                info = self._capture_photo_sync()
                source = info.path
                self._ui_call(self._on_photo_saved, info)
            except Exception as exc:
                self._ui_call(self._export_failed, str(exc))
                return
        try:
            shutil.copyfile(source, save_path)
        except Exception as exc:
            logger.error("Copy picture failed: %s", exc)
            self._ui_call(self._export_failed, str(exc))
            return
        self._ui_call(self._export_succeeded, save_path)

    def _export_succeeded(self, save_path: str) -> None:
        self._set_status("Picture saved")
        self._append(f"Desk Buddy: Picture saved: {save_path}\n", "buddy")

    def _export_failed(self, error: str) -> None:
        self._set_status(f"Save picture failed: {error}")
        self._append(f"Desk Buddy: Save picture failed: {error}\n", "error")

    # ---------------------------------------------------- camera commands
    _OPEN_RE = re.compile(
        r"\b(open|start|turn\s+on|enable|show|activate)\b.*\bcamera\b",
        re.IGNORECASE,
    )
    _CLOSE_RE = re.compile(
        r"\b(close|stop|turn\s+off|disable|hide)\b.*\bcamera\b",
        re.IGNORECASE,
    )
    _TAKE_RE = re.compile(
        r"\b(take|capture|click|snap|grab)\b.*\b(picture|photo|image|pic)\b",
        re.IGNORECASE,
    )
    _SAVE_RE = re.compile(
        r"\b(save|keep|store)\b.*\b(picture|photo|image|pic)\b",
        re.IGNORECASE,
    )
    _SEE_RE = re.compile(
        r"\b(what|who|tell|identify)\b.*\b(see|seeing|looking\s+at|spot|notice|detect|find|identify|object|item)\b", re.IGNORECASE
    )
    _SCENE_RE = re.compile(
        r"\b(what|describe|tell|show).*\b(scene|view|area|desk|room|nearby|around|in\s+front|near\s+me|here|on\s+my\s+desk)\b", re.IGNORECASE
    )
    _SCAN_RE = re.compile(
        r"\b(scan|check|look|observe|examine|inspect)\b.*\b(around|desk|area|room|here|what|near)\b", re.IGNORECASE
    )

    def _camera_command_from_text(self, text: str) -> Optional[str]:
        """Deterministic camera command router used by typed and voice input.

        Returns a spoken/displayed response for camera commands, or ``None``
        when the text is normal conversation.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        lowered = cleaned.lower().rstrip(".!?")

        if self._OPEN_RE.search(lowered) or lowered in (
            "camera on",
            "open the camera",
        ):
            self._ui_call(self._open_camera_window)
            return "Opening the camera."
        if self._CLOSE_RE.search(lowered) or lowered in (
            "camera off",
            "close the camera",
        ):
            self._ui_call(self._close_camera)
            return "Closing the camera."
        if self._TAKE_RE.search(lowered):
            # Photo requests go through the LLM/tool system so multi-step
            # commands ("take a picture and show it to me") work.  The
            # deterministic photo router is the fallback when no provider is
            # available, so returning None never loses the command.
            return None
        if self._SAVE_RE.search(lowered):
            self._ui_call(self._save_picture)
            return "Opening the save dialog."
        if (
            self._SEE_RE.search(lowered)
            or self._SCENE_RE.search(lowered)
            or self._SCAN_RE.search(lowered)
            or "what's in front" in lowered
            or "what is in front" in lowered
            or "describe the scene" in lowered
            or "what can you see" in lowered
            or "what do you see" in lowered
            or "what's on my desk" in lowered
            or "what is on my desk" in lowered
            or "what's here" in lowered
            or "what is here" in lowered
            or "identify" in lowered
            or "what object" in lowered
            or "what item" in lowered
        ):
            return self._describe_scene()
        return None

    def _describe_scene(self) -> str:
        if not camera_service().is_open:
            return (
                "The camera is off right now. Say 'open camera' or press "
                "Open Camera."
            )
        with self._state_lock:
            detections = list(self._last_detections)
            faces = list(self._last_faces)

        object_labels: List[str] = []
        for det in detections:
            label = det.get("label")
            if label and label not in object_labels:
                object_labels.append(str(label))
        face_labels: List[str] = []
        for face in faces:
            label = face.get("label")
            if label and face.get("confident") and label not in face_labels:
                face_labels.append(str(label))

        parts: List[str] = []
        if face_labels:
            parts.append("I recognise " + ", ".join(face_labels))
        if object_labels:
            parts.append("I can see " + ", ".join(object_labels[:6]))
        if not parts:
            return "The camera is on, but I don't see anything clearly right now."
        return ". ".join(parts) + "."

    # ------------------------------------------------------------ settings
    def _collect_settings(self) -> Dict[str, Any]:
        self.settings = {
            "audio": {
                "input_mode": self.var_input_mode.get(),
                "tts_enabled": bool(self.var_tts_enabled.get()),
                "cooldown_ms": int(self.var_cooldown.get()),
            },
            "llm": {
                "temperature": float(self.var_temperature.get()),
                "max_new_tokens": int(self.var_max_tokens.get()),
                "ollama_model": self.var_model.get().strip(),
            },
            "vision": {
                "detection_interval": float(
                    self.var_detection_interval.get()
                ),
                "detection_threshold": float(
                    self.var_detection_threshold.get()
                ),
                "face_threshold": float(self.var_face_threshold.get()),
            },
        }
        return self.settings

    def _apply_settings_to_config(self) -> None:
        """Apply GUI settings to the in-memory config (never rewrites YAML)."""
        audio = self.settings.get("audio", {})
        llm = self.settings.get("llm", {})
        vision = self.settings.get("vision", {})

        config.set("audio", "input_mode", audio.get("input_mode", "voice"))
        config.set("audio", "cooldown_ms", int(audio.get("cooldown_ms", 200)))
        config.set("tts", "enabled", bool(audio.get("tts_enabled", True)))

        config.set("llm", "temperature", float(llm.get("temperature", 0.7)))
        config.set(
            "llm", "max_new_tokens", int(llm.get("max_new_tokens", 80))
        )
        config.set(
            "llm",
            "ollama_model",
            str(llm.get("ollama_model", "qwen3.5:4b")),
        )

        config.set(
            "face_recognition",
            "enabled",
            True,
        )
        config.set(
            "face_recognition",
            "threshold",
            float(vision.get("face_threshold", 0.25)),
        )
        config.set(
            "vision",
            "detection_enabled",
            True,
        )
        config.set(
            "vision",
            "detection_interval_sec",
            float(vision.get("detection_interval", 0.5)),
        )
        config.set(
            "vision",
            "score_threshold",
            float(vision.get("detection_threshold", 0.25)),
        )

    def _save_settings(self) -> bool:
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_name(SETTINGS_PATH.name + ".tmp")
            with open(tmp, "w") as fh:
                json.dump(self.settings, fh, indent=2)
            os.replace(tmp, SETTINGS_PATH)
            return True
        except Exception as exc:
            logger.error("Could not save GUI settings: %s", exc)
            return False

    def _apply_live_settings(self) -> None:
        self._face_recognition_enabled = True
        self._object_detection_enabled = True
        self._detection_interval = float(self.var_detection_interval.get())
        detector = self._object_detector
        if detector is not None:
            try:
                detector.set_threshold(float(self.var_detection_threshold.get()))
            except (tk.TclError, ValueError):
                pass
        window = self._face_window
        if window is not None:
            try:
                window.set_detection_enabled(True)
            except Exception:
                pass
        buddy = self.buddy
        if buddy is not None:
            self._apply_settings_to_live_buddy(buddy)
        face_detector = self._face_detector
        if face_detector is not None:
            try:
                face_detector.threshold = float(self.var_face_threshold.get())
            except (tk.TclError, ValueError):
                pass
        self._refresh_status_now()

    def _on_apply_settings(self) -> None:
        try:
            self._collect_settings()
        except (tk.TclError, ValueError, TypeError) as exc:
            self._set_status(f"Settings error: {exc}")
            self._append(
                f"Desk Buddy: Could not apply settings: {exc}\n", "error"
            )
            return
        self._apply_settings_to_config()
        self._apply_live_settings()
        saved = self._save_settings()
        if saved:
            self._set_status("Settings applied and saved")
            self._append(
                "Desk Buddy: Settings applied and saved to "
                f"{SETTINGS_PATH}.\n",
                "system",
            )
        else:
            self._set_status("Settings applied (could not save)")
            self._append(
                "Desk Buddy: Settings applied, but they could not be saved "
                "to disk.\n",
                "error",
            )

    def _on_apply_llm_settings(self) -> None:
        self._on_apply_settings()
        self._set_status("LLM settings applied")

    def _on_input_mode_changed(self) -> None:
        mode = self.var_input_mode.get()
        config.set("audio", "input_mode", mode)
        self._set_status(f"Input mode: {mode}")

    def _on_tts_toggle(self) -> None:
        enabled = bool(self.var_tts_enabled.get())
        config.set("tts", "enabled", enabled)
        buddy = self.buddy
        if buddy is not None:
            buddy.tts.enabled = enabled
        self._set_status(f"Text-to-speech {'enabled' if enabled else 'disabled'}")

    def _on_detection_threshold_changed(self) -> None:
        detector = self._object_detector
        try:
            value = float(self.var_detection_threshold.get())
        except (tk.TclError, ValueError):
            return
        if detector is not None:
            detector.set_threshold(value)
        config.set("vision", "score_threshold", value)
        self._set_status(f"Detection threshold: {value:.2f}")
        self._refresh_status_now()

    # ----------------------------------------------------------- microphone
    def _on_test_microphone(self) -> None:
        self.test_mic_btn.config(state=tk.DISABLED)
        self._set_status("Testing microphone for 2.5 seconds — speak now...")
        threading.Thread(
            target=self._test_microphone_worker,
            name="gui-mic-test",
            daemon=True,
        ).start()

    def _test_microphone_worker(self) -> None:
        capture = AudioCapture()
        peak = 0.0
        chunks = 0
        error = ""
        try:
            if not capture.start():
                error = capture.last_error or "no input device found"
            else:
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline:
                    chunk = capture.get_audio_chunk(timeout=0.2)
                    if chunk is not None and len(chunk):
                        chunks += 1
                        peak = max(
                            peak,
                            float(np.sqrt(np.mean(np.asarray(chunk) ** 2))),
                        )
        except Exception as exc:
            error = str(exc)
        finally:
            try:
                capture.stop()
            except Exception:
                pass

        device = getattr(capture, "active_device_name", "") or "default device"
        if error:
            message = f"Microphone error: {error}"
            tag = "error"
        elif peak >= 0.01:
            message = (
                f"Microphone works on {device} (level {peak:.3f})."
            )
            tag = "buddy"
        elif chunks:
            message = (
                f"Microphone opened on {device}, but it was silent "
                f"(level {peak:.3f}). Speak during the test."
            )
            tag = "system"
        else:
            message = (
                f"Microphone opened on {device}, but no audio arrived."
            )
            tag = "error"

        def finish() -> None:
            self.test_mic_btn.config(state=tk.NORMAL)
            self._append(f"Desk Buddy: {message}\n", tag)
            self._set_status(message)

        self._ui_call(finish)

    # ------------------------------------------------------------- shutdown
    def _on_main_close(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        set_gui(None)
        logger.info("GUI: shutting down")

        self._stop_requested = True

        # Stop producers before unloading models: the face worker and the
        # object loop hold leases, so unloading underneath them would race an
        # in-flight inference.
        detector = self._face_detector
        self._face_detector = None
        if detector is not None:
            try:
                detector.stop()
            except Exception:
                pass

        face_window = self._face_window
        self._face_window = None
        if face_window is not None:
            try:
                face_window.stop()
            except Exception:
                pass

        try:
            camera_service().stop()
        except Exception:
            pass

        thread = self._object_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)

        buddy = self.buddy
        if buddy is not None:
            try:
                buddy.stop()
            except Exception:
                pass

        try:
            get_model_manager().unload_all(force=True)
        except Exception:
            pass

        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = DeskBuddyGUI()
    app.run()


if __name__ == "__main__":
    main()
