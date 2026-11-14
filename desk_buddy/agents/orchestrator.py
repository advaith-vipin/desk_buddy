"""Multi-Agent Orchestrator for Desk Buddy.

Coordinates two independent agents:

  * VisionAgent — live camera preview + object identification (LLM).
  * ConversationAgent — talk + reminders/tasks CRUD (create/read/update/
    delete/complete/snooze) + general chat.

The mic/camera/audio are owned by the orchestrator so they are started once
and shared safely — no double-open crashes. Each agent runs on its own thread
so the camera preview never freezes while the LLM thinks, and the mic never
blocks the vision loop.
"""

from __future__ import annotations

import threading
import time
import queue
from typing import Optional, Callable

from desk_buddy.agents.vision_agent import VisionAgent
from desk_buddy.agents.conversation_agent import ConversationAgent
from desk_buddy.audio.capture import AudioCapture
from desk_buddy.stt.engine import STTEngine
from desk_buddy.utils.logging import state_logger, logger
from desk_buddy.utils.config import config


class MultiAgentOrchestrator:
    """Holds the camera, mic, STT, and both agents. Single entry point."""

    def __init__(
        self,
        on_vision_label: Optional[Callable[[str], None]] = None,
        on_speak: Optional[Callable[[str], None]] = None,
        on_ui_event: Optional[Callable[[str, Optional[str]], None]] = None,
    ):
        self.on_vision_label = on_vision_label
        self.on_speak = on_speak
        self.on_ui_event = on_ui_event

        # --- Vision agent (camera + object ID) ---
        cam_index = int(config.get('vision', 'camera_index', 0))
        cam_w = int(config.get('vision', 'frame_width', 640))
        cam_h = int(config.get('vision', 'frame_height', 480))
        self.vision = VisionAgent(
            camera_index=cam_index,
            frame_width=cam_w,
            frame_height=cam_h,
            cooldown_sec=2.0,
            on_identified=self._on_vision_identified,
        )

        # --- Conversation agent (talk + CRUD) ---
        self.conversation = ConversationAgent(on_speak=self._on_speak)

        # --- Shared mic + STT (owned here so nothing double-opens) ---
        self.audio = AudioCapture()
        self.stt = STTEngine()

        # --- Control ---
        self._running = False
        self._mic_thread: Optional[threading.Thread] = None
        self._ui_queue: queue.Queue = queue.Queue()
        self._last_mic_warning = 0.0

    # ------------------------------------------------------------------- start
    def start(self) -> None:
        """Start both agents + the mic loop."""
        logger.info("Starting multi-agent orchestrator...")

        # Start vision (camera) first — it never blocks.
        self.vision.start()

        # Start conversation agent (initializes DB + LLM + STT + TTS lazily).
        self.conversation._ensure()

        # Pre-warm STT so the first mic turn is fast.
        threading.Thread(target=self.stt.initialize, daemon=True).start()

        self._running = True
        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()
        logger.info("Multi-agent orchestrator started.")

    # ------------------------------------------------------------------- mic ---
    def _mic_loop(self) -> None:
        """Half-duplex voice loop: listen -> STT -> conversation agent -> speak.

        Runs on its own thread. Any exception is caught and logged so one bad
        turn never kills the mic or the vision preview.
        """
        state_logger.set_state('IDLE')
        mic_failures = 0

        while self._running:
            try:
                # --- LISTEN ---
                self._emit('listening')
                state_logger.set_state('LISTENING')

                if not self.audio.start():
                    mic_failures += 1
                    now = time.monotonic()
                    if now - self._last_mic_warning > 10.0:
                        self._last_mic_warning = now
                        detail = getattr(self.audio, 'last_error', '') or ""
                        self._emit('error', f"Mic unavailable: {detail}")
                    time.sleep(1.0)
                    continue
                mic_failures = 0

                audio = self.audio.capture_utterance()
                self.audio.stop()

                if audio is None or len(audio) == 0:
                    time.sleep(0.5)
                    continue

                # --- STT ---
                self._emit('transcribing')
                state_logger.set_state('TRANSCRIBING')
                text, confidence = self.stt.transcribe(audio)

                if text is None or not text.strip():
                    self._emit('input', '')
                    self._speak("Sorry, I didn't catch that.")
                    time.sleep(0.3)
                    continue

                self._emit('input', text.strip())

                # --- CONVERSATION AGENT (CRUD + chat) ---
                self._emit('thinking')
                state_logger.set_state('THINKING')
                response = self.conversation.handle_text(text, confidence)

                if response:
                    self._emit('output', response)
                    self._speak(response)

                state_logger.set_state('IDLE')
                time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Mic loop error: {e}")
                state_logger.set_state('ERROR')
                try:
                    self.audio.stop()
                except Exception:
                    pass
                time.sleep(1.0)

    # ------------------------------------------------------------- callbacks -
    def _on_vision_identified(self, label: str) -> None:
        """Vision agent found an object — forward to UI callback."""
        if self.on_vision_label:
            try:
                self.on_vision_label(label)
            except Exception:
                pass

    def _on_speak(self, text: str) -> None:
        """Conversation agent wants to speak — forward to UI callback."""
        if self.on_speak:
            try:
                self.on_speak(text)
            except Exception:
                pass

    def _emit(self, event: str, payload: Optional[str] = None) -> None:
        """Forward UI events."""
        if self.on_ui_event:
            try:
                self.on_ui_event(event, payload)
            except Exception:
                pass

    # ---------------------------------------------------------------- frame ---
    def latest_frame(self):
        """Most recent camera frame (RGB) for the preview to draw."""
        return self.vision.latest_frame()

    def latest_label(self) -> str:
        """Most recent object-identification label."""
        return self.vision.latest_label()

    # ------------------------------------------------------------------- stop
    def stop(self) -> None:
        """Stop everything cleanly."""
        logger.info("Stopping multi-agent orchestrator...")
        self._running = False

        try:
            self.audio.stop()
        except Exception:
            pass

        try:
            self.vision.stop()
        except Exception:
            pass

        try:
            self.conversation.stop()
        except Exception:
            pass

        state_logger.set_state('IDLE')
        logger.info("Multi-agent orchestrator stopped.")
