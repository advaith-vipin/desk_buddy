"""Vision Agent — identifies objects in live camera frames via a single LLM.

Responsibilities:
  * Reads frames from the shared :class:`desk_buddy.camera_service.CameraService`
    (singleton) so the preview window and this agent never open the Pi camera
    twice — opening it twice raises "camera already in use".
  * Continuously captures frames and asks the vision LLM "Identify this".
  * Returns a short object label (+ confidence) for the UI to overlay.

Runs in its own thread so it never blocks the conversation agent or the mic.
The chat LLM and this vision agent both call the local Ollama server from
separate threads; Ollama serialises requests internally and every Ollama call
carries a hard timeout + try/except, so a slow or failing vision turn can
never stall or crash the conversation.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Callable

import cv2

from desk_buddy.camera_service import camera_service
from desk_buddy.vision.engine import VisionEngine
from desk_buddy.vision.object_detector import ObjectDetector
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


class VisionAgent:
    """Single-model vision identification agent.

    Polls the latest camera frame at a fixed interval and asks the vision LLM
    to identify what is in view. Results are pushed to a callback so the UI
    can draw a box + label without the preview thread ever waiting on the LLM.
    """

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        cooldown_sec: float = 2.0,
        on_identified: Optional[Callable[[str], None]] = None,
    ):
        # camera_index / frame_width / frame_height are kept for signature
        # compatibility; the actual device is configured in config.yaml under
        # [vision] and opened once by the shared CameraService.
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cooldown_sec = cooldown_sec
        self.on_identified = on_identified

        self.svc = camera_service()
        self._vision = VisionEngine()
        self._object_detector = ObjectDetector()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        self._current_frame = None
        self._current_detections: list[dict] = []
        self._last_identify_time = 0.0
        self._current_label = "identifying..."
        self._label_lock = threading.Lock()
        self._started = False
        self._failures = 0
        self._max_failures = 3

    # ------------------------------------------------------------------ start
    def start(self) -> bool:
        """Open the shared camera and launch the identification loop.

        Idempotent: calling it again while already running returns True.
        """
        if self._started:
            return True
        try:
            # Only open the camera when vision is enabled; otherwise there is
            # nothing to detect.
            if not bool(config.get("vision", "enabled", True)):
                logger.info("VisionAgent: vision disabled in config, not starting camera")
                self._started = True
                self._running = True
                return True
            self.svc.start()
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            self._started = True
            if self.svc.is_open:
                logger.info("VisionAgent started on shared camera index %s",
                            self.svc.camera.index)
            else:
                # CameraService keeps retrying in the background; the loop
                # below picks up frames as soon as the device is available.
                logger.info(
                    "VisionAgent waiting for the shared camera to become available"
                )
            return True
        except Exception as e:
            logger.error(f"VisionAgent start failed: {e}")
            return False

    # -------------------------------------------------------------------- loop
    def _loop(self) -> None:
        """Continuously grab frames + run LLM identification on a schedule."""
        while self._running:
            frame = None
            if self.svc.is_open:
                frame = self.svc.get_frame()
                if frame is not None:
                    with self._lock:
                        self._current_frame = frame

            now = time.monotonic()
            if (
                frame is not None
                and now - self._last_identify_time >= self.cooldown_sec
            ):
                self._last_identify_time = now
                # Back off after repeated failures so we don't spam Ollama
                # when the model isn't pulled or the server is down.
                if self._failures >= self._max_failures:
                    time.sleep(2.0)  # longer wait before retrying
                threading.Thread(
                    target=self._identify_frame, args=(frame,), daemon=True
                ).start()

            time.sleep(0.05)  # ~20 FPS frame grab, LLM runs on its own schedule

    def _identify_frame(self, frame) -> None:
        """Run fast object detection on the frame and publish the label."""
        try:
            detections = self._object_detector.detect(frame)
            labels = list(dict.fromkeys(
                d["label"] for d in detections if d.get("label")))
            label = ", ".join(labels[:4])
            with self._lock:
                self._current_detections = detections
        except Exception as e:
            logger.error(f"VisionAgent identification failed: {e}")
            self._failures += 1
            return

        if detections:
            self._failures = 0  # success, reset backoff
        else:
            self._failures += 1

        with self._label_lock:
            self._current_label = label

        if self.on_identified and label:
            try:
                self.on_identified(label)
            except Exception:
                pass

    # ---------------------------------------------------------------- frame ---
    def latest_frame(self):
        """Return the most recent frame (RGB, mirrored) for the preview thread.

        Thread-safe: reads from the shared camera service's latest cached frame.
        """
        return self.svc.get_frame()

    def latest_label(self) -> str:
        """Return the latest LLM identification label."""
        with self._label_lock:
            return self._current_label or ""

    def latest_detections(self) -> list[dict]:
        """Return the latest detection boxes (normalized coords)."""
        with self._lock:
            return list(self._current_detections)

    # ------------------------------------------------------------------- stop
    def stop(self) -> None:
        """Stop the identification loop.

        The shared camera is deliberately NOT closed here — it is owned by the
        shared CameraService and released when the application shuts down, so
        stopping the vision agent cannot take the camera out from under the
        live preview window.
        """
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        try:
            self._object_detector.close()
        except Exception:
            pass
        self._started = False

    @property
    def is_available(self) -> bool:
        return self._vision.is_available()
