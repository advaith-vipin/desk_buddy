"""Shared camera service for Desk Buddy.

One Pi camera cannot be opened by two objects at once (``picamera2`` raises
"camera already in use"). This module provides a module-level singleton that
owns the camera for the whole app:

* Opens it as soon as it is available.
* Keeps a background supervisor thread that continuously captures frames
  and writes them to shared memory for zero-copy access by the preview process.
* Hands frames out via :meth:`get_frame`, which never waits on the camera, so
  the preview, the chat LLM and the vision detector never block each other.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from typing import Optional

import numpy as np

from desk_buddy.camera import Camera
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


class CameraService:
    """Singleton: one open Pi camera shared by every consumer."""

    # Seconds between open attempts while the camera is unavailable.
    RETRY_INTERVAL_SEC = 5.0
    # Minimum seconds between "still trying" warning logs.
    WARN_INTERVAL_SEC = 30.0

    _instance: Optional["CameraService"] = None
    _instance_lock = threading.Lock()

    # Shared memory configuration
    FRAME_WIDTH = int(config.get('vision', 'frame_width', 640))
    FRAME_HEIGHT = int(config.get('vision', 'frame_height', 480))
    FRAME_CHANNELS = 3  # RGB
    FRAME_SIZE = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS
    SHM_NAME = "desk_buddy_camera_frame"

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self.camera = Camera()
        self._desired = False
        self._thread: Optional[threading.Thread] = None

        # Shared memory for zero-copy frame access by preview process
        self._shm: Optional[SharedMemory] = None
        self._frame_buffer: Optional[np.ndarray] = None
        self._frame_ready = mp.Event()

        # Latest frame (RGB, mirrored, ready to draw / detect) - for in-process consumers.
        self._frame_lock = threading.Lock()
        self._last_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ start --
    def start(self) -> bool:
        """Start the capture supervisor and try to open the camera.

        Idempotent. Returns True if the camera is open right now; if it is
        busy/unavailable, the supervisor keeps retrying in the background and
        the service starts working as soon as the device is free.
        """
        with self._instance_lock:
            # Always mark the service as wanted: a stop() may be in progress,
            # and leaving this False would let the supervisor exit without
            # anyone reopening the camera after a fast close/reopen.
            self._desired = True
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._supervisor_loop,
                    name="camera-capture",
                    daemon=True,
                )
                self._thread.start()

        # Initialize shared memory for preview process
        self._init_shared_memory()

        # Give the first open attempt a brief moment so callers get a useful
        # answer without blocking the UI for long.
        for _ in range(20):
            if self.camera.is_open:
                return True
            time.sleep(0.025)
        return self.camera.is_open

    def _init_shared_memory(self):
        """Initialize shared memory for zero-copy frame transfer."""
        if self._shm is not None:
            return
        try:
            self._shm = SharedMemory(name=self.SHM_NAME, create=True, size=self.FRAME_SIZE)
        except FileExistsError:
            # Clean up existing shared memory
            try:
                existing = SharedMemory(name=self.SHM_NAME)
                existing.close()
                existing.unlink()
            except Exception:
                pass
            self._shm = SharedMemory(name=self.SHM_NAME, create=True, size=self.FRAME_SIZE)
        
        self._frame_buffer = np.ndarray(
            (self.FRAME_HEIGHT, self.FRAME_WIDTH, self.FRAME_CHANNELS),
            dtype=np.uint8,
            buffer=self._shm.buf,
        )
        self._frame_ready.clear()

    def _write_frame_to_shm(self, frame: np.ndarray):
        """Write frame to shared memory for preview process."""
        if self._frame_buffer is None:
            return
        try:
            # Ensure correct shape
            if frame.shape == (self.FRAME_HEIGHT, self.FRAME_WIDTH, self.FRAME_CHANNELS):
                np.copyto(self._frame_buffer, frame)
            else:
                # Resize if needed
                import cv2
                resized = cv2.resize(frame, (self.FRAME_WIDTH, self.FRAME_HEIGHT))
                np.copyto(self._frame_buffer, resized)
            self._frame_ready.set()
        except Exception as e:
            logger.debug(f"Failed to write frame to shared memory: {e}")

    def _supervisor_loop(self):
        """Open the camera when possible and cache frames continuously."""
        first_attempt = True
        last_warning = 0.0
        read_failures = 0
        last_test_pattern_time = 0.0

        while self._desired:
            try:
                if not self.camera.is_open:
                    # First attempt logs errors; later retries stay quiet.
                    opened = self.camera.open(quiet=not first_attempt)
                    first_attempt = False
                    read_failures = 0
                    if not opened:
                        now = time.monotonic()
                        if now - last_warning >= self.WARN_INTERVAL_SEC:
                            last_warning = now
                            logger.warning(
                                "Camera unavailable — retrying every %.0fs "
                                "(another app may be using it)",
                                self.RETRY_INTERVAL_SEC,
                            )
                        # Write a test pattern to shared memory so preview shows something
                        self._write_test_pattern_to_shm()
                        # Sleep in small chunks so stop() stays responsive.
                        deadline = time.monotonic() + self.RETRY_INTERVAL_SEC
                        while self._desired and time.monotonic() < deadline:
                            time.sleep(0.1)
                        continue
                    logger.info(
                        "CameraService ready (shared Pi camera, index %s)",
                        self.camera.index,
                    )

                frame = self.camera.read()
            except Exception as e:
                # Never let a hardware hiccup kill the supervisor thread.
                logger.debug("Camera supervisor error: %s", e)
                frame = None

            if frame is not None:
                read_failures = 0
                with self._frame_lock:
                    self._last_frame = frame.copy()
                # Write to shared memory for preview process (zero-copy)
                self._write_frame_to_shm(frame)
            else:
                read_failures += 1
                if read_failures >= 50:
                    # Pipeline wedged (cable bumped, camera reset, ...):
                    # release and reopen instead of spinning forever.
                    logger.warning(
                        "Camera stopped producing frames — reopening the device"
                    )
                    try:
                        self.camera.close()
                    except Exception:
                        pass
                    read_failures = 0
                    continue
                # Write test pattern occasionally so preview doesn't stay black
                now = time.monotonic()
                if now - last_test_pattern_time >= 1.0:
                    self._write_test_pattern_to_shm()
                    last_test_pattern_time = now
                time.sleep(0.05)

    def _write_test_pattern_to_shm(self):
        """Write a test pattern to shared memory when camera is unavailable."""
        if self._frame_buffer is None:
            return
        try:
            import cv2
            import numpy as np
            # Create a simple test pattern
            h, w, c = self.FRAME_HEIGHT, self.FRAME_WIDTH, self.FRAME_CHANNELS
            pattern = np.zeros((h, w, c), dtype=np.uint8)
            # Gradient
            for i in range(h):
                pattern[i, :, 0] = int(255 * i / h)  # Red gradient
                pattern[i, :, 1] = 128  # Green constant
                pattern[i, :, 2] = int(255 * (1 - i / h))  # Blue gradient
            # Add text area
            cv2.putText(pattern, "Camera Unavailable", (w//4, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(pattern, "Retrying...", (w//4, h//2 + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            np.copyto(self._frame_buffer, pattern)
            self._frame_ready.set()
        except Exception as e:
            logger.debug(f"Failed to write test pattern to shared memory: {e}")

# ------------------------------------------------------------------ frames --
    def get_frame(self) -> Optional[np.ndarray]:
        """Return the most recent frame, or ``None`` if none captured yet.

        Never blocks on the camera hardware — safe to call from any thread.
        """
        with self._frame_lock:
            if self._last_frame is None:
                return None
            return self._last_frame.copy()

    @property
    def last_frame(self) -> Optional[np.ndarray]:
        return self.get_frame()

    @property
    def is_open(self) -> bool:
        return self.camera.is_open

    @property
    def last_error(self) -> str:
        """Human-readable reason the camera could not be opened (or "")."""
        return getattr(self.camera, "last_error", "") or ""

    @property
    def is_active(self) -> bool:
        """True while the supervisor is running (even before the cam opens)."""
        return (self._desired and self._thread is not None
                and self._thread.is_alive())

    @property
    def frame_ready(self) -> mp.Event:
        """Event signaled when a new frame is available in shared memory."""
        return self._frame_ready

    @property
    def shm_name(self) -> str:
        """Name of the shared memory segment for frame data."""
        return self.SHM_NAME

    @property
    def frame_shape(self) -> tuple:
        """Shape of the frame buffer (height, width, channels)."""
        return (self.FRAME_HEIGHT, self.FRAME_WIDTH, self.FRAME_CHANNELS)

    # ------------------------------------------------------------------- stop --
    def stop(self):
        """Stop the supervisor and release the camera."""
        self._desired = False
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=3.0)
        try:
            self.camera.close()
        except Exception:
            pass
        with self._frame_lock:
            self._last_frame = None
        # Clean up shared memory
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None
            self._frame_buffer = None


def camera_service() -> CameraService:
    """Return the shared :class:`CameraService` instance."""
    return CameraService()
