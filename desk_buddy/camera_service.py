"""Shared camera service for Desk Buddy.

One Pi camera cannot be opened by two objects at once (``picamera2`` raises
"camera already in use"). This module provides a module-level singleton that
owns the camera for the whole app:

* Opens it as soon as it is available.
* Keeps a background supervisor thread that continuously caches the latest
  frame and, if the camera is busy/unavailable at startup, keeps retrying
  until it opens — so starting Desk Buddy before the camera is ready (or
  while another process briefly holds it) recovers automatically.
* Hands frames out via :meth:`get_frame`, which never waits on the camera, so
  the preview, the chat LLM and the vision detector never block each other.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from desk_buddy.camera import Camera
from desk_buddy.utils.logging import logger


class CameraService:
    """Singleton: one open Pi camera shared by every consumer."""

    # Seconds between open attempts while the camera is unavailable.
    RETRY_INTERVAL_SEC = 5.0
    # Minimum seconds between "still trying" warning logs.
    WARN_INTERVAL_SEC = 30.0

    _instance: Optional["CameraService"] = None
    _instance_lock = threading.Lock()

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

        # Latest frame (RGB, mirrored, ready to draw / detect).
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

        # Give the first open attempt a brief moment so callers get a useful
        # answer without blocking the UI for long.
        for _ in range(20):
            if self.camera.is_open:
                return True
            time.sleep(0.025)
        return self.camera.is_open

    def _supervisor_loop(self):
        """Open the camera when possible and cache frames continuously."""
        first_attempt = True
        last_warning = 0.0
        read_failures = 0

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
                    self._last_frame = frame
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
                time.sleep(0.05)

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


def camera_service() -> CameraService:
    """Return the shared :class:`CameraService` instance."""
    return CameraService()
