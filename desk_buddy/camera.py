"""Camera hardware management for Desk Buddy.

Handles opening the Pi CSI camera (via picamera2) and reading frames.
Kept separate from the Tkinter UI (camera_window.py) so the camera logic can
be tested and reused without a display.

Frames are returned as true RGB, matching what Pillow/Tkinter and the DEIMv2
detector expect. Note that libcamera's format names are inverted: asking for
``"RGB888"`` actually delivers BGR-ordered bytes (Picamera2's own encoder
tables map RGB888 -> "BGR"), so the conversion happens once here instead of
being repeated by every consumer.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Optional

# picamera2's `libcamera` binding lives in the system dist-packages on Pi OS,
# which a venv does not include by default. Append it (so venv packages still
# take precedence) so picamera2 imports cleanly.
if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")

import cv2
from picamera2 import Picamera2

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


class Camera:
    """Wrapper around Picamera2 that captures frames from the Pi CSI camera.

    Frames are returned as true RGB (channel order fixed after capture) and
    mirrored horizontally for a natural selfie-like preview.
    """

    def __init__(self):
        self._picam2: Optional[Picamera2] = None
        self.index: int = int(config.get('vision', 'camera_index', 0))
        self.frame_width = int(config.get('vision', 'frame_width', 640))
        self.frame_height = int(config.get('vision', 'frame_height', 480))
        self.target_fps = int(config.get('vision', 'camera_fps', 15))
        self._frame_interval = 1.0 / self.target_fps
        self._last_capture_time = 0.0
        self._lock = threading.Lock()
        self._last_frame = None
        self.last_error: str = ""

    # ------------------------------------------------------------------ open ---
    def open(self, quiet: bool = False) -> bool:
        """Open the Pi camera. Returns True on success.

        ``quiet=True`` logs failures at debug level instead of error, so the
        background retry loop doesn't spam the console every few seconds.
        """
        self.close()
        try:
            self._picam2 = Picamera2(camera_num=self.index)
            config_obj = self._picam2.create_preview_configuration(
                main={
                    "size": (self.frame_width, self.frame_height),
                    "format": "RGB888",
                }
            )
            self._picam2.configure(config_obj)
            self._picam2.start()
            # Disable auto-exposure FIRST, then set manual values
            self._picam2.set_controls({
                "AeEnable": False,
                "AwbEnable": True,
            })
            time.sleep(0.1)
            # Set manual exposure and gain for dark environments
            # Using max values that actually take effect on OV5647
            self._picam2.set_controls({
                "ExposureTime": 83181,  # ~83ms (max that takes effect)
                "AnalogueGain": 32.0,   # 32x gain (max that takes effect)
            })
            # Wait for settings to take effect
            time.sleep(0.3)
            self.last_error = ""
            logger.info(f"Camera opened on index {self.index} (Picamera2 RGB888 -> RGB)")
            return True
        except Exception as e:
            log = logger.debug if quiet else logger.error
            log(f"Failed to open camera index {self.index}: {e}")
            self.last_error = str(e) or "camera unavailable"
            self._picam2 = None
            return False

    # ---------------------------------------------------------------- frames ---
    def read(self):
        """Read the latest frame (mirrored, RGB). Returns None on failure.

        Rate-limited to target_fps. Always returns the newest frame
        (1-frame queue, old frames discarded).
        """
        if self._picam2 is None:
            return None
        
        # Rate limiting: ensure we don't capture faster than target_fps
        now = time.monotonic()
        elapsed = now - self._last_capture_time
        if elapsed < self._frame_interval:
            # Return the last captured frame instead of capturing a new one
            # This implements the "1 frame maximum queue, always newest" policy
            with self._lock:
                return self._last_frame.copy() if self._last_frame is not None else None
        
        with self._lock:
            try:
                frame = self._picam2.capture_array()
            except Exception as e:
                logger.debug(f"capture_array failed: {e}")
                return None
        if frame is None:
            return None
        # libcamera's "RGB888" stream is actually BGR in memory. Convert once
        # here so the preview (PIL), detector (DEIMv2) and save paths all get
        # true RGB instead of red/blue-swapped frames.
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        elif frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.flip(frame, 1)  # mirror horizontally for selfie-like preview
        self._last_frame = frame
        self._last_capture_time = now
        return frame

    @property
    def last_frame(self):
        return self._last_frame

    # ------------------------------------------------------------------ close --
    def close(self):
        """Release the camera device."""
        with self._lock:
            if self._picam2 is not None:
                try:
                    self._picam2.stop()
                except Exception:
                    pass
                try:
                    self._picam2.close()
                except Exception:
                    pass
            self._picam2 = None

    @property
    def is_open(self) -> bool:
        return self._picam2 is not None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


def list_available_cameras() -> list[int]:
    """Return indices of cameras that actually produce a frame."""
    working = []
    for idx in range(0, 2):
        cam = None
        try:
            cam = Picamera2(camera_num=idx)
            # Briefly start and capture to verify it's functional, then close
            # immediately so this probe never leaves the device busy.
            cam.start()
            time.sleep(0.3)  # let the pipeline stabilize
            frame = cam.capture_array()
            if frame is not None:
                working.append(idx)
        except Exception:
            continue
        finally:
            if cam is not None:
                try:
                    cam.stop()
                except Exception:
                    pass
                try:
                    cam.close()
                except Exception:
                    pass
    return working
