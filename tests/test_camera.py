"""Tests for camera frame colour handling (hardware-free)."""

from __future__ import annotations

import numpy as np
import pytest

# Importing desk_buddy.camera appends the system dist-packages so the
# picamera2/libcamera bindings resolve on Pi OS (and skips cleanly elsewhere).
camera_module = pytest.importorskip("desk_buddy.camera")
Camera = camera_module.Camera


class _FakePicam2:
    """Stand-in for Picamera2 that returns a fixed raw frame."""

    def __init__(self, frame):
        self._frame = frame

    def capture_array(self):
        return self._frame.copy()


def test_read_converts_libcamera_bgr_to_rgb():
    # libcamera's "RGB888" stream actually carries BGR bytes. A red scene
    # therefore arrives as [0, 0, 255] and must leave read() as [255, 0, 0].
    cam = Camera()
    cam._picam2 = _FakePicam2(
        np.array([[[0, 0, 255]]], dtype=np.uint8)
    )

    frame = cam.read()

    assert frame.tolist() == [[[255, 0, 0]]]


def test_read_converts_and_mirrors_horizontally():
    # Two BGR pixels become RGB, then swap left/right for the selfie preview.
    cam = Camera()
    cam._picam2 = _FakePicam2(
        np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    )

    frame = cam.read()

    assert frame.tolist() == [[[60, 50, 40], [30, 20, 10]]]
