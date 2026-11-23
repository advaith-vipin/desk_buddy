"""Tests for the YOLO26n detector using a mocked Ultralytics model."""

from __future__ import annotations

import numpy as np
import pytest

from desk_buddy.vision.yolo_detector import (
    MODEL_YOLO26,
    YoloDetector,
)


class FakeBox:
    def __init__(self, conf, cls, xyxy):
        self.conf = [np.float32(conf)]
        self.cls = [np.int64(cls)]
        self.xyxy = [np.array(xyxy, dtype=np.float32)]


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYoloModel:
    def __init__(self, results):
        self.results = results
        self.names = {0: "person", 67: "cell phone"}

    def __call__(self, frame, verbose=False):
        return self.results


class FakeLoaded:
    def __init__(self, results):
        self.model = FakeYoloModel(results)
        self.names = self.model.names


class FakeLease:
    def __init__(self, value):
        self.value = value
        self.released = False

    def release(self):
        self.released = True


class FakeManager:
    def __init__(self, loaded):
        self.loaded = loaded
        self.acquired = []

    def acquire(self, name, reason="task"):
        self.acquired.append((name, reason))
        return FakeLease(self.loaded)

    def is_loaded(self, name):
        return True


def _detector_with(loaded):
    det = YoloDetector()
    manager = FakeManager(loaded)
    import desk_buddy.vision.yolo_detector as yd

    yd.get_model_manager = lambda: manager
    return det, manager


def test_detect_returns_normalized_boxes():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    loaded = FakeLoaded([FakeResult([FakeBox(0.9, 0, [200, 100, 400, 300])])])
    det, _ = _detector_with(loaded)
    dets = det.detect(frame)
    assert len(dets) == 1
    assert dets[0]["label"] == "person"
    assert abs(dets[0]["score"] - 0.9) < 1e-5
    box = dets[0]["box"]
    assert box == pytest.approx([200 / 640, 100 / 480, 400 / 640, 300 / 480], abs=1e-4)
    assert det.last_detection_count == 1


def test_detect_filters_tiny_and_low_confidence():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    loaded = FakeLoaded([
        FakeResult([
            FakeBox(0.9, 0, [10, 10, 20, 20]),        # tiny -> dropped
            FakeBox(0.2, 0, [100, 100, 300, 300]),     # low conf -> dropped
            FakeBox(0.8, 67, [200, 100, 400, 300]),    # kept
        ])
    ])
    det, _ = _detector_with(loaded)
    dets = det.detect(frame)
    assert len(dets) == 1
    assert dets[0]["label"] == "cell phone"


def test_acquire_uses_yolo26_model_name():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    loaded = FakeLoaded([FakeResult([])])
    det, manager = _detector_with(loaded)
    det.detect(frame)
    assert manager.acquired[0][0] == MODEL_YOLO26
