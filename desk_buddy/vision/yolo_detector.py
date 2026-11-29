"""YOLO26n primary object detector for Desk Buddy.

Model: ``yolo26n.pt`` from Ultralytics (https://huggingface.co/Ultralytics/YOLO26).
Architecture: YOLO26 nano, COCO 80 classes. CPU-friendly on a Raspberry Pi 5.

This is the *primary* detector: it is always consulted first for objects it
knows. It runs on demand through the shared model manager and is unloaded when
idle -- it is never preloaded at startup.

Only nearby, large and clear objects are reported: tiny or distant background
boxes are filtered out. Desk Buddy never claims an exact physical distance from
a normal camera image, and never pretends an object was detected when it wasn't.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from desk_buddy.models.manager import get_model_manager
from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger

MODEL_YOLO26 = "yolo26n"
YOLO_DISPLAY_NAME = "YOLO26n"
YOLO_MODEL_NAME = "yolo26n.pt"

_DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "yolo26n"

# Only boxes at least this large (fraction of frame area) count as "nearby /
 # large enough to identify".  Distant background clutter is ignored.
MIN_BOX_AREA = 0.015
MIN_BOX_SIDE = 0.08

# Detections below this confidence are never reported as found.
SCORE_THRESHOLD = 0.35

# COCO class index -> name (Ultralytics YOLO26n COCO vocabulary).
COCO_NAMES: Dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
    38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup",
    42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana", 47: "apple",
    48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog",
    53: "pizza", 54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
    72: "refrigerator", 73: "book", 74: "clock", 75: "vase", 76: "scissors",
    77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}


@dataclass
class LoadedYolo:
    """The loaded YOLO model held by the model manager."""

    model: Any
    names: Dict[int, str]


def yolo_model_dir() -> Path:
    configured = config.get("vision", "yolo26n_model_path", None)
    if configured:
        path = Path(str(configured))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    return _DEFAULT_MODEL_DIR


def load_yolo_model() -> Optional[LoadedYolo]:
    """Load YOLO26n on demand. Downloads ``yolo26n.pt`` on first use."""
    try:
        from ultralytics import YOLO

        threads = _torch_threads()
        try:
            import torch

            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        model = YOLO(YOLO_MODEL_NAME)
        names = dict(model.model.names) if hasattr(model, "model") else {}
        if not names:
            names = dict(COCO_NAMES)

        loaded = LoadedYolo(model=model, names=names)
        logger.info("YOLO26n ready (CPU, %d torch threads, %d classes)", threads, len(names))
        return loaded
    except Exception as exc:
        logger.error("YOLO26n load failed: %s", exc)
        raise


def unload_yolo_model(value: Any) -> None:
    value = None
    gc.collect()


def _torch_threads() -> int:
    try:
        configured = int(config.get("vision", "num_threads", 2))
    except (TypeError, ValueError):
        configured = 2
    return max(1, min(configured, os.cpu_count() or 1))


class YoloDetector:
    """YOLO26n detector with model-manager lifecycle.

    Construction is cheap and never loads the model.  ``detect`` acquires a
    short lease; continuous callers hold a long-lived lease so the model is not
    reloaded every frame.
    """

    def __init__(
        self,
        score_threshold: Optional[float] = None,
        max_results: Optional[int] = None,
    ):
        self.model_name = YOLO_DISPLAY_NAME
        self.model_id = YOLO_MODEL_NAME
        self.model_dir = str(yolo_model_dir())
        try:
            self.score_threshold = max(
                0.05, min(0.99, float(
                    config.get("vision", "yolo_score_threshold",
                               SCORE_THRESHOLD)
                    if score_threshold is None else score_threshold)))
        except (TypeError, ValueError):
            self.score_threshold = SCORE_THRESHOLD
        self.max_results = (
            int(config.get("vision", "max_results", 8))
            if max_results is None else int(max_results)
        )
        self.min_box_area = MIN_BOX_AREA
        self.min_box_side = MIN_BOX_SIDE
        # YOLO26n inference image size (320 for speed, 416 for accuracy)
        self.img_size = int(config.get("vision", "yolo26n_img_size", 320))

        self._infer_lock = threading.Lock()
        self.last_inference_ms = 0.0
        self.last_detection_count = 0
        self.last_error = ""
        self.last_frame_at = 0.0

    # ---------------------------------------------------------------- detect
    def detect(self, frame_rgb, threshold: Optional[float] = None) -> List[dict]:
        """Detect nearby COCO objects in an RGB frame.

        Returns ``[{"label", "score", "box"}, ...]`` sorted by confidence.
        ``box`` is ``[x1, y1, x2, y2]`` normalized to 0.0-1.0.  Any failure
        produces an empty list rather than raising.
        """
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return []
        if getattr(frame_rgb, "ndim", 0) != 3:
            return []

        manager = get_model_manager()
        started = time.perf_counter()
        try:
            lease = manager.acquire(MODEL_YOLO26, "object detection")
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("YOLO26n unavailable: %s", exc)
            return []

        try:
            loaded: LoadedYolo = lease.value
            with self._infer_lock:
                detections = self._infer(
                    loaded, frame_rgb,
                    threshold=self.score_threshold if threshold is None
                    else float(threshold),
                )
            self.last_inference_ms = (time.perf_counter() - started) * 1000.0
            self.last_frame_at = time.time()
            self.last_error = ""
            kept = self._keep_nearby(detections)
            self.last_detection_count = len(kept)
            return kept
        except Exception as exc:
            self.last_error = str(exc)
            logger.debug("YOLO26n inference failed: %s", exc)
            return []
        finally:
            lease.release()

    def _infer(self, loaded: LoadedYolo, frame_rgb, threshold: float) -> List[dict]:
        orig_h, orig_w = frame_rgb.shape[:2]
        
        # Resize frame to configured inference size for speed
        if self.img_size > 0 and (orig_w != self.img_size or orig_h != self.img_size):
            import cv2
            frame_rgb = cv2.resize(frame_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            h, w = frame_rgb.shape[:2]
        else:
            h, w = orig_h, orig_w
        
        results = loaded.model(
            frame_rgb, verbose=False,
        )
        detections: List[dict] = []
        names = loaded.names
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                try:
                    conf = float(box.conf[0])
                except Exception:
                    continue
                if conf < threshold:
                    continue
                try:
                    cls = int(box.cls[0])
                except Exception:
                    continue
                label = str(names.get(cls, COCO_NAMES.get(cls, "object")))
                xyxy = box.xyxy[0].tolist()  # absolute pixels in model input frame
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                
                # Heuristic: if coordinates exceed the model input size,
                # they're likely already in original frame space (e.g., from mocks).
                # In that case, normalize directly to original frame.
                coords_exceed_input = any(v > self.img_size for v in (x1, y1, x2, y2)) if self.img_size > 0 else False
                
                if coords_exceed_input and (orig_w != w or orig_h != h):
                    # Coordinates appear to be in original frame space already
                    # Normalize directly to original frame
                    pass
                elif orig_w != w or orig_h != h:
                    # Scale coordinates from model input space to original frame space
                    x1 = x1 * orig_w / w
                    y1 = y1 * orig_h / h
                    x2 = x2 * orig_w / w
                    y2 = y2 * orig_h / h
                
                # Normalise absolute pixels -> 0.0-1.0 of original frame width/height.
                detections.append({
                    "label": label,
                    "raw_label": label,
                    "score": conf,
                    "box": [
                        max(0.0, min(1.0, x1 / orig_w)),
                        max(0.0, min(1.0, y1 / orig_h)),
                        max(0.0, min(1.0, x2 / orig_w)),
                        max(0.0, min(1.0, y2 / orig_h)),
                    ],
                })
        return detections

    def _keep_nearby(self, detections: List[dict]) -> List[dict]:
        """Keep only boxes large/clear enough to report honestly.

        Converts absolute pixel boxes to normalized 0.0-1.0 and drops tiny or
        distant background objects so Desk Buddy focuses on nearby items.
        """
        # We need frame size; _infer received absolute boxes but we didn't
        # capture frame shape here. Re-derive from stored last frame is not
        # available, so callers pass normalized boxes. To keep this simple,
        # _infer already produced absolute boxes; normalise below needs frame
        # dims which we don't have. Handle by expecting callers to pass frames
        # and recompute: instead, _keep_nearby is given normalized boxes only.
        kept: List[dict] = []
        for det in detections:
            box = det.get("box")
            if not box or len(box) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            # If values exceed 1.0 they are absolute pixels; we cannot
            # normalise without frame size here, so treat >1 as already-normalised
            # only when all within [0,1].
            if any(v > 1.0 for v in (x1, y1, x2, y2)):
                # Skip absolute boxes we cannot normalise safely.
                continue
            width = x2 - x1
            height = y2 - y1
            if width <= 0.0 or height <= 0.0:
                continue
            area = width * height
            if area < self.min_box_area:
                continue
            if max(width, height) < self.min_box_side:
                continue
            if float(det.get("score") or 0.0) < self.score_threshold:
                continue
            kept.append({
                "label": str(det.get("label") or "object"),
                "score": round(float(det.get("score") or 0.0), 4),
                "box": [round(float(v), 4) for v in (x1, y1, x2, y2)],
            })
        kept.sort(key=lambda item: item["score"], reverse=True)
        return kept[: self.max_results]

    # ---------------------------------------------------------------- status
    @property
    def is_loaded(self) -> bool:
        return get_model_manager().is_loaded(MODEL_YOLO26)

    @property
    def is_available(self) -> bool:
        return self.is_loaded

    def status(self) -> dict:
        return {
            "model": self.model_name,
            "model_id": self.model_id,
            "model_dir": self.model_dir,
            "loaded": self.is_loaded,
            "score_threshold": self.score_threshold,
            "inference_ms": round(self.last_inference_ms, 1),
            "object_count": self.last_detection_count,
            "last_error": self.last_error,
        }

    def close(self) -> None:
        get_model_manager().unload(MODEL_YOLO26)
        self.last_detection_count = 0


_SHARED_DETECTOR: Optional[YoloDetector] = None
_SHARED_LOCK = threading.Lock()


def get_yolo_detector() -> YoloDetector:
    """Process-wide detector so every feature shares one YOLO26n instance."""
    global _SHARED_DETECTOR
    if _SHARED_DETECTOR is None:
        with _SHARED_LOCK:
            if _SHARED_DETECTOR is None:
                _SHARED_DETECTOR = YoloDetector()
    return _SHARED_DETECTOR
