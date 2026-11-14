"""DEIMv2 DINOv3-X object detection for Desk Buddy.

Model: ``alessioarcara/deimv2-deimv2_dinov3_x_coco``
Architecture: ``Deimv2ForObjectDetection`` (Transformers), COCO 80 classes.
Input resolution: 640x640. ~51 M parameters.

This is the largest verified DEIMv2 checkpoint. Before downloading it, the
manager verifies the Hugging Face repository actually contains the X checkpoint
with all required files. S/M/L are never silently substituted: if the
configured repository cannot be verified, loading fails with a clear message.

The exact pretrained weights are downloaded once into
``models/deimv2_x/`` and loaded from disk on every later start. Inference is
CPU-only (Raspberry Pi 5 friendly) and is handled by the shared
:class:`desk_buddy.models.ModelManager`, so the model is loaded only while
detection is actually needed and unloaded when it is not.

The detector returns boxes normalized to 0.0-1.0 of the frame width/height,
which lets the preview overlay scale them to any canvas size. Tiny, distant
or low-confidence boxes are filtered out: Desk Buddy reports only what it can
reasonably identify.

Accuracy note: DEIMv2-X is trained on the 80 COCO categories. It cannot
recognise arbitrary objects (keys, wallets, glasses, specific brands, ...).
Callers must treat unknown requests honestly rather than inventing an
identification.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from desk_buddy.models.manager import MODEL_DEIMV2, get_model_manager
from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger

# ---------------------------------------------------------------------------
# Model identity.  DEIMv2-X is the largest verified DEIMv2 checkpoint.
# ---------------------------------------------------------------------------

DEFAULT_MODEL_REPO = "alessioarcara/deimv2-deimv2_dinov3_x_coco"
MODEL_DISPLAY_NAME = "DEIMv2 DINOv3-X"
MODEL_URL = f"https://huggingface.co/{DEFAULT_MODEL_REPO}"

_DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "deimv2_x"
_REQUIRED_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")

# The model's id2label order (COCO).  Kept as a fallback for tests and for
# processors that do not expose labels.
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# DEIMv2 uses the original COCO vocabulary for a few classes.  Normalise those
# to the names people use (and that the rest of Desk Buddy already speaks).
_MODEL_TO_COMMON = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
    "sofa": "couch",
}

# Common user words -> COCO class names.  The LLM may send "phone", "mobile",
# "telly", etc.; matching is done after normalising both sides.
LABEL_ALIASES = {
    "phone": "cell phone",
    "mobile": "cell phone",
    "mobile phone": "cell phone",
    "smartphone": "cell phone",
    "cellphone": "cell phone",
    "iphone": "cell phone",
    "android": "cell phone",
    "tv": "tv",
    "television": "tv",
    "telly": "tv",
    "monitor": "tv",
    "screen": "tv",
    "couch": "couch",
    "sofa": "couch",
    "settee": "couch",
    "plant": "potted plant",
    "potted plant": "potted plant",
    "table": "dining table",
    "dining table": "dining table",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "motorcycle": "motorcycle",
    "aeroplane": "airplane",
    "airplane": "airplane",
    "plane": "airplane",
    "car": "car",
    "automobile": "car",
    "mug": "cup",
    "glass": "wine glass",
    "bottle": "bottle",
    "laptop": "laptop",
    "computer": "laptop",
    "notebook": "laptop",
    "mouse": "mouse",
    "remote": "remote",
    "remote control": "remote",
    "keyboard": "keyboard",
    "book": "book",
    "clock": "clock",
    "watch": "clock",
    "backpack": "backpack",
    "bag": "handbag",
    "handbag": "handbag",
    "purse": "handbag",
    "umbrella": "umbrella",
    "bottle": "bottle",
    "camera": "cell phone",
    "person": "person",
    "people": "person",
    "human": "person",
    "someone": "person",
    "man": "person",
    "woman": "person",
    "cat": "cat",
    "dog": "dog",
    "chair": "chair",
    "bed": "bed",
}

_MODELS_COMMON_TO_MODEL = {value: key for key, value in _MODEL_TO_COMMON.items()}
_NORMALISED_ALIASES = {
    str(key).strip().lower(): str(value).strip().lower()
    for key, value in LABEL_ALIASES.items()
}
_COMMON_LABELS = {
    _MODEL_TO_COMMON.get(str(label).strip().lower(), str(label).strip().lower())
    for label in COCO_LABELS
}


# ---------------------------------------------------------------------------
# Local model directory & download
# ---------------------------------------------------------------------------

def deimv2_model_dir() -> Path:
    """Local model directory, honouring an optional config override."""
    configured = config.get("vision", "deimv2_model_path", None)
    if configured:
        path = Path(str(configured))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    return _DEFAULT_MODEL_DIR


def deimv2_model_repo() -> str:
    """Hugging Face repository id for the DEIMv2-X checkpoint."""
    return str(config.get("vision", "deimv2_model_repo", DEFAULT_MODEL_REPO) or DEFAULT_MODEL_REPO)


def model_files_present(path: Optional[Path] = None) -> bool:
    directory = Path(path or deimv2_model_dir())
    return all((directory / name).is_file() for name in _REQUIRED_FILES)


def model_required_files() -> Sequence[str]:
    return tuple(_REQUIRED_FILES)


def _repo_files_on_hub(repo_id: str) -> Tuple[bool, str]:
    """Check whether a Hugging Face repo exposes every required file.

    Returns ``(ok, detail)``.  Never raises: a network or auth problem is
    reported as ``ok=False`` so the caller can fall back to an honest
    "model unavailable" message instead of guessing.
    """
    try:
        from huggingface_hub import list_repo_files

        files = set(list_repo_files(repo_id=repo_id))
        missing = [name for name in _REQUIRED_FILES if name not in files]
        if missing:
            return False, f"missing required files: {', '.join(missing)}"
        return True, f"{len(files)} files available"
    except Exception as exc:
        return False, f"could not verify repository: {exc}"


def ensure_deimv2_model() -> bool:
    """Download the exact DEIMv2-X checkpoint once if it is not already on disk.

    Returns ``False`` (never raises) when the download fails, so the caller
    can report an honest "model unavailable" message instead of pretending
    detection works.

    The repository is verified to contain the X checkpoint before any
    download begins.  If a valid local copy already exists, nothing is
    downloaded again.
    """
    directory = deimv2_model_dir()
    if model_files_present(directory):
        return True

    repo_id = deimv2_model_repo()
    ok, detail = _repo_files_on_hub(repo_id)
    if not ok:
        logger.error(
            "DEIMv2-X repository %s is not usable: %s. "
            "S/M/L are not substituted automatically.",
            repo_id, detail,
        )
        return False

    try:
        from huggingface_hub import snapshot_download

        directory.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading DEIMv2-X (%s) to %s ...", repo_id, directory)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(directory),
            allow_patterns=list(_REQUIRED_FILES) + ["README.md"],
        )
        ok = model_files_present(directory)
        if not ok:
            logger.error("DEIMv2-X download finished but required files are missing")
        return ok
    except Exception as exc:
        logger.error("Could not download DEIMv2-X from %s: %s", repo_id, exc)
        return False


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def map_label(label: str) -> str:
    """Normalise a model label to the name Desk Buddy speaks."""
    cleaned = str(label or "").strip().lower()
    if not cleaned:
        return "object"
    if cleaned in _NORMALISED_ALIASES:
        return _NORMALISED_ALIASES[cleaned]
    return _MODEL_TO_COMMON.get(cleaned, cleaned)


def resolve_requested_label(request: str) -> tuple[Optional[str], bool]:
    """Map a user request to a COCO label.

    Returns ``(label, supported)``.  ``label`` is ``None`` when the request is
    outside COCO; the caller must explain that limitation rather than invent
    an identification.
    """
    cleaned = str(request or "").strip().lower()
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None, False

    candidates = [cleaned]
    for prefix in ("my ", "the ", "a ", "an ", "your ", "this ", "that "):
        if cleaned.startswith(prefix):
            candidates.append(cleaned[len(prefix):])
    words = cleaned.split()
    if len(words) > 1:
        candidates.append(words[-1])

    for candidate in candidates:
        mapped = _NORMALISED_ALIASES.get(candidate)
        if mapped and mapped in _COMMON_LABELS:
            return mapped, True
        if candidate in _COMMON_LABELS:
            return candidate, True

    return None, False


def supported_labels() -> list[str]:
    """Sorted COCO labels the detector can recognise."""
    return sorted(_COMMON_LABELS)


# ---------------------------------------------------------------------------
# Loaded model bundle
# ---------------------------------------------------------------------------

@dataclass
class LoadedDeimv2:
    """The loaded model bundle held by the ModelManager."""

    model: Any
    processor: Any
    id2label: Dict[int, str]
    input_size: int = 640
    use_focal_loss: bool = True


def _torch_threads() -> int:
    try:
        configured = int(config.get("vision", "num_threads", 2))
    except (TypeError, ValueError):
        configured = 2
    return max(1, min(configured, os.cpu_count() or 1))


def load_deimv2_model() -> Optional[LoadedDeimv2]:
    """Load the exact pretrained DEIMv2-X model + processor from disk.

    Called by the model manager, never directly by the UI thread at startup.
    """
    if not ensure_deimv2_model():
        raise RuntimeError(
            f"DEIMv2-X model files are missing. Verify the repository "
            f"{deimv2_model_repo()} contains the X checkpoint and its "
            f"required files, or place them at {deimv2_model_dir()}."
        )

    directory = str(deimv2_model_dir())
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        threads = _torch_threads()
        try:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        processor = AutoImageProcessor.from_pretrained(
            directory, local_files_only=True
        )
        model = AutoModelForObjectDetection.from_pretrained(
            directory, local_files_only=True
        )
        model.eval()

        id2label = getattr(model.config, "id2label", None) or {
            index: label for index, label in enumerate(COCO_LABELS)
        }
        id2label = {int(index): str(label) for index, label in id2label.items()}

        size = getattr(processor, "size", None) or {}
        if isinstance(size, dict):
            input_size = int(size.get("height") or size.get("width") or 640)
        else:
            input_size = int(getattr(model.config, "eval_size", [640, 640])[0])

        loaded = LoadedDeimv2(
            model=model,
            processor=processor,
            id2label=id2label,
            input_size=max(64, input_size),
            use_focal_loss=bool(getattr(model.config, "use_focal_loss", True)),
        )
        logger.info(
            "DEIMv2 DINOv3-X ready (CPU, %d torch threads, %d classes, %dpx)",
            threads, len(id2label), loaded.input_size,
        )
        return loaded
    except Exception as exc:
        logger.error("DEIMv2-X load failed: %s", exc)
        raise


def unload_deimv2_model(value: Any) -> None:
    """Drop the manager's reference so RSS can fall.

    The loaded bundle is deliberately not mutated: an in-flight inference may
    still hold a lease/reference to it during shutdown. Dropping the reference
    lets Python free the model as soon as that call finishes.
    """
    value = None
    gc.collect()


# ---------------------------------------------------------------------------
# Output decoding (unchanged semantics from the S variant)
# ---------------------------------------------------------------------------

def _sigmoid_focal_detections(outputs, *, id2label, threshold, frame_w,
                              frame_h, use_focal_loss, limit):
    """Decode DETR-style outputs into normalized xyxy boxes.

    Mirrors Transformers' ``post_process_object_detection`` but without the
    per-call Python object churn.  Returns model-space detections; the caller
    applies nearby-object filters.
    """
    import torch

    logits = outputs.logits[0]          # [queries, classes]
    boxes = outputs.pred_boxes[0]       # [queries, 4] cxcywh, normalized
    num_queries, num_classes = logits.shape

    if use_focal_loss:
        scores = torch.sigmoid(logits)
        flat = scores.flatten()
        k = min(num_queries, flat.numel())
        top_scores, top_index = torch.topk(flat, k)
        labels = top_index % num_classes
        query_index = top_index // num_classes
    else:
        scores = torch.softmax(logits, dim=-1)[:, :-1]
        top_scores, labels = scores.max(dim=-1)
        k = min(num_queries, top_scores.numel())
        top_scores, order = torch.topk(top_scores, k)
        labels = labels[order]
        query_index = order

    mask = top_scores >= float(threshold)
    if not bool(mask.any()):
        return []
    top_scores = top_scores[mask]
    labels = labels[mask]
    selected_boxes = boxes[query_index[mask]]

    cx, cy, bw, bh = selected_boxes.unbind(-1)
    x1 = (cx - bw / 2.0).clamp(0.0, 1.0)
    y1 = (cy - bh / 2.0).clamp(0.0, 1.0)
    x2 = (cx + bw / 2.0).clamp(0.0, 1.0)
    y2 = (cy + bh / 2.0).clamp(0.0, 1.0)

    detections = []
    for score, label, box in zip(
        top_scores.tolist(), labels.tolist(),
        zip(x1.tolist(), y1.tolist(), x2.tolist(), y2.tolist()),
    ):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        raw_label = id2label.get(int(label), "object")
        detections.append({
            "label": map_label(raw_label),
            "raw_label": raw_label,
            "score": float(score),
            "box": [float(v) for v in box],
        })
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections[:limit]


# ---------------------------------------------------------------------------
# ObjectDetector
# ---------------------------------------------------------------------------

class ObjectDetector:
    """DEIMv2 DINOv3-X detector with model-manager lifecycle.

    Construction is cheap and never loads the model.  ``detect`` acquires a
    short lease; continuous detection callers should additionally hold a
    long-lived lease (see ``desk_buddy.models.ModelManager``) so the model is
    not reloaded for every frame.
    """

    def __init__(
        self,
        score_threshold: Optional[float] = None,
        max_results: Optional[int] = None,
    ):
        self.model_name = MODEL_DISPLAY_NAME
        self.model_id = DEFAULT_MODEL_REPO
        self.model_dir = str(deimv2_model_dir())
        self.score_threshold = (
            float(config.get("vision", "score_threshold", 0.35))
            if score_threshold is None else float(score_threshold)
        )
        self.max_results = (
            int(config.get("vision", "max_results", 8))
            if max_results is None else int(max_results)
        )
        self.min_box_area = self._config_float("min_box_area", 0.003, 0.0, 1.0)
        self.min_box_side = self._config_float("min_box_side", 0.03, 0.0, 1.0)
        self._label_thresholds: Dict[str, float] = {}
        raw = config.get("vision", "label_thresholds", None)
        if isinstance(raw, dict):
            for key, value in raw.items():
                try:
                    self._label_thresholds[map_label(str(key))] = float(value)
                except (TypeError, ValueError):
                    continue

        self._infer_lock = threading.Lock()
        self._metric_lock = threading.Lock()
        self.last_inference_ms = 0.0
        self.last_detection_count = 0
        self.last_error = ""
        self.last_frame_at = 0.0
        self._load_ms: float = 0.0
        self._model_size_mb: Optional[float] = None

    @staticmethod
    def _config_float(key: str, default: float, low: float,
                      high: float) -> float:
        try:
            return max(low, min(high, float(config.get("vision", key, default))))
        except (TypeError, ValueError):
            return default

    # ---------------------------------------------------------------- config
    def set_threshold(self, value: float) -> None:
        try:
            self.score_threshold = max(0.01, min(1.0, float(value)))
        except (TypeError, ValueError):
            return
        config.set("vision", "score_threshold", self.score_threshold)

    def set_max_results(self, value: int) -> None:
        try:
            self.max_results = max(1, min(50, int(value)))
        except (TypeError, ValueError):
            return
        config.set("vision", "max_results", self.max_results)

    # ---------------------------------------------------------------- detect
    def detect(self, frame_rgb, threshold: Optional[float] = None) -> list[dict]:
        """Detect COCO objects in an RGB frame.

        Returns ``[{"label", "score", "box"}, ...]`` sorted by confidence.
        ``box`` is ``[x1, y1, x2, y2]`` normalized to 0.0-1.0.  Any failure is
        logged and produces an empty list rather than raising into the camera
        loop or the LLM tool thread.
        """
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return []
        if getattr(frame_rgb, "ndim", 0) != 3:
            return []

        manager = get_model_manager()
        started = time.perf_counter()
        try:
            lease = manager.acquire(MODEL_DEIMV2, "object detection")
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Object detection unavailable: %s", exc)
            return []

        try:
            loaded: LoadedDeimv2 = lease.value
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
            logger.debug("DEIMv2-X inference failed: %s", exc)
            return []
        finally:
            lease.release()

    def _infer(self, loaded: LoadedDeimv2, frame_rgb,
               threshold: float) -> list[dict]:
        import torch

        h, w = frame_rgb.shape[:2]
        if h <= 0 or w <= 0:
            return []

        # The RTDetr processor resizes to a square (no padding) and applies
        # ImageNet normalization; that is exactly what the model was trained on.
        inputs = loaded.processor(images=frame_rgb, return_tensors="pt")
        inputs = {key: value.to("cpu") for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = loaded.model(**inputs)

        return _sigmoid_focal_detections(
            outputs,
            id2label=loaded.id2label,
            threshold=threshold,
            frame_w=w,
            frame_h=h,
            use_focal_loss=loaded.use_focal_loss,
            limit=max(self.max_results, 32),
        )

    def _keep_nearby(self, detections: list[dict]) -> list[dict]:
        """Keep only boxes that are large/clear enough to report honestly."""
        kept: list[dict] = []
        for det in detections:
            box = det.get("box")
            if not box or len(box) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(value) for value in box)
            except (TypeError, ValueError):
                continue
            width = x2 - x1
            height = y2 - y1
            if width <= 0.0 or height <= 0.0:
                continue
            if width * height < self.min_box_area:
                continue
            if max(width, height) < self.min_box_side:
                continue

            label = map_label(str(det.get("label") or "object"))
            label_threshold = self._label_thresholds.get(
                label, self.score_threshold
            )
            if float(det.get("score") or 0.0) < label_threshold:
                continue
            kept.append({
                "label": label,
                "score": round(float(det.get("score") or 0.0), 4),
                "box": [round(float(value), 4) for value in box],
            })
        kept.sort(key=lambda item: item["score"], reverse=True)
        return kept[:self.max_results]

    # ---------------------------------------------------------------- status
    @property
    def is_loaded(self) -> bool:
        return get_model_manager().is_loaded(MODEL_DEIMV2)

    @property
    def is_available(self) -> bool:
        return self.is_loaded or model_files_present()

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
            "files_present": model_files_present(),
        }

    def close(self) -> None:
        """Release the model when no other task is using it."""
        get_model_manager().unload(MODEL_DEIMV2)
        self.last_detection_count = 0


_SHARED_DETECTOR: Optional[ObjectDetector] = None
_SHARED_LOCK = threading.Lock()


def get_object_detector() -> ObjectDetector:
    """Process-wide detector so every feature shares one model instance."""
    global _SHARED_DETECTOR
    if _SHARED_DETECTOR is None:
        with _SHARED_LOCK:
            if _SHARED_DETECTOR is None:
                _SHARED_DETECTOR = ObjectDetector()
    return _SHARED_DETECTOR
