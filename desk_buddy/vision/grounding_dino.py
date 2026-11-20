"""Grounding DINO open-vocabulary object detection for Desk Buddy.

Model: ``IDEA-Research/grounding-dino-tiny`` by default (configurable).
Architecture: Grounding DINO (Transformers), open vocabulary: it can be asked
to find *any* object described in plain English — a battery, a charger, a
screwdriver, a Monstera plant, ... — without any retraining or new categories.

This is the *secondary* detector: Desk Buddy always tries the primary
detector (DEIMv2 DINOv3-X, the 80 COCO categories) first, and only falls back
to Grounding DINO when the requested object is outside COCO or the primary
detector cannot find it.  Results from both models are merged and near
duplicates removed.

The exact pretrained weights are downloaded once into
``models/grounding_dino/`` and loaded from disk on every later start.  Inference
is CPU-only (Raspberry Pi 5 friendly) and is handled by the shared
:class:`desk_buddy.models.ModelManager`, so the model is loaded only while a
search actually needs it and unloaded when idle — it is never preloaded at
startup.

Accuracy note: Grounding DINO is open vocabulary but not omniscient.  Small,
distant, heavily occluded or unusually named objects can be missed, and its
confidence scores are not directly comparable to DEIMv2's.  Callers must treat
low-confidence results honestly rather than inventing an identification.
Grounding DINO also does not identify species: a query like "a plant" returns
"a plant", never a botanical name.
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

from desk_buddy.models.manager import MODEL_GROUNDING_DINO, get_model_manager
from desk_buddy.utils.config import PROJECT_ROOT, config
from desk_buddy.utils.logging import logger

# ---------------------------------------------------------------------------
# Model identity.  Grounding DINO-tiny is the smallest official checkpoint and
# the best fit for a Raspberry Pi 5; a larger repo can be configured.
# ---------------------------------------------------------------------------

DEFAULT_MODEL_REPO = "IDEA-Research/grounding-dino-tiny"
MODEL_DISPLAY_NAME = "Grounding DINO"
MODEL_URL = f"https://huggingface.co/{DEFAULT_MODEL_REPO}"

_DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "grounding_dino"
_REQUIRED_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")

# Conservative defaults: high enough that we rarely invent objects, low enough
# to catch small desk items.  Both are configurable in config.yaml.
DEFAULT_BOX_THRESHOLD = 0.30
DEFAULT_TEXT_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Local model directory & download
# ---------------------------------------------------------------------------

def grounding_dino_model_dir() -> Path:
    """Local model directory, honouring an optional config override."""
    configured = config.get("vision", "grounding_dino_model_path", None)
    if configured:
        path = Path(str(configured))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    return _DEFAULT_MODEL_DIR


def grounding_dino_model_repo() -> str:
    """Hugging Face repository id for the Grounding DINO checkpoint."""
    return str(
        config.get("vision", "grounding_dino_model_repo", DEFAULT_MODEL_REPO)
        or DEFAULT_MODEL_REPO
    )


def grounding_model_files_present(path: Optional[Path] = None) -> bool:
    directory = Path(path or grounding_dino_model_dir())
    return all((directory / name).is_file() for name in _REQUIRED_FILES)


def grounding_model_required_files() -> Sequence[str]:
    return tuple(_REQUIRED_FILES)


def _grounding_repo_files_on_hub(repo_id: str) -> Tuple[bool, str]:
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


def ensure_grounding_dino_model() -> bool:
    """Download the Grounding DINO checkpoint once if it is not on disk.

    Returns ``False`` (never raises) when the download fails, so the caller
    can report an honest "model unavailable" message instead of pretending
    detection works.
    """
    directory = grounding_dino_model_dir()
    if grounding_model_files_present(directory):
        return True

    repo_id = grounding_dino_model_repo()
    ok, detail = _grounding_repo_files_on_hub(repo_id)
    if not ok:
        logger.error(
            "Grounding DINO repository %s is not usable: %s.",
            repo_id, detail,
        )
        return False

    try:
        from huggingface_hub import snapshot_download

        directory.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Downloading Grounding DINO (%s) to %s ...", repo_id, directory
        )
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(directory),
            allow_patterns=list(_REQUIRED_FILES) + ["README.md"],
        )
        ok = grounding_model_files_present(directory)
        if not ok:
            logger.error(
                "Grounding DINO download finished but required files are missing"
            )
        return ok
    except Exception as exc:
        logger.error("Could not download Grounding DINO from %s: %s", repo_id, exc)
        return False


# ---------------------------------------------------------------------------
# Label / query helpers
# ---------------------------------------------------------------------------

def normalise_query(request: str) -> str:
    """Turn a user request into a Grounding DINO caption phrase.

    Grounding DINO works best with noun-phrase captions ("a battery", "the
    potted plant on the left").  Articles and possessives are normalised, but
    the wording is otherwise left untouched so open-vocabulary queries like
    "my USB-C charger" reach the model unchanged.
    """
    cleaned = " ".join(str(request or "").strip().split())
    if not cleaned:
        return "object"
    lowered = cleaned.lower()
    for prefix in ("my ", "the ", "a ", "an ", "your ", "this ", "that "):
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    if not cleaned.lower().startswith(("a ", "an ", "the ", "this ", "that ")):
        # Grounding DINO captions read better with an article.  The article
        # is cosmetic for the model, so "a" is used uniformly.
        cleaned = "a " + cleaned
    return cleaned.strip()


def queries_for(request: str) -> List[str]:
    """One or two caption phrases for a single object request.

    Two phrases cover the way people speak ("my phone" vs "phone") without
    multiplying the model's work.
    """
    primary = normalise_query(request)
    seen = {primary.lower()}
    phrases = [primary]
    words = primary.split()
    if len(words) > 2:
        core = " ".join(words[1:])  # drop the article: "a USB-C charger" -> "USB-C charger"
        if core.lower() not in seen:
            seen.add(core.lower())
            phrases.append(core)
    return phrases


# ---------------------------------------------------------------------------
# Loaded model bundle
# ---------------------------------------------------------------------------

@dataclass
class LoadedGroundingDino:
    """The loaded model bundle held by the ModelManager."""

    model: Any
    processor: Any
    device: str = "cpu"


def _torch_threads() -> int:
    try:
        configured = int(config.get("vision", "num_threads", 2))
    except (TypeError, ValueError):
        configured = 2
    return max(1, min(configured, os.cpu_count() or 1))


def load_grounding_dino_model() -> Optional[LoadedGroundingDino]:
    """Load the exact pretrained Grounding DINO model + processor from disk.

    Called by the model manager, never directly by the UI thread at startup.
    """
    if not ensure_grounding_dino_model():
        raise RuntimeError(
            f"Grounding DINO model files are missing. Verify the repository "
            f"{grounding_dino_model_repo()} contains the required files, or "
            f"place them at {grounding_dino_model_dir()}."
        )

    directory = str(grounding_dino_model_dir())
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForZeroShotObjectDetection

        threads = _torch_threads()
        try:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        processor = AutoImageProcessor.from_pretrained(
            directory, local_files_only=True
        )
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            directory, local_files_only=True
        )
        model.eval()

        loaded = LoadedGroundingDino(model=model, processor=processor, device="cpu")
        logger.info(
            "Grounding DINO ready (CPU, %d torch threads)",
            threads,
        )
        return loaded
    except Exception as exc:
        logger.error("Grounding DINO load failed: %s", exc)
        raise


def unload_grounding_dino_model(value: Any) -> None:
    """Drop the manager's reference so RSS can fall."""
    value = None
    gc.collect()


# ---------------------------------------------------------------------------
# Output decoding
# ---------------------------------------------------------------------------

def _decode_grounding_detections(
    outputs: Any,
    processor: Any,
    input_ids: Any,
    *,
    box_threshold: float,
    text_threshold: float,
    frame_h: int,
    frame_w: int,
) -> List[dict]:
    """Decode Grounding DINO outputs into normalized xyxy boxes."""
    results = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=input_ids,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(frame_h, frame_w)],
    )

    detections: List[dict] = []
    result = results[0] if isinstance(results, (list, tuple)) else results
    boxes = result.get("boxes")
    scores = result.get("scores")
    labels = result.get("labels")
    if boxes is None:
        return detections

    boxes = boxes.detach().cpu().tolist() if hasattr(boxes, "detach") else list(boxes)
    scores = scores.detach().cpu().tolist() if hasattr(scores, "detach") else list(scores)
    labels = list(labels)

    for box, score, label in zip(boxes, scores, labels):
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        # Normalise absolute pixels -> 0.0-1.0 of frame width/height.
        nx1 = max(0.0, min(1.0, x1 / frame_w))
        ny1 = max(0.0, min(1.0, y1 / frame_h))
        nx2 = max(0.0, min(1.0, x2 / frame_w))
        ny2 = max(0.0, min(1.0, y2 / frame_h))
        label_text = str(label).strip() or "object"
        # Lower-case, article-free canonical label for matching/display.
        label_norm = " ".join(label_text.lower().split())
        for article in ("a ", "an ", "the "):
            if label_norm.startswith(article):
                label_norm = label_norm[len(article):]
                break
        detections.append({
            "label": label_norm,
            "raw_label": label_text,
            "score": float(score),
            "box": [nx1, ny1, nx2, ny2],
        })
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections


# ---------------------------------------------------------------------------
# GroundingDinoDetector
# ---------------------------------------------------------------------------

class GroundingDinoDetector:
    """Open-vocabulary detector with model-manager lifecycle.

    Construction is cheap and never loads the model.  ``detect`` acquires a
    short lease; continuous callers should hold a lease via the shared model
    manager so the model is not reloaded for every frame.
    """

    def __init__(
        self,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        max_results: Optional[int] = None,
    ):
        self.model_name = MODEL_DISPLAY_NAME
        self.model_id = DEFAULT_MODEL_REPO
        self.model_dir = str(grounding_dino_model_dir())
        try:
            self.box_threshold = max(
                0.05, min(0.99, float(
                    config.get("vision", "grounding_dino_box_threshold",
                               DEFAULT_BOX_THRESHOLD)
                    if box_threshold is None else box_threshold)))
        except (TypeError, ValueError):
            self.box_threshold = DEFAULT_BOX_THRESHOLD
        try:
            self.text_threshold = max(
                0.05, min(0.99, float(
                    config.get("vision", "grounding_dino_text_threshold",
                               DEFAULT_TEXT_THRESHOLD)
                    if text_threshold is None else text_threshold)))
        except (TypeError, ValueError):
            self.text_threshold = DEFAULT_TEXT_THRESHOLD
        self.max_results = (
            int(config.get("vision", "grounding_dino_max_results", 8))
            if max_results is None else int(max_results)
        )
        self.min_box_area = 0.002
        self.min_box_side = 0.02

        self._infer_lock = threading.Lock()
        self.last_inference_ms = 0.0
        self.last_detection_count = 0
        self.last_error = ""
        self.last_frame_at = 0.0

    # ---------------------------------------------------------------- detect
    def detect(
        self,
        frame_rgb,
        text_query: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> List[dict]:
        """Find objects matching ``text_query`` in an RGB frame.

        Returns ``[{"label", "score", "box", "raw_label"}, ...]`` sorted by
        confidence.  ``box`` is ``[x1, y1, x2, y2]`` normalized to 0.0-1.0.
        Any failure is logged and produces an empty list rather than raising.
        """
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return []
        if getattr(frame_rgb, "ndim", 0) != 3:
            return []

        manager = get_model_manager()
        started = time.perf_counter()
        try:
            lease = manager.acquire(
                MODEL_GROUNDING_DINO, f"open-vocabulary search: {text_query}"
            )
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Grounding DINO unavailable: %s", exc)
            return []

        try:
            loaded: LoadedGroundingDino = lease.value
            with self._infer_lock:
                detections = self._infer(
                    loaded, frame_rgb, text_query,
                    box_threshold=(
                        self.box_threshold if box_threshold is None
                        else float(box_threshold)),
                    text_threshold=(
                        self.text_threshold if text_threshold is None
                        else float(text_threshold)),
                )
            self.last_inference_ms = (time.perf_counter() - started) * 1000.0
            self.last_frame_at = time.time()
            self.last_error = ""
            kept = self._keep_reasonable(detections)
            self.last_detection_count = len(kept)
            return kept
        except Exception as exc:
            self.last_error = str(exc)
            logger.debug("Grounding DINO inference failed: %s", exc)
            return []
        finally:
            lease.release()

    def _infer(
        self,
        loaded: LoadedGroundingDino,
        frame_rgb,
        text_query: str,
        box_threshold: float,
        text_threshold: float,
    ) -> List[dict]:
        import torch

        h, w = frame_rgb.shape[:2]
        if h <= 0 or w <= 0:
            return []

        processor = loaded.processor
        queries = queries_for(text_query)
        inputs = processor(
            images=frame_rgb, text=queries, return_tensors="pt"
        )
        inputs = {key: value.to("cpu") for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = loaded.model(**inputs)

        detections = _decode_grounding_detections(
            outputs,
            processor,
            inputs.get("input_ids"),
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            frame_h=h,
            frame_w=w,
        )
        return detections[: max(self.max_results, 16)]

    def _keep_reasonable(self, detections: List[dict]) -> List[dict]:
        """Filter degenerate / tiny boxes before handing results up."""
        kept: List[dict] = []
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
            kept.append({
                "label": str(det.get("label") or "object"),
                "raw_label": str(det.get("raw_label") or "object"),
                "score": round(float(det.get("score") or 0.0), 4),
                "box": [round(float(value), 4) for value in box],
            })
        kept.sort(key=lambda item: item["score"], reverse=True)
        return kept[: self.max_results]

    # ---------------------------------------------------------------- status
    @property
    def is_loaded(self) -> bool:
        return get_model_manager().is_loaded(MODEL_GROUNDING_DINO)

    @property
    def is_available(self) -> bool:
        return self.is_loaded or grounding_model_files_present()

    def status(self) -> dict:
        return {
            "model": self.model_name,
            "model_id": self.model_id,
            "model_dir": self.model_dir,
            "loaded": self.is_loaded,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "inference_ms": round(self.last_inference_ms, 1),
            "object_count": self.last_detection_count,
            "last_error": self.last_error,
            "files_present": grounding_model_files_present(),
        }

    def close(self) -> None:
        """Release the model when no other task is using it."""
        get_model_manager().unload(MODEL_GROUNDING_DINO)
        self.last_detection_count = 0


_SHARED_DETECTOR: Optional[GroundingDinoDetector] = None
_SHARED_LOCK = threading.Lock()


def get_grounding_dino_detector() -> GroundingDinoDetector:
    """Process-wide detector so every feature shares one model instance."""
    global _SHARED_DETECTOR
    if _SHARED_DETECTOR is None:
        with _SHARED_LOCK:
            if _SHARED_DETECTOR is None:
                _SHARED_DETECTOR = GroundingDinoDetector()
    return _SHARED_DETECTOR
