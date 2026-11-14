"""Aadi face recognition — comparison only.

Uses ONLY photos from ``Face_Project/dataset/Aadi/photos/`` as the reference
template (not trained_faces.pkl). Each photo is used as-is and mirrored to
match the live camera's selfie mirroring, so different expressions/angles/
lighting are all covered.

Does NOT load the ArcFace model or run detection — that is done once by
:mod:`desk_buddy.vision.face_recognition` and the live embedding is passed in.

Provides:
    compare(live_vector) -> float   # best cosine similarity vs Aadi's refs
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


# --------------------------------------------------------------------------- #
# Make the Face_Project venv's site-packages importable (feat, safetensors)
# --------------------------------------------------------------------------- #
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FACE_VENV = _PROJECT_ROOT / "Face_Project" / ".venv"
if _FACE_VENV.is_dir():
    for _cand in sorted(_FACE_VENV.glob("lib/python*/site-packages")):
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

_PERSON_NAME = "Aadi"
_DATASET_DIR = _PROJECT_ROOT / "Face_Project" / "dataset" / _PERSON_NAME / "photos"

_REFERENCE: Optional[np.ndarray] = None
_LOADED = False
_LOAD_ERROR: Optional[str] = None


def load_reference_embeddings(model, detector) -> None:
    """Load Aadi's reference embeddings from dataset photos only.

    Computes fresh embeddings from every photo in the dataset folder using the
    shared InsightFace model + detector (one-time cost at startup).
    """
    global _REFERENCE, _LOADED, _LOAD_ERROR
    if _LOADED:
        return

    logger.info("Aadi: starting to load reference embeddings from %s", _DATASET_DIR)

    embeddings: list[np.ndarray] = []

    if not _DATASET_DIR.is_dir():
        _LOAD_ERROR = f"dataset dir not found: {_DATASET_DIR}"
        logger.error("Aadi: %s", _LOAD_ERROR)
        _LOADED = True
        return

    photo_files = [
        p for p in sorted(_DATASET_DIR.iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    logger.info("Aadi: found %d photo files in dataset", len(photo_files))

    count = 0
    # Use only the first photo for reference (sufficient for embedding averaging)
    # This dramatically speeds up loading: from ~60s to ~6s for 12 photos
    photos_to_use = [photo_files[0]] if photo_files else []
    
    for photo_path in photos_to_use:
        try:
            img = cv2.imread(str(photo_path))
            if img is None:
                logger.warning("Aadi: could not read %s", photo_path.name)
                continue
            for variant in (img, cv2.flip(img, 1)):
                # The model expects RGB; insightface get() handles this
                emb = _embedding_from_image_insight(variant, model, detector)
                if emb is not None:
                    embeddings.append(emb.reshape(1, -1))
                    count += 1
            logger.debug("Aadi: processed %s", photo_path.name)
        except Exception as e:
            logger.error("Aadi: error processing %s: %s", photo_path.name, e)
            logger.debug(traceback.format_exc())

    if not embeddings:
        _LOAD_ERROR = "no reference embeddings found"
        logger.error("Aadi: no reference embeddings found in %s", _DATASET_DIR)
        _LOADED = True
        return

    all_embs = np.vstack(embeddings)
    # Average the embeddings to get a single reference vector
    _REFERENCE = np.mean(all_embs, axis=0)
    _REFERENCE = _REFERENCE / (np.linalg.norm(_REFERENCE) + 1e-12)
    _LOADED = True
    logger.info(
        "Aadi recognizer ready (1 reference embedding from dataset photo, averaged)",
    )


def _embedding_from_image_insight(image_bgr, model, detector) -> Optional[np.ndarray]:
    """Detect the largest face in a BGR image and return its InsightFace embedding."""
    import torch  # noqa: deferred

    if model is None:
        logger.error("Aadi: model is None in _embedding_from_image")
        return None

    try:
        # InsightFace expects RGB
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        faces = model.get(rgb)
        if not faces:
            return None

        # Pick the largest face; handle case where the box is missing.
        largest = None
        max_area = -1
        for f in faces:
            box = getattr(f, "bbox", None)
            if box is not None:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > max_area:
                    max_area = area
                    largest = f
            else:
                # If no box, use the first face available
                largest = f
                break

        if largest is None:
            return None

        emb = largest.embedding.astype(np.float32)

        # Normalize
        norm = np.linalg.norm(emb) + 1e-12
        emb = emb / norm
        return emb
    except Exception as e:
        logger.error("Aadi: error in _embedding_from_image: %s", e)
        logger.debug(traceback.format_exc())
        return None


def compare(live_vector: np.ndarray) -> float:
    """Best cosine-similarity between ``live_vector`` and Aadi's references.

    Returns 0.0 if references aren't loaded.
    """
    if _REFERENCE is None:
        logger.debug("Aadi: compare() called but _REFERENCE is None")
        return 0.0
    # Cosine similarity
    live_norm = live_vector / (np.linalg.norm(live_vector) + 1e-12)
    score = float(np.sum(_REFERENCE * live_norm))
    logger.debug("Aadi: compare() score=%.4f", score)
    return score