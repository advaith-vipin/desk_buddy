"""Face recognition orchestrator — Aadi and Aami run in parallel.

Fast, minimal face recognition using insightface:

* **Detection once per frame** (Haar Cascade) — one consistent box, no flicker.
* **ArcFace embedding once per frame** — shared insightface model, compared against
  both people in parallel threads.
* **Reference embeddings loaded from dataset photos** in Face_Project/dataset/.
* **No LLM, no voice correction, no slow paths** — pure local recognition.

Files:
* ``desk_buddy.vision.recognize_aadi`` — Aadi's references from dataset photos/
* ``desk_buddy.vision.recognize_aami`` — Aami's references from dataset photos/
"""

from __future__ import annotations

import threading
import time
import traceback
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from desk_buddy.camera_service import camera_service
from desk_buddy.models.manager import MODEL_FACE, get_model_manager
from desk_buddy.utils.config import config, resolve_path
from desk_buddy.utils.logging import logger
from desk_buddy.vision.recognize_aadi import (
    load_reference_embeddings as load_aadi,
    compare as compare_aadi,
)
from desk_buddy.vision.recognize_aami import (
    load_reference_embeddings as load_aami,
    compare as compare_aami,
)


# --------------------------------------------------------------------------- #
# Shared InsightFace model + detector (loaded once)
# --------------------------------------------------------------------------- #

_MODEL = None
_DETECTOR = None
_MODEL_LOADED = False
_MODEL_LOCK = threading.Lock()
_REFERENCE_LOAD_LOCK = threading.Lock()

_THRESHOLD = float(config.get("face_recognition", "threshold", 0.25))
_MARGIN = float(config.get("face_recognition", "margin", 0.02))
# Face detection interval (5 FPS = 0.2s)
_INTERVAL_SEC = max(0.05, float(config.get("face_recognition", "interval_sec", 0.2)))
# Face recognition interval (2 FPS = 0.5s) - only runs when face detected
_RECOGNITION_INTERVAL_SEC = max(0.05, float(config.get("face_recognition", "recognition_interval_sec", 0.5)))
_HISTORY_LEN = int(config.get("face_recognition", "history_len", 5))


def _load_shared_model_and_detector() -> bool:
    """Lazy one-time load of InsightFace model + Haar cascade."""
    global _MODEL, _DETECTOR, _MODEL_LOADED
    if _MODEL_LOADED:
        return True
    with _MODEL_LOCK:
        if _MODEL_LOADED:
            return True
        try:
            from insightface.app import FaceAnalysis

            logger.info("Loading InsightFace model (CPU)")

            weights_path = resolve_path(
                config.get(
                    "face_recognition",
                    "weights",
                    "./Face_Project/arcface_r50/arcface_r50.safetensors",
                )
            )
            cascade_path = config.get(
                "face_recognition",
                "cascade",
                "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
            )

            model = FaceAnalysis(name="buffalo_l")
            # Try to load the provided weights, fall back to buffalo_l defaults
            try:
                from safetensors.torch import load_file
                model.model.load_state_dict(load_file(str(weights_path)), strict=False)
                logger.info("Loaded custom ArcFace weights from %s", weights_path)
            except Exception:
                logger.info("Using default buffalo_l model (no custom weights)")

            model.prepare(ctx_id=0)  # CPU
            _MODEL = model

            detector = cv2.CascadeClassifier(str(cascade_path))
            if detector.empty():
                raise RuntimeError(
                    f"Could not load face detector cascade: {cascade_path}"
                )
            _DETECTOR = detector

            _MODEL_LOADED = True
            logger.info("InsightFace model + detector ready")
            return True
        except Exception as e:
            logger.error("Failed to load InsightFace model/detector: %s", e)
            logger.debug(traceback.format_exc())
            return False


def unload_shared_model() -> None:
    """Drop the InsightFace model so its memory is released.

    Called by the centralized model manager only after every face-recognition
    task has released its lease.  Reference embeddings are kept: they are tiny
    and are still valid for the same model.
    """
    global _MODEL, _DETECTOR, _MODEL_LOADED
    with _MODEL_LOCK:
        _MODEL = None
        _DETECTOR = None
        _MODEL_LOADED = False
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    logger.info("InsightFace model unloaded")


def _embedding_from_frame(frame) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Detect the largest face once and return its InsightFace embedding + box."""
    if _MODEL is None:
        return None, None

    try:
        import torch  # noqa: deferred

        # InsightFace expects RGB
        if frame.shape[2] == 3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb = frame

        faces = _MODEL.get(rgb)
        if not faces:
            return None, None

        # Pick the largest face; handle case where box might be None
        largest = None
        max_area = -1
        for f in faces:
            if f.box is not None:
                area = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])
                if area > max_area:
                    max_area = area
                    largest = f
            else:
                # If no box, use the first face available and compute box from keypoints
                largest = f
                break

        if largest is None:
            return None, None

        emb = largest.embedding.astype(np.float32)

        h, w = frame.shape[:2]
        # Compute box from keypoints if box is None
        if largest.box is not None:
            x = int(largest.box[0] * w)
            y = int(largest.box[1] * h)
            fw = int(largest.box[2] * w) - x
            fh = int(largest.box[3] * h) - y
        else:
            # Compute bounding box from 5 facial keypoints
            kps = largest.kps
            if kps is not None and len(kps) >= 5:
                # kps format: [[lefteye_x, lefteye_y], [righteye_x, righteye_y], [nose_x, nose_y], [mouth_left_x, mouth_left_y], [mouth_right_x, mouth_right_y]]
                # Compute min/max of all keypoints to get bounding box
                kps_x = kps[:, 0]
                kps_y = kps[:, 1]
                x1 = int(min(kps_x))
                y1 = int(min(kps_y))
                x2 = int(max(kps_x))
                y2 = int(max(kps_y))
                # Add some margin
                margin_x = int((x2 - x1) * 0.2)
                margin_y = int((y2 - y1) * 0.2)
                x = max(0, x1 - margin_x)
                y = max(0, y1 - margin_y)
                fw = min(x2 + margin_x + margin_x, w) - x
                fh = min(y2 + margin_y + margin_y, h) - y
            else:
                # No keypoints available, return embedding without box
                return emb, None
            fw, fh = fw, fh

        # Also return the box in normalized form
        box = [x / w, y / h, (x + fw) / w, (y + fh) / h]

        # Normalize the embedding
        norm = np.linalg.norm(emb) + 1e-12
        emb = emb / norm

        return emb, (x, y, fw, fh)
    except Exception as e:
        logger.error("embedding_from_frame error: %s", e)
        return None, None


def _recognize_aadi(live_vector: np.ndarray, threshold: float) -> Tuple[str, float]:
    """Dedicated function: recognize only Aadi. Runs in its own thread.

    Returns ("Aadi", score) when Aadi's score clears the threshold, else
    ("Unknown", score). Never returns "Aami".
    """
    try:
        score = float(compare_aadi(live_vector))
    except Exception as e:
        logger.debug("Aadi comparison failed: %s", e)
        score = 0.0
    label = "Aadi" if score >= threshold else "Unknown"
    return label, score


def _recognize_aami(live_vector: np.ndarray, threshold: float) -> Tuple[str, float]:
    """Dedicated function: recognize only Aami. Runs in its own thread.

    Returns ("Aami", score) when Aami's score clears the threshold, else
    ("Unknown", score). Never returns "Aadi".
    """
    try:
        score = float(compare_aami(live_vector))
    except Exception as e:
        logger.debug("Aami comparison failed: %s", e)
        score = 0.0
    label = "Aami" if score >= threshold else "Unknown"
    return label, score


def _compare_both(live_vector: np.ndarray, threshold: float) -> Tuple[str, str, float, float]:
    """Run Aadi and Aami recognition in parallel threads.

    Returns (aadi_label, aami_label, aadi_score, aami_score).
    Each label comes from that person's own dedicated function only.
    """
    results: dict[str, Tuple[str, float]] = {}
    lock = threading.Lock()
    threads: List[threading.Thread] = []

    def _run(name: str, fn) -> None:
        result = fn(live_vector, threshold)
        with lock:
            results[name] = result

    t1 = threading.Thread(target=_run, args=("Aadi", _recognize_aadi), daemon=True)
    t2 = threading.Thread(target=_run, args=("Aami", _recognize_aami), daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    aadi_label, aadi_score = results.get("Aadi", ("Unknown", 0.0))
    aami_label, aami_score = results.get("Aami", ("Unknown", 0.0))
    return aadi_label, aami_label, aadi_score, aami_score


# --------------------------------------------------------------------------- #
# FaceDetector — background thread
# --------------------------------------------------------------------------- #


class FaceDetector:
    """Background thread: detect face once, compare Aadi vs Aami in parallel."""

    def __init__(
        self,
        svc=None,
        on_faces: Optional[Callable[[List[dict]], None]] = None,
    ):
        self.svc = svc or camera_service()
        self.on_faces = on_faces
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._run_token = 0
        self._model_lease = None
        self._model_error = ""

        cfg = config.get_section("face_recognition")
        self.enabled = bool(cfg.get("enabled", False))
        self.threshold = float(cfg.get("threshold", _THRESHOLD))
        self.margin = float(cfg.get("margin", _MARGIN))
        self.history_len = max(1, int(cfg.get("history_len", _HISTORY_LEN)))
        # Face detection runs at this interval (5 FPS = 0.2s)
        self.interval_sec = max(0.05, float(cfg.get("interval_sec", _INTERVAL_SEC)))
        # Face recognition (expensive ArcFace) runs at this interval (2 FPS = 0.5s)
        # but ONLY when a face is detected
        self.recognition_interval_sec = max(0.05, float(cfg.get("recognition_interval_sec", _RECOGNITION_INTERVAL_SEC)))

        # Haar cascade parameters (tunable for better detection)
        self.haar_scale_factor = float(cfg.get("haar_scale_factor", 1.1))
        self.haar_min_neighbors = int(cfg.get("haar_min_neighbors", 5))
        self.haar_min_size = tuple(cfg.get("haar_min_size", [60, 60]))

        self._history: list[tuple[str, float, float]] = []
        self._last_recognition_time = 0.0
        self._last_face_box = None

    def start(self) -> None:
        if self._running:
            return
        if not self.enabled:
            logger.info("Face recognition disabled in config; not starting.")
            return
        self._running = True
        self._run_token += 1
        token = self._run_token
        self._thread = threading.Thread(
            target=self._loop, args=(token,), name="face-recognize", daemon=True
        )
        self._thread.start()
        logger.info(
            "FaceDetector started (interval %.2fs, threshold %.2f, margin %.2f)",
            self.interval_sec, self.threshold, self.margin,
        )

    def _loop(self, token: int) -> None:
        # Acquire the shared model lease on the worker thread: loading
        # InsightFace must never block the Tk main loop.
        try:
            self._model_lease = get_model_manager().acquire(
                MODEL_FACE, "face recognition"
            )
        except Exception as exc:
            self._model_error = str(exc)
            logger.error("FaceDetector: could not load InsightFace model: %s", exc)
            self._running = False
            return

        # Serialize the one-time reference loads. A stop/start cycle can
        # briefly overlap two threads; the token check below makes sure only
        # the newest one ever reads frames or touches the camera.
        with _REFERENCE_LOAD_LOCK:
            try:
                load_aadi(_MODEL, _DETECTOR)
            except Exception as e:
                logger.error("Failed to load Aadi references: %s", e)
            try:
                load_aami(_MODEL, _DETECTOR)
            except Exception as e:
                logger.error("Failed to load Aami references: %s", e)

        # stop() may have been called while the model was loading. Never
        # reopen the shared camera in that case.
        if not self._running or token != self._run_token:
            if self._model_lease:
                self._model_lease.release()
            return
        self.svc.start()
        while self._running and token == self._run_token:
            t0 = time.monotonic()
            try:
                if self.svc.is_open:
                    frame = self.svc.get_frame()
                    if frame is not None:
                        faces = self._detect_and_recognize(frame)
                        if self.on_faces is not None:
                            try:
                                self.on_faces(faces)
                            except Exception as e:
                                logger.debug("Face callback failed: %s", e)
            except Exception as e:
                logger.error("FaceDetector loop error: %s", e)
                # Don't exit - keep running, just skip this frame
            elapsed = time.monotonic() - t0
            deadline = time.monotonic() + max(0.0, self.interval_sec - elapsed)
            while (
                self._running
                and token == self._run_token
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
        if self._model_lease:
            self._model_lease.release()

    def _detect_and_recognize(self, frame) -> List[dict]:
        """Detect face (fast Haar cascade) every frame, recognize (slow ArcFace) at lower rate."""
        # Quick face detection using Haar cascade (very fast)
        face_box = self._detect_face_haar(frame)
        
        now = time.monotonic()
        should_recognize = False
        
        if face_box is not None:
            # Face detected - check if we should run recognition
            time_since_recognition = now - self._last_recognition_time
            if time_since_recognition >= self.recognition_interval_sec:
                should_recognize = True
                self._last_recognition_time = now
                self._last_face_box = face_box
            elif self._last_face_box is not None:
                # Use last known face box for display
                face_box = self._last_face_box
        
        if should_recognize and face_box is not None:
            # Run full recognition (ArcFace embedding + comparison)
            return self._recognize_once(frame, face_box)
        elif face_box is not None:
            # Face detected but not time for recognition yet - return box with "Scanning" label
            h, w = frame.shape[:2]
            x, y, fw, fh = face_box
            box = [x / w, y / h, (x + fw) / w, (y + fh) / h]
            return [{"box": box, "label": "Scanning", "score": 0.0, "confident": False}]
        
        return []

    def _detect_face_haar(self, frame) -> Optional[Tuple[int, int, int, int]]:
        """Fast Haar cascade face detection. Returns (x, y, w, h) or None."""
        if _DETECTOR is None:
            return None
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = _DETECTOR.detectMultiScale(
                gray,
                scaleFactor=self.haar_scale_factor,
                minNeighbors=self.haar_min_neighbors,
                minSize=self.haar_min_size,
            )
            if len(faces) == 0:
                logger.debug("Haar cascade: no faces detected")
                return None
            # Return largest face
            largest = max(faces, key=lambda f: f[2] * f[3])
            logger.debug(f"Haar cascade: detected face at {largest}")
            return tuple(largest)  # (x, y, w, h)
        except Exception as e:
            logger.error(f"Haar cascade detection error: {e}")
            return None

    def _recognize_once(self, frame, face_box) -> List[dict]:
        """Run ArcFace recognition on a detected face box."""
        x, y, fw, fh = face_box
        
        # Crop face region
        h, w = frame.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + fw)
        y2 = min(h, y + fh)
        
        if x2 <= x1 or y2 <= y1:
            return []
        
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return []
        
        # Get embedding from face crop
        vector, _ = _embedding_from_frame(face_crop)
        if vector is None:
            return []
        
        # Normalize box to original frame coordinates
        box = [x1 / w, y1 / h, x2 / w, y2 / h]

        aadi_label, aami_label, aadi_score, aami_score = _compare_both(vector, self.threshold)
        best_score = max(aadi_score, aami_score)

        logger.debug(
            "FACE: Aadi=%.3f Aami=%.3f best=%.3f threshold=%.2f",
            aadi_score, aami_score, best_score, self.threshold,
        )

        # Each person is labeled only by their own dedicated function.
        aadi_confident = aadi_label == "Aadi"
        aami_confident = aami_label == "Aami"

        if aadi_confident and not aami_confident:
            raw_label = "Aadi"
        elif aami_confident and not aadi_confident:
            raw_label = "Aami"
        elif aadi_confident and aami_confident:
            # Both cleared the threshold: pick the clearer match; too close = Unknown.
            if abs(aadi_score - aami_score) < self.margin:
                raw_label = "Unknown"
            elif aadi_score > aami_score:
                raw_label = "Aadi"
            else:
                raw_label = "Aami"
        else:
            raw_label = "Unknown"

        label = self._smooth(raw_label, best_score)
        return [
            {"box": box, "label": label, "score": best_score,
             "confident": raw_label != "Unknown"}
        ]

    def _smooth(self, label: str, score: float) -> str:
        now = time.monotonic()
        self._history.append((label, score, now))
        cutoff = now - 2.0
        while self._history and self._history[0][2] < cutoff:
            self._history.pop(0)
        if not self._history:
            return label

        weights: dict[str, float] = {}
        for lab, sc, t in self._history:
            recency = 1.0 / (now - t + 0.1)
            weights[lab] = weights.get(lab, 0.0) + sc * recency

        best_label = None
        best_weight = -1.0
        for lab, sc, t in reversed(self._history):
            w = weights[lab]
            if w > best_weight:
                best_weight = w
                best_label = lab
        return best_label or label

    def request_stop(self) -> None:
        """Signal the loop to stop without waiting for it to finish.

        Used by the GUI so the status indicator turns off immediately; the
        blocking join is done separately via :meth:`stop`.
        """
        self._running = False
        self._run_token += 1

    def stop(self) -> None:
        self.request_stop()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)
        self._release_model()
        logger.info("FaceDetector stopped")

    @property
    def is_running(self) -> bool:
        """True only while the background recognition thread is alive."""
        return bool(
            self._running
            and self._thread is not None
            and self._thread.is_alive()
        )
