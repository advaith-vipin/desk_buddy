"""Provider-neutral camera tools for the LLM.

The LLM never gets shell or filesystem access.  It gets five fixed JSON-schema
tools that talk to the shared :class:`CameraService` and the DEIMv2 detector:

* ``get_camera_snapshot`` — latest image (for vision-capable providers) plus
  structured detections.
* ``find_objects_in_camera`` — search live frames for a named COCO object and
  report its approximate position, retrying with newer frames.
* ``get_camera_status`` — running/stopped, model, FPS, inference time and the
  current object count.
* ``open_camera`` / ``close_camera`` — start/stop the shared camera.

The same definitions are understood by Ollama and OpenAI-compatible providers,
so every provider that supports tool calling gets the same camera features.
Cameras are always accessed through the existing application services; no
competing camera process is created.
"""

from __future__ import annotations

import base64
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from desk_buddy.camera_service import camera_service
from desk_buddy.models.manager import MODEL_DEIMV2, get_model_manager
from desk_buddy.photos.tools import ToolDefinition, _object_schema
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.vision.object_detector import (
    MODEL_DISPLAY_NAME,
    get_object_detector,
    map_label,
    resolve_requested_label,
    supported_labels,
)

TOOL_DEFINITIONS: List[ToolDefinition] = [
    ToolDefinition(
        "get_camera_snapshot",
        "Capture the latest Desk Buddy camera frame. Returns an image when the "
        "active provider supports image input, plus structured DEIMv2 object "
        "detections (labels, confidence scores, bounding boxes). Use this "
        "whenever you need to look at the desk or answer a visual question.",
        _object_schema({}),
    ),
    ToolDefinition(
        "find_objects_in_camera",
        "Look for one object in the live camera view using DEIMv2 COCO "
        "detection. Can retry with newer frames. Returns whether it was "
        "found, a confidence score, an approximate position (left/center/"
        "right, top/middle/bottom) and the other objects currently visible. "
        "Only the 80 COCO categories are supported; never claim to identify "
        "an arbitrary object.",
        _object_schema({
            "object": {
                "type": "string",
                "description": "The object the user asked for, e.g. phone, cup, person, laptop, tv.",
            },
            "min_confidence": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 0.99,
                "description": "Optional minimum detection confidence (default from settings).",
            },
            "attempts": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "How many newer camera frames to try (default 3).",
            },
        }, required=["object"]),
    ),
    ToolDefinition(
        "get_camera_status",
        "Return whether the camera is running or stopped, whether object "
        "detection is enabled, the detection model, current FPS, inference "
        "time and how many objects are currently detected.",
        _object_schema({}),
    ),
    ToolDefinition(
        "open_camera",
        "Start the shared Desk Buddy camera if it is stopped. This also updates "
        "the live camera preview.",
        _object_schema({}),
    ),
    ToolDefinition(
        "close_camera",
        "Stop the shared Desk Buddy camera safely and unload detection when it "
        "is no longer needed.",
        _object_schema({}),
    ),
]

_TOOL_BY_NAME = {definition.name: definition for definition in TOOL_DEFINITIONS}


def _position(box: List[float]) -> dict:
    """Human-readable horizontal/vertical position from a normalized box.

    Also returns the object's relative size (box area as a fraction of the
    frame, 0.0-1.0) so callers can tell a close-up object from a distant one.
    """
    try:
        x1, y1, x2, y2 = (float(value) for value in box)
    except (TypeError, ValueError):
        return {
            "horizontal": "unknown", "vertical": "unknown",
            "description": "somewhere in the camera view",
            "relative_size": 0.0,
            "size": "unknown",
        }
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    vertical = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    if horizontal == "center" and vertical == "middle":
        description = "in the center of the camera view"
    elif horizontal == "center":
        description = f"in the {vertical} half of the camera view"
    elif vertical == "middle":
        description = f"near the {horizontal} side of the camera view"
    else:
        description = f"near the {vertical}-{horizontal} of the camera view"

    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    area = width * height
    if area >= 0.25:
        size = "large"
    elif area >= 0.08:
        size = "medium"
    elif area >= 0.02:
        size = "small"
    else:
        size = "tiny"

    return {
        "horizontal": horizontal,
        "vertical": vertical,
        "description": description,
        "relative_size": round(area, 4),
        "size": size,
    }


def _is_partially_obstructed(box: List[float]) -> bool:
    """Heuristic: a box touching the frame edge is likely cut off / obstructed.

    DEIMv2 does not directly report occlusion, so we use box position as a
    conservative hint and never present it as a certainty.
    """
    try:
        x1, y1, x2, y2 = (float(value) for value in box)
    except (TypeError, ValueError):
        return False
    edge = 0.02
    return (x1 <= edge or y1 <= edge or x2 >= 1.0 - edge
            or y2 >= 1.0 - edge)


def _enrich_detection(det: dict, scene: dict, all_detections: List[dict]) -> dict:
    """Add position, size, obstruction, clarity and multi-category info.

    Nothing here is invented: obstruction is a conservative edge heuristic,
    clarity combines the model confidence with scene quality, and the
    same-category count comes straight from the detection list.
    """
    label = str(det.get("label") or "object")
    score = float(det.get("score") or 0.0)
    box = det.get("box") or []
    position = _position(box) if box else {
        "horizontal": "unknown", "vertical": "unknown",
        "description": "somewhere in the camera view",
        "relative_size": 0.0, "size": "unknown",
    }

    confident_at = float(config.get("vision", "confident_threshold", 0.45))
    clear = (
        score >= confident_at
        and scene.get("usable", False)
        and position.get("size") not in ("tiny",)
    )
    same_category = [
        d for d in all_detections
        if str(d.get("label") or "") == label
    ]
    multiple_same_category = len(same_category) > 1

    enriched = dict(det)
    enriched["position"] = position
    enriched["partially_obstructed"] = _is_partially_obstructed(box)
    enriched["clear_to_identify"] = bool(clear)
    enriched["multiple_same_category"] = multiple_same_category
    enriched["same_category_count"] = len(same_category)
    return enriched


def _confidence_sentence(label: str, score: float, position: dict) -> str:
    percent = int(round(score * 100))
    confident_at = float(config.get("vision", "confident_threshold", 0.45))
    if score >= confident_at:
        return (
            f"I found a {label} {position['description']} "
            f"({percent}% confidence)."
        )
    return (
        f"I might see a {label} {position['description']}, but I'm only "
        f"{percent}% confident, so I can't be sure."
    )


def _scene_quality(frame) -> dict:
    """Cheap brightness/sharpness check used to avoid confident claims.

    The COCO model can emit spurious boxes on a nearly black or badly
    out-of-focus frame.  Measure the scene and report it honestly instead of
    pretending a low-quality frame is reliable.
    """
    result = {
        "brightness": 0.0,
        "sharpness": 0.0,
        "lighting": "unknown",
        "focus": "unknown",
        "usable": False,
        "detail": "",
    }
    if frame is None or getattr(frame, "size", 0) == 0:
        return result
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    except Exception:
        return result
    try:
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return result

    dark_at = float(config.get("vision", "min_scene_brightness", 35.0))
    blur_at = float(config.get("vision", "min_scene_sharpness", 20.0))
    if brightness < dark_at * 0.65:
        lighting = "dark"
    elif brightness < dark_at:
        lighting = "dim"
    elif brightness > 225.0:
        lighting = "bright"
    else:
        lighting = "ok"
    if sharpness < blur_at * 0.5:
        focus = "blurry"
    elif sharpness < blur_at:
        focus = "soft"
    else:
        focus = "sharp"

    details = []
    if lighting in ("dark", "dim"):
        details.append("too dark")
    elif lighting == "bright":
        details.append("very bright")
    if focus in ("blurry", "soft"):
        details.append("out of focus")
    result.update({
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "lighting": lighting,
        "focus": focus,
        "usable": lighting not in ("dark", "dim") and focus != "blurry",
        "detail": " and ".join(details),
    })
    return result


class DefaultCameraHost:
    """Headless host used by the CLI/tests and as the GUI fallback."""

    def __init__(self):
        self._lock = threading.Lock()
        self._last_detections: List[dict] = []
        self._last_detection_at = 0.0
        self._detection_enabled = bool(
            config.get("vision", "detection_enabled", True)
        )

    # ------------------------------------------------------------- lifecycle
    def camera_status(self) -> dict:
        svc = camera_service()
        return {
            "state": "running" if svc.is_open else "starting" if svc.is_active else "closed",
            "running": bool(svc.is_open),
            "preview_open": False,
            "detail": svc.last_error or "",
        }

    def open_camera(self) -> dict:
        opened = camera_service().start()
        return {
            "opened": bool(opened),
            "state": "running" if camera_service().is_open else "starting",
            "detail": camera_service().last_error,
        }

    def close_camera(self) -> dict:
        camera_service().stop()
        return {"closed": True, "state": "closed"}

    def latest_frame(self):
        return camera_service().get_frame()

    # ------------------------------------------------------------- detection
    def latest_detections(self) -> List[dict]:
        with self._lock:
            return list(self._last_detections)

    def last_detection_age(self) -> float:
        with self._lock:
            return (
                time.monotonic() - self._last_detection_at
                if self._last_detection_at else float("inf")
            )

    def detection_enabled(self) -> bool:
        return self._detection_enabled

    def detection_stats(self) -> dict:
        detector = get_object_detector()
        return {
            "model": MODEL_DISPLAY_NAME,
            "model_loaded": detector.is_loaded,
            "inference_ms": round(detector.last_inference_ms, 1),
            "object_count": detector.last_detection_count,
            "fps": 0.0,
        }

    def run_detection(self, frame, threshold: Optional[float] = None) -> List[dict]:
        detections = get_object_detector().detect(frame, threshold=threshold)
        with self._lock:
            self._last_detections = detections
            self._last_detection_at = time.monotonic()
        return detections


class CameraToolExecutor:
    """Executes the camera tools for any tool-capable LLM provider."""

    def __init__(self, host=None):
        self.host = host or DefaultCameraHost()
        self._detector = get_object_detector()
        self._warned_unsupported = False

    def set_host(self, host) -> None:
        if host is not None:
            self.host = host

    # ------------------------------------------------------------- discovery
    def handles(self, name: str) -> bool:
        return name in _TOOL_BY_NAME

    def tool_definitions(self) -> List[dict]:
        return [definition.to_openai() for definition in TOOL_DEFINITIONS]

    # ------------------------------------------------------------- execution
    def execute(
        self,
        name: str,
        args: Dict[str, Any],
        user_message: str = "",
        call_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            if name == "get_camera_snapshot":
                return self._snapshot()
            if name == "find_objects_in_camera":
                return self._find_object(args or {})
            if name == "get_camera_status":
                return self._status()
            if name == "open_camera":
                return self._open()
            if name == "close_camera":
                return self._close()
            return {"ok": False, "error": f"Unknown camera tool '{name}'."}
        except Exception as exc:
            logger.error("Camera tool %s failed: %s", name, exc)
            return {"ok": False, "error": f"Camera tool failed: {exc}"}

    # ---------------------------------------------------------------- status
    def _camera_state(self) -> dict:
        try:
            return dict(self.host.camera_status())
        except Exception:
            svc = camera_service()
            return {
                "state": "running" if svc.is_open else "closed",
                "running": bool(svc.is_open),
                "preview_open": False,
                "detail": svc.last_error,
            }

    def _status(self) -> dict:
        state = self._camera_state()
        stats = {}
        try:
            stats = dict(self.host.detection_stats())
        except Exception:
            stats = {
                "model": MODEL_DISPLAY_NAME,
                "model_loaded": self._detector.is_loaded,
                "inference_ms": round(self._detector.last_inference_ms, 1),
                "object_count": self._detector.last_detection_count,
                "fps": 0.0,
            }
        detections = []
        try:
            detections = list(self.host.latest_detections())
        except Exception:
            pass
        detection_enabled = False
        try:
            detection_enabled = bool(self.host.detection_enabled())
        except Exception:
            pass
        model_loaded = bool(stats.get("model_loaded"))
        if detections:
            object_count = len(detections)
        elif detection_enabled and model_loaded:
            object_count = int(stats.get("object_count") or 0)
        else:
            object_count = 0
        return {
            "ok": True,
            "camera": state,
            "state": state.get("state", "unknown"),
            "running": bool(state.get("running")),
            "detection_enabled": detection_enabled,
            "model": stats.get("model", MODEL_DISPLAY_NAME),
            "model_loaded": model_loaded,
            "fps": stats.get("fps", 0.0),
            "inference_ms": stats.get("inference_ms", 0.0),
            "object_count": object_count,
            "detections": detections[:12],
            "message": (
                f"The camera is {state.get('state', 'unknown')}; "
                f"object detection is {'on' if detection_enabled else 'off'}; "
                f"{MODEL_DISPLAY_NAME} is "
                f"{'loaded' if model_loaded else 'unloaded'}."
            ),
        }

    # ------------------------------------------------------------ open/close
    def _open(self) -> dict:
        result = dict(self.host.open_camera() or {})
        # Give the shared camera a moment to deliver its first frame.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            state = self._camera_state()
            if state.get("running") and self.host.latest_frame() is not None:
                break
            if not state.get("running") and not camera_service().is_active:
                break
            time.sleep(0.1)
        state = self._camera_state()
        opened = bool(state.get("running")) or bool(result.get("opened"))
        return {
            "ok": True,
            "opened": opened,
            "camera": state,
            "state": state.get("state", "starting" if opened else "closed"),
            "message": (
                "The camera is running."
                if opened else
                "I asked the camera to start, but it has not opened yet."
            ),
        }

    def _close(self) -> dict:
        self.host.close_camera()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and camera_service().is_open:
            time.sleep(0.1)
        state = self._camera_state()
        return {
            "ok": True,
            "closed": not bool(state.get("running")),
            "camera": state,
            "state": state.get("state", "closed"),
            "message": "The camera is closed.",
        }

    # -------------------------------------------------------------- snapshot
    @staticmethod
    def _encode_frame(frame) -> str:
        """Encode an RGB frame as a base64 JPEG for image-capable providers."""
        try:
            ok, encoded = cv2.imencode(
                ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )
        except Exception:
            return ""
        return base64.b64encode(encoded.tobytes()).decode("ascii") if ok else ""

    def _snapshot(self) -> dict:
        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        frame = self._wait_for_frame()
        if frame is None:
            return {
                "ok": False,
                "error": "The camera is not producing frames yet.",
                "camera": state,
            }

        detections, inference_ms = self._detections_for_frame(frame)
        image_b64 = self._encode_frame(frame)
        scene = _scene_quality(frame)

        # Enrich every detection with position, size, obstruction, clarity and
        # same-category info so the LLM can report specifics rather than guess.
        enriched = [
            _enrich_detection(det, scene, detections) for det in detections
        ]
        labels = []
        for det in enriched:
            label = det.get("label")
            if label and label not in labels:
                labels.append(label)
        caveat = (
            f" The view is {scene['detail']}, so this result may be unreliable."
            if not scene["usable"] and scene["detail"] else ""
        )
        return {
            "ok": True,
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "image_mime": "image/jpeg",
            "_image_base64": image_b64,
            "detections": enriched,
            "object_count": len(enriched),
            "labels": labels,
            "model": MODEL_DISPLAY_NAME,
            "inference_ms": round(inference_ms, 1),
            "scene": scene,
            "message": (
                "Here is the latest camera image. I can see: "
                + (", ".join(labels) if labels else "no clearly identifiable objects")
                + "."
                + caveat
            ),
        }

    # ------------------------------------------------------------ find object
    def _find_object(self, args: Dict[str, Any]) -> dict:
        request = str(args.get("object") or "").strip()
        if not request:
            return {"ok": False, "error": "No object was specified."}

        label, supported = resolve_requested_label(request)
        if not supported or not label:
            return {
                "ok": True,
                "found": False,
                "supported": False,
                "requested": request,
                "message": (
                    f"I can't reliably identify '{request}' because DEIMv2 is "
                    "trained on the 80 common COCO categories only. Try asking "
                    "for something like a phone, cup, bottle, laptop, chair, "
                    "person, book, keyboard, tv or remote."
                ),
                "supported_examples": supported_labels()[:20],
            }

        try:
            attempts = int(args.get("attempts") or config.get(
                "vision", "search_attempts", 3))
        except (TypeError, ValueError):
            attempts = 3
        attempts = max(1, min(5, attempts))

        threshold = None
        if args.get("min_confidence") is not None:
            try:
                threshold = max(0.05, min(0.99, float(args["min_confidence"])))
            except (TypeError, ValueError):
                threshold = None
        if threshold is None:
            try:
                threshold = float(config.get("vision", "score_threshold", 0.25))
            except (TypeError, ValueError):
                threshold = 0.25

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        # Keep the model loaded for the whole search (multiple frames), and
        # release it afterwards so it unloads unless continuous detection is on.
        lease = None
        try:
            lease = get_model_manager().acquire(
                MODEL_DEIMV2, f"search: {label}"
            )
        except Exception as exc:
            return {
                "ok": False,
                "found": False,
                "requested": request,
                "label": label,
                "error": f"Object detection is unavailable: {exc}",
                "message": (
                    "I couldn't load the object detector, so I can't search "
                    "the camera right now."
                ),
            }

        found = None
        seen_labels: List[str] = []
        attempts_used = 0
        all_detections: List[dict] = []
        last_frame = None
        last_scene: dict = {}
        retry_delay = max(0.0, float(config.get(
            "vision", "search_retry_sec", 0.6)))
        try:
            for attempt in range(attempts):
                attempts_used = attempt + 1
                frame = self._wait_for_frame(timeout=2.5)
                if frame is None:
                    time.sleep(retry_delay)
                    continue
                last_frame = frame
                last_scene = _scene_quality(frame)
                detections = self._detector.detect(frame, threshold=threshold)
                all_detections = detections
                for det in detections:
                    det_label = map_label(str(det.get("label") or ""))
                    if det_label not in seen_labels:
                        seen_labels.append(det_label)
                    if det_label == label and found is None:
                        found = det
                if found is not None:
                    break
                if attempt + 1 < attempts:
                    time.sleep(retry_delay)
        finally:
            if lease is not None:
                lease.release()

        if found is not None:
            score = float(found.get("score") or 0.0)
            scene = last_scene or _scene_quality(last_frame)
            enriched_found = _enrich_detection(found, scene, all_detections)
            position = enriched_found["position"]
            message = _confidence_sentence(
                map_label(str(found.get("label") or label)), score, position
            )
            if not scene["usable"] and scene["detail"]:
                message += (
                    f" The view is {scene['detail']}, so I might be wrong."
                )
            enriched_all = [
                _enrich_detection(det, scene, all_detections)
                for det in all_detections
            ]
            result = {
                "ok": True,
                "found": True,
                "supported": True,
                "requested": request,
                "label": map_label(str(found.get("label") or label)),
                "score": round(score, 4),
                "box": found.get("box"),
                "position": position,
                "partially_obstructed": enriched_found["partially_obstructed"],
                "clear_to_identify": enriched_found["clear_to_identify"],
                "multiple_same_category": enriched_found[
                    "multiple_same_category"],
                "same_category_count": enriched_found["same_category_count"],
                "attempts": attempts_used,
                "visible_objects": seen_labels,
                "detections": enriched_all,
                "scene": scene,
                "message": message,
            }
            return self._attach_frame(result, last_frame)

        scene = last_scene or _scene_quality(last_frame)
        visible = (
            "Right now I can see: " + ", ".join(seen_labels) + "."
            if seen_labels else
            "I don't see any clearly identifiable objects in the current view."
        )
        if not scene["usable"] and scene["detail"]:
            advice = (
                f" The view is {scene['detail']}, so I might be missing it; "
                "try better lighting or bringing the object closer."
            )
        else:
            advice = " Try moving it closer to the camera or improving the lighting."
        enriched_all = [
            _enrich_detection(det, scene, all_detections)
            for det in all_detections
        ]
        result = {
            "ok": True,
            "found": False,
            "supported": True,
            "requested": request,
            "label": label,
            "attempts": attempts_used,
            "visible_objects": seen_labels,
            "detections": enriched_all,
            "scene": scene,
            "message": f"I can't see your {request} right now.{advice} " + visible,
        }
        return self._attach_frame(result, last_frame)

    @classmethod
    def _attach_frame(cls, result: dict, frame) -> dict:
        """Attach the searched frame for image-capable providers."""
        if frame is None:
            return result
        image_b64 = cls._encode_frame(frame)
        if image_b64:
            result["image_mime"] = "image/jpeg"
            result["_image_base64"] = image_b64
            result["width"] = int(frame.shape[1])
            result["height"] = int(frame.shape[0])
        return result

    # ---------------------------------------------------------------- helpers
    def _wait_for_frame(self, timeout: float = 4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self.host.latest_frame()
            if frame is not None:
                return frame
            if not camera_service().is_active:
                camera_service().start()
            time.sleep(0.1)
        return None

    def _detections_for_frame(self, frame) -> tuple[List[dict], float]:
        """Use recent continuous detections when they are still valid."""
        try:
            age = float(self.host.last_detection_age())
            enabled = bool(self.host.detection_enabled())
        except Exception:
            age = float("inf")
            enabled = False
        if enabled and age <= 1.5:
            detections = list(self.host.latest_detections())
            if detections:
                return detections, self._detector.last_inference_ms
        started = time.perf_counter()
        detections = self._detector.detect(frame)
        return detections, (time.perf_counter() - started) * 1000.0


def get_camera_tools() -> Optional[CameraToolExecutor]:
    """Best-effort factory used by DeskBuddy; never raises."""
    try:
        return CameraToolExecutor()
    except Exception as exc:
        logger.warning("Camera tools are unavailable: %s", exc)
        return None
