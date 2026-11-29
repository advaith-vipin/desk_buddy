"""Provider-neutral camera tools for the LLM.

The LLM never gets shell or filesystem access.  It gets tools that talk to the
shared :class:`CameraService` and the YOLO26n detector:

* ``get_camera_snapshot`` — latest image (for vision-capable providers) plus
  structured detections.
* ``find_objects_in_camera`` — search live frames for a named object and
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
from desk_buddy.models.manager import MODEL_YOLO26, get_model_manager
from desk_buddy.vision.object_memory import (
    MAX_OBJECTS,
    crop_detection,
    extract_object_name,
    get_object_memory,
)
from desk_buddy.vision.personality import get_personality
from desk_buddy.vision.yolo_detector import YOLO_DISPLAY_NAME, get_yolo_detector
from desk_buddy.photos.tools import ToolDefinition, _object_schema
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.vision.unified_search import (
    _label_matches_request,
)
from desk_buddy.vision.object_parser import (
    parse_object_request,
    is_vague_object,
)

TOOL_DEFINITIONS: List[ToolDefinition] = [
    ToolDefinition(
        "get_camera_snapshot",
        "Capture the latest Desk Buddy camera frame. Returns an image when the "
        "active provider supports image input, plus structured object "
        "detections (labels, confidence scores, bounding boxes). Use this "
        "whenever you need to look at the desk or answer a visual question.",
        _object_schema({}),
    ),
    ToolDefinition(
        "find_objects_in_camera",
        "Look for one object in the live camera view using YOLO26n object "
        "detection. Retries with newer camera frames. Returns whether it was "
        "found, a confidence score, an approximate position "
        "(left/center/right, top/middle/bottom), how many matching objects "
        "there are and the other objects currently visible. Understands "
        "natural requests with typos (e.g. 'find my battrey', 'where is my "
        "fone') and descriptions (e.g. 'the thing I charge my phone with'). "
        "Only YOLO26n's supported categories are detected; if YOLO26n cannot "
        "recognize the requested object, it reports honestly instead of "
        "guessing. Never invents an identification.",
        _object_schema({
            "object": {
                "type": "string",
                "description": "The object the user asked for, e.g. phone, cup, person, laptop, tv, plant, battery, screwdriver.",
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
            "track": {
                "type": "boolean",
                "description": "Keep tracking the object while it stays visible.",
            },
        }, required=["object"]),
    ),
    ToolDefinition(
        "learn_object",
        "Save an object the user has taught Desk Buddy about, so it is "
        "recognized as familiar in future camera views. Provide the object "
        "name (e.g. 'battery') and an optional short description. The latest "
        "camera frame is cropped around the given box (if provided) and stored "
        "as the reference image. Returns the total number of remembered objects "
        "(maximum 20; least-recently-used evicted first).",
        _object_schema({
            "name": {
                "type": "string",
                "description": "The object name, e.g. 'battery' or 'phone charger'.",
            },
            "description": {
                "type": "string",
                "description": "Optional short description of the object.",
            },
            "box": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Optional [x1, y1, x2, y2] box (0-1) of the object in the latest frame.",
            },
        }, required=["name"]),
    ),
    ToolDefinition(
        "examine_camera_image",
        "Examine the current camera view to answer a question about what is "
        "visible: colours, counts, positions, scenes or attributes (for "
        "example 'what objects are on my desk?', 'find something red', "
        "'is there an animal?', 'describe the view'). Uses a vision-language "
        "model (Ollama) when one is configured and reachable; otherwise falls "
        "back to object detection and reports what it can see honestly. "
        "Prefer find_objects_in_camera when the user is asking for one specific "
        "named object.",
        _object_schema({
            "question": {
                "type": "string",
                "description": "What to look for or understand about the image, e.g. 'what objects are on the desk?'",
            },
        }, required=["question"]),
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
    ToolDefinition(
        "cancel_operation",
        "Cancel the current in-progress camera operation: an object search, "
        "tracking, learning, or camera analysis. Stops immediately and returns "
        "the camera to idle preview. Use this when you want to stop Desk Buddy "
        "from looking for or learning about something.",
        _object_schema({}),
    ),
    ToolDefinition(
        "begin_learn_object",
        "Stage (but do not save) an object the user has taught Desk Buddy "
        "about. Provide the object name (e.g. 'battery') and an optional short "
        "description. The latest camera frame is cropped around the given box "
        "(if provided) and held as a pending reference. Returns a cancel token "
        "and the staged count. Use confirm_learn_object to save, or "
        "cancel_learn_object to abort before anything is written.",
        _object_schema({
            "name": {
                "type": "string",
                "description": "The object name, e.g. 'battery' or 'phone charger'.",
            },
            "description": {
                "type": "string",
                "description": "Optional short description of the object.",
            },
            "box": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Optional [x1, y1, x2, y2] box (0-1) of the object in the latest frame.",
            },
        }, required=["name"]),
    ),
    ToolDefinition(
        "confirm_learn_object",
        "Save a previously staged object to object memory. Provide the cancel "
        "token returned by begin_learn_object. Returns the saved object and the "
        "total remembered count (maximum 20; least-recently-used evicted first).",
        _object_schema({
            "token": {
                "type": "string",
                "description": "The cancel token returned by begin_learn_object.",
            },
        }, required=["token"]),
    ),
    ToolDefinition(
        "cancel_learn_object",
        "Cancel a staged object learn before it is saved. Provide the cancel "
        "token returned by begin_learn_object. The staged reference image is "
        "deleted and nothing is written to memory.",
        _object_schema({
            "token": {
                "type": "string",
                "description": "The cancel token returned by begin_learn_object.",
            },
        }, required=["token"]),
    ),
    ToolDefinition(
        "delete_learned_object",
        "Delete a previously learned object from memory so it is no longer "
        "recognized. Provide the object's id (from list_learned_objects).",
        _object_schema({
            "object_id": {
                "type": "string",
                "description": "The id of the learned object to delete.",
            },
        }, required=["object_id"]),
    ),
    ToolDefinition(
        "list_learned_objects",
        "List all objects Desk Buddy has learned, with their names, descriptions, "
        "last-seen times and sighting counts. Returns the count (e.g. 12/20).",
        _object_schema({}),
    ),
    ToolDefinition(
        "watch_objects_in_camera",
        "Keep watching the live camera view for a specific object and speak up "
        "when it appears. Runs continuously in the background until cancelled "
        "with cancel_operation. Returns immediately after starting the watch. "
        "Use this when you want Desk Buddy to alert you as soon as an object "
        "comes into view.",
        _object_schema({
            "object": {
                "type": "string",
                "description": "The object to watch for, e.g. phone, battery, plant, charger.",
            },
            "min_confidence": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 0.99,
                "description": "Optional minimum detection confidence (default from settings).",
            },
        }, required=["object"]),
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

    YOLO26n does not directly report occlusion, so we use box position as a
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

    def close_preview_window(self) -> dict:
        # No-op for headless mode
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
        detector = get_yolo_detector()
        return {
            "model": YOLO_DISPLAY_NAME,
            "model_loaded": detector.is_loaded,
            "inference_ms": round(detector.last_inference_ms, 1),
            "object_count": detector.last_detection_count,
            "fps": 0.0,
        }

    def run_detection(self, frame, threshold: Optional[float] = None) -> List[dict]:
        detections = get_yolo_detector().detect(frame, threshold=threshold)
        with self._lock:
            self._last_detections = detections
            self._last_detection_at = time.monotonic()
        return detections


class CameraToolExecutor:
    """Executes the camera tools for any tool-capable LLM provider."""

    def __init__(self, host=None):
        self.host = host or DefaultCameraHost()
        self._detector = get_yolo_detector()
        self._memory = get_object_memory()
        self._warned_unsupported = False
        # Cancellation support: one in-progress operation at a time.
        self._cancel_event = threading.Event()
        self._active_operation: Optional[str] = None
        # Last search target (normalized 0-1 box + label) for the GUI yellow
        # overlay. Cleared by clear_target().
        self._last_target_box: Optional[List[float]] = None
        self._last_target_label: Optional[str] = None
        self._target_lock = threading.Lock()
        # Conversation context: last object target for pronoun resolution.
        self._last_object_target: Optional[str] = None
        # Watch mode: continuous monitoring for an object to appear.
        self._watch_active: bool = False
        self._watch_thread: Optional[threading.Thread] = None
        self._watch_cancel_event = threading.Event()
        self._watch_target: Optional[str] = None
        self._watch_found_box: Optional[List[float]] = None
        self._watch_found_label: Optional[str] = None
        self._watch_found_event = threading.Event()
        self._watch_spoken: bool = False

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
            # Tools that need camera preview
            camera_tools_needing_preview = {
                "get_camera_snapshot", "find_objects_in_camera", "learn_object",
                "examine_camera_image", "get_camera_status", "open_camera",
                "begin_learn_object", "confirm_learn_object", "cancel_learn_object",
                "delete_learned_object", "list_learned_objects", "watch_objects_in_camera"
            }
            
            # Tools that should close window after answering (not watch mode)
            tools_that_close_after = {
                "get_camera_snapshot", "find_objects_in_camera", "learn_object",
                "examine_camera_image", "get_camera_status", "open_camera",
                "begin_learn_object", "confirm_learn_object", "cancel_learn_object",
                "delete_learned_object", "list_learned_objects"
            }
            
            # Auto-open compact camera window for camera queries
            if name in camera_tools_needing_preview:
                if hasattr(self.host, 'open_camera_compact'):
                    self.host.open_camera_compact(compact=True)
            
            # Execute the tool
            if name == "get_camera_snapshot":
                result = self._snapshot()
            elif name == "find_objects_in_camera":
                result = self._find_object(args or {})
            elif name == "learn_object":
                result = self._learn_object(args or {})
            elif name == "examine_camera_image":
                result = self._examine_image(args or {})
            elif name == "get_camera_status":
                result = self._status()
            elif name == "open_camera":
                result = self._open(compact=True)
            elif name == "close_camera":
                result = self._close()
            elif name == "cancel_operation":
                result = self._cancel_operation()
            elif name == "begin_learn_object":
                result = self._begin_learn_object(args or {})
            elif name == "confirm_learn_object":
                result = self._confirm_learn_object(args or {})
            elif name == "cancel_learn_object":
                result = self._cancel_learn_object(args or {})
            elif name == "delete_learned_object":
                result = self._delete_learned_object(args or {})
            elif name == "list_learned_objects":
                result = self._list_learned_objects()
            elif name == "watch_objects_in_camera":
                result = self._watch_object(args or {})
            else:
                return {"ok": False, "error": f"Unknown camera tool '{name}'."}
            
            # Close compact camera window after answering (except watch mode)
            if name in tools_that_close_after:
                if hasattr(self.host, 'close_preview_window'):
                    self.host.close_preview_window()
            
            return result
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
                "model": YOLO_DISPLAY_NAME,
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
            "model": stats.get("model", YOLO_DISPLAY_NAME),
            "model_loaded": model_loaded,
            "fps": stats.get("fps", 0.0),
            "inference_ms": stats.get("inference_ms", 0.0),
            "object_count": object_count,
            "detections": detections[:12],
            "message": (
                f"The camera is {state.get('state', 'unknown')}; "
                f"object detection is {'on' if detection_enabled else 'off'}; "
                f"{YOLO_DISPLAY_NAME} is "
                f"{'loaded' if model_loaded else 'unloaded'}."
            ),
            "personality": get_personality().status(),
            "object_memory_count": self._memory.count(),
            "watch_state": self.get_watch_state(),
        }

    # ------------------------------------------------------------ open/close
    def _open(self, compact: bool = False) -> dict:
        # If host supports compact mode, pass it
        if hasattr(self.host, 'open_camera_compact'):
            result = dict(self.host.open_camera_compact(compact) or {})
        else:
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
            "model": YOLO_DISPLAY_NAME,
            "inference_ms": round(inference_ms, 1),
            "scene": scene,
            "message": ", ".join(labels) if labels else "No objects detected",
        }

    # ------------------------------------------------------------ find object
    def _find_object(self, args: Dict[str, Any]) -> dict:
        request = str(args.get("object") or "").strip()
        if not request:
            return {"ok": False, "error": "No object was specified."}

        # Convert natural language into a clear object-search target:
        # correct typos ("battrey" -> "battery"), parse descriptions
        # ("the thing I charge my phone with" -> "phone charger"), and
        # resolve pronouns ("it", "that") from conversation context.
        context = {"last_object": self._last_object_target or ""}
        target = parse_object_request(request, context)
        if not target:
            return {
                "ok": False,
                "error": "I wasn't sure which object you meant. "
                         "Try naming it, e.g. 'find my battery'.",
            }

        # Vague attribute requests ("find something red") are not a single
        # object search; send them to the scene examiner instead.
        if is_vague_object(target):
            return {
                "ok": False,
                "error": (
                    "That sounds like an attribute question rather than one "
                    "object. Try 'what objects are on my desk?' or name a "
                    "specific object."
                ),
            }

        # Remember the target so pronouns work next turn.
        self._last_object_target = target
        args = dict(args)
        args["object"] = target

        # Only one search/track/learn at a time; reject if another is active.
        if self._active_operation and self._active_operation != "find":
            return {
                "ok": False,
                "error": f"A {self._active_operation} is already in progress. "
                         "Cancel it first, or use cancel_operation.",
            }
        self._active_operation = "find"
        self._cancel_event.clear()
        self.clear_target()

        try:
            return self._find_object_inner(args)
        finally:
            self._cancel_event.clear()
            self._active_operation = None

    def _find_object_inner(self, args: Dict[str, Any]) -> dict:
        request = str(args.get("object") or "").strip()
        track = bool(args.get("track", False))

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

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        # Collect fresh frames, stopping early once YOLO26n has found the
        # requested object, or when cancelled.
        frames: List[Any] = []
        last_frame = None
        last_scene: dict = {}
        for _ in range(attempts):
            if self._cancel_event.is_set():
                return {
                    "ok": True,
                    "found": False,
                    "cancelled": True,
                    "requested": request,
                    "label": request,
                    "error": "Search cancelled.",
                    "message": f"Search for '{request}' was cancelled.",
                    "attempts": len(frames),
                    "detections": [],
                    "visible_objects": [],
                    "scene": last_scene,
                    "sources": [],
                }
            frame = self._wait_for_frame(timeout=2.5)
            if frame is None:
                break
            last_frame = frame
            last_scene = _scene_quality(frame)
            frames.append(frame)
            try:
                probe = self._detector.detect(frame, threshold=threshold)
            except Exception:
                probe = []
            if any(
                _label_matches_request(
                    str(d.get("label") or ""), request
                )
                for d in probe
            ):
                break

        if not frames:
            return {
                "ok": True,
                "found": False,
                "requested": request,
                "label": request,
                "error": "The camera is not producing frames.",
                "message": "The camera is not producing frames yet.",
                "attempts": 0,
                "detections": [],
                "visible_objects": [],
                "scene": last_scene,
                "sources": [],
            }

        # Keep YOLO26n loaded for the whole search, then release so it
        # unloads unless continuous detection is using it.
        lease = None
        try:
            lease = get_model_manager().acquire(
                MODEL_YOLO26, f"search: {request}"
            )
        except Exception as exc:
            return {
                "ok": False,
                "found": False,
                "requested": request,
                "label": request,
                "error": f"Object detection is unavailable: {exc}",
                "message": (
                    "I couldn't load the object detector, so I can't search "
                    "the camera right now."
                ),
                "attempts": len(frames),
            }
        try:
            # Run YOLO26n on every collected frame and keep all matching
            # detections.
            all_detections: List[dict] = []
            for frame in frames:
                try:
                    dets = self._detector.detect(frame, threshold=threshold)
                except Exception:
                    dets = []
                matches = [
                    d for d in dets
                    if _label_matches_request(
                        str(d.get("label") or ""), request
                    )
                ]
                all_detections.extend(matches)
        finally:
            if lease is not None:
                lease.release()

        # Enrich matches with position, size, obstruction and clarity.
        scene = last_scene or _scene_quality(last_frame)
        enriched = [
            _enrich_detection(det, scene, all_detections)
            for det in all_detections
        ]
        # Recognize previously learned objects: a re-sighting updates last-seen
        # instead of duplicating, and unfamiliar objects are flagged so the
        # assistant can ask about them.
        if last_frame is not None:
            for det in enriched:
                box = det.get("box") or []
                crop = crop_detection(last_frame, box)
                if crop is not None:
                    mem, _score = self._memory.recognize(crop)
                    if mem is not None:
                        det["label"] = mem.name
                        det["familiar"] = True
                        det["memory_id"] = mem.id
                        det["sightings"] = mem.sightings
                    else:
                        det["familiar"] = False
        best = enriched[0] if enriched else None
        position = best["position"] if best else {
            "horizontal": "unknown", "vertical": "unknown",
            "description": "somewhere in the camera view",
            "relative_size": 0.0, "size": "unknown",
        }

        # Target box for the yellow overlay: the best match's box, if found.
        target_box = best.get("box") if best else None
        target_label = best.get("label") if best else None

        # Tracking: keep the yellow box on the object as it moves, refreshing
        # from fresh frames until cancelled or a short time limit passes.
        track_cancelled = False
        if track and best is not None:
            track_label = best.get("label")
            deadline = time.monotonic() + 15.0
            while not self._cancel_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.5)
                if self._cancel_event.is_set():
                    track_cancelled = True
                    break
                fresh = self._wait_for_frame(timeout=2.0)
                if fresh is None:
                    continue
                try:
                    probe = self._detector.detect(fresh, threshold=threshold)
                except Exception:
                    probe = []
                matches = [
                    d for d in probe
                    if _label_matches_request(str(d.get("label") or ""), request)
                ]
                if matches:
                    matches.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
                    best_det = matches[0]
                    with self._target_lock:
                        self._last_target_box = [
                            round(float(v), 4) for v in best_det.get("box") or []
                        ]
                        self._last_target_label = best_det.get("label") or track_label
                    last_frame = fresh
                    last_scene = _scene_quality(fresh)

        # Refresh the published target box with the latest tracked position.
        with self._target_lock:
            if self._last_target_box is not None:
                target_box = list(self._last_target_box)
            if self._last_target_label is not None:
                target_label = self._last_target_label

        found = best is not None
        message = self._find_object_message(
            request, best, scene
        )

        out = {
            "ok": True,
            "found": found,
            "cancelled": track_cancelled,
            "requested": request,
            "label": best.get("label") if best else request,
            "score": float(best.get("score") or 0.0) if best else None,
            "box": best.get("box") if best else None,
            "position": position,
            "count": len(enriched),
            "detections": enriched,
            "visible_objects": [
                str(d.get("label") or "object") for d in enriched
            ],
            "scene": scene,
            "sources": [YOLO_DISPLAY_NAME] if found else [],
            "attempts": len(frames),
            "message": message,
            "memory_count": self._memory.count(),
            "familiar_objects": [
                det["label"] for det in enriched if det.get("familiar")
            ],
            # Yellow target box (normalized 0-1) for the GUI overlay; only set
            # when a search found something. The GUI draws a yellow box around
            # this and clears it when the search ends.
            "target_box": target_box,
            "target_label": target_label,
            "tracking": track,
        }
        if best is not None:
            out["partially_obstructed"] = best["partially_obstructed"]
            out["clear_to_identify"] = best["clear_to_identify"]
            out["multiple_same_category"] = best["multiple_same_category"]
            out["same_category_count"] = best["same_category_count"]

        # Publish the target so the GUI can draw a yellow box while searching.
        with self._target_lock:
            self._last_target_box = target_box
            self._last_target_label = target_label

        return self._attach_frame(out, last_frame)

    def get_target_box(self) -> tuple[Optional[List[float]], Optional[str]]:
        """Return the last search target (box, label) for the GUI overlay."""
        with self._target_lock:
            return (
                list(self._last_target_box) if self._last_target_box else None,
                self._last_target_label,
            )

    def clear_target(self) -> None:
        """Clear the last search target (hide the yellow box)."""
        with self._target_lock:
            self._last_target_box = None
            self._last_target_label = None

    # ---------------------------------------------------------------- learn
    def _learn_object(self, args: Dict[str, Any]) -> dict:
        """Save a user-taught object to object memory."""
        name = str(args.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "No object name was provided."}
        description = str(args.get("description") or "").strip()

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        frame = self._wait_for_frame(timeout=4.0)
        if frame is None:
            return {
                "ok": False,
                "error": "The camera is not producing frames yet.",
                "message": "The camera is not producing frames yet.",
            }

        box = args.get("box")
        crop = crop_detection(frame, box) if box else frame
        if crop is None or crop.size == 0:
            return {
                "ok": False,
                "error": "Could not crop the object from the camera frame.",
                "message": "I couldn't crop that object from the camera view.",
            }

        try:
            obj = self._memory.learn(name, crop, description)
        except Exception as exc:
            logger.error("learn_object failed: %s", exc)
            return {"ok": False, "error": f"Could not save the object: {exc}"}

        return {
            "ok": True,
            "name": obj.name,
            "description": obj.description,
            "memory_id": obj.id,
            "count": self._memory.count(),
            "max": 20,
            "message": (
                f"Oh, it's a {obj.name}! I'll remember that. "
                f"I now know {self._memory.count()} object(s)."
            ),
        }

    # ---------------------------------------------------------------- cancel
    def _cancel_operation(self) -> dict:
        """Cancel the current in-progress camera operation."""
        was_active = bool(self._active_operation) or self._watch_active
        self._cancel_event.set()
        self._watch_cancel_event.set()
        self.clear_target()
        self._watch_found_event.clear()
        self._watch_spoken = False
        self._watch_found_box = None
        self._watch_found_label = None
        self._watch_active = False
        # Give the operation a moment to observe the cancel and stop.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and (
            self._active_operation is not None or self._watch_thread is not None
        ):
            time.sleep(0.05)
        self._active_operation = None
        self._cancel_event.clear()
        self._watch_cancel_event.clear()
        return {
            "ok": True,
            "cancelled": was_active,
            "message": (
                "Operation cancelled." if was_active else
                "Nothing was in progress."
            ),
        }

    # ---------------------------------------------------------------- watch
    def _watch_object(self, args: Dict[str, Any]) -> dict:
        """Start continuously watching for an object to appear in the camera."""
        request = str(args.get("object") or "").strip()
        if not request:
            return {"ok": False, "error": "No object was specified."}

        # Parse the natural language request into a clear target.
        context = {"last_object": self._last_object_target or ""}
        target = parse_object_request(request, context)
        if not target:
            return {
                "ok": False,
                "error": "I wasn't sure which object you meant. "
                         "Try naming it, e.g. 'watch for my battery'.",
            }

        # Only one operation at a time.
        if self._active_operation or self._watch_active:
            return {
                "ok": False,
                "error": (
                    f"A {self._active_operation or 'watch'} is already in "
                    "progress. Cancel it first, or use cancel_operation."
                ),
            }

        threshold = None
        if args.get("min_confidence") is not None:
            try:
                threshold = max(0.05, min(0.99, float(args["min_confidence"])))
            except (TypeError, ValueError):
                threshold = None

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()
        if not state.get("running"):
            return {
                "ok": False,
                "error": "The camera is not running.",
                "message": "The camera is not running yet.",
            }

        self._watch_active = True
        self._watch_cancel_event.clear()
        self._watch_target = target
        self._watch_found_box = None
        self._watch_found_label = None
        self._watch_found_event.clear()
        self._watch_spoken = False

        self._watch_thread = threading.Thread(
            target=self._watch_loop,
            args=(target, threshold),
            name="gui-watch-object",
            daemon=True,
        )
        self._watch_thread.start()

        return {
            "ok": True,
            "watching": True,
            "target": target,
            "message": (
                f"I'm watching for your {target}. I'll let you know as soon "
                f"I see it."
            ),
        }

    def _watch_loop(self, target: str, threshold: Optional[float]) -> None:
        """Continuously scan frames for the target object.

        Runs on a background thread. When the object is detected, publishes
        the target box and sets the found event so the GUI can speak.
        Stops when cancelled or when the camera stops producing frames.
        """
        try:
            while not self._watch_cancel_event.is_set():
                frame = self._wait_for_frame(timeout=2.0)
                if frame is None:
                    continue
                try:
                    dets = self._detector.detect(frame, threshold=threshold)
                except Exception:
                    dets = []
                matches = [
                    d for d in dets
                    if _label_matches_request(
                        str(d.get("label") or ""), target
                    )
                ]
                if matches:
                    matches.sort(
                        key=lambda d: float(d.get("score") or 0.0),
                        reverse=True,
                    )
                    best = matches[0]
                    box = best.get("box") or []
                    label = best.get("label") or target
                    with self._target_lock:
                        self._last_target_box = [
                            round(float(v), 4) for v in box
                        ]
                        self._last_target_label = label
                    self._watch_found_box = list(box)
                    self._watch_found_label = label
                    self._watch_found_event.set()
                    # Object found - stop watching (user can re-watch if needed).
                    self._watch_active = False
                    return
                time.sleep(0.3)  # Don't hammer the camera.
        except Exception as exc:  # never crash the watch thread
            logger.error("Watch loop failed: %s", exc)
        finally:
            self._watch_active = False
            self._watch_thread = None

    def get_watch_state(self) -> dict:
        """Return current watch state for the GUI.

        Includes whether a watch is active, the target object, and whether
        the object has been found (with box + label).  Consumes the found
        event so it's only reported once.
        """
        found = False
        box = None
        label = None
        if self._watch_found_event.is_set():
            found = True
            self._watch_found_event.clear()
            with self._target_lock:
                box = (
                    list(self._last_target_box)
                    if self._last_target_box else None
                )
                label = self._last_target_label
            self._watch_found_box = box
            self._watch_found_label = label
        return {
            "active": self._watch_active,
            "target": self._watch_target,
            "found": found,
            "box": box,
            "label": label,
        }

    def clear_watch(self) -> None:
        """Stop watching and clear the target box."""
        self._watch_cancel_event.set()
        self._watch_active = False
        self._watch_found_event.clear()
        self._watch_spoken = False
        self._watch_found_box = None
        self._watch_found_label = None
        self.clear_target()
        self._watch_thread = None

    # ---------------------------------------------------------------- staged learn
    def _begin_learn_object(self, args: Dict[str, Any]) -> dict:
        """Stage an object learn without saving; returns a cancel token."""
        if self._active_operation:
            return {
                "ok": False,
                "error": f"A {self._active_operation} is already in progress. "
                         "Cancel it first.",
            }
        name = str(args.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "No object name was provided."}
        description = str(args.get("description") or "").strip()

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        frame = self._wait_for_frame(timeout=4.0)
        if frame is None:
            return {
                "ok": False,
                "error": "The camera is not producing frames yet.",
                "message": "The camera is not producing frames yet.",
            }

        box = args.get("box")
        crop = crop_detection(frame, box) if box else frame
        if crop is None or crop.size == 0:
            return {
                "ok": False,
                "error": "Could not crop the object from the camera frame.",
                "message": "I couldn't crop that object from the camera view.",
            }

        self._active_operation = "learn"
        self._cancel_event.clear()
        try:
            token = self._memory.begin_learn(name, crop, description)
        except Exception as exc:
            self._active_operation = None
            logger.error("begin_learn_object failed: %s", exc)
            return {"ok": False, "error": f"Could not stage the object: {exc}"}

        return {
            "ok": True,
            "name": name,
            "description": description,
            "token": token,
            "count": self._memory.count(),
            "max": 20,
            "message": (
                f"I've staged '{name}' to be remembered. Confirm to save it, "
                f"or cancel to discard. Memory: {self._memory.count()}/20."
            ),
        }

    def _confirm_learn_object(self, args: Dict[str, Any]) -> dict:
        """Save a previously staged object to memory."""
        token = str(args.get("token") or "").strip()
        if not token:
            return {"ok": False, "error": "No learn token was provided."}

        try:
            saved = self._memory.confirm_learn(token)
        except Exception as exc:
            logger.error("confirm_learn_object failed: %s", exc)
            return {"ok": False, "error": f"Could not save the object: {exc}"}
        finally:
            if self._active_operation == "learn":
                self._active_operation = None
                self._cancel_event.clear()

        if saved is None:
            return {
                "ok": False,
                "error": "No staged learn found for that token (it may have "
                         "expired or already been confirmed/cancelled).",
            }

        return {
            "ok": True,
            "name": saved["name"],
            "description": saved["description"],
            "memory_id": saved["id"],
            "count": saved["count"],
            "max": saved["max"],
            "refreshed": saved.get("refreshed", False),
            "message": (
                f"Oh, it's a {saved['name']}! I'll remember that. "
                f"I now know {saved['count']}/{saved['max']} object(s)."
                if not saved.get("refreshed") else
                f"I've refreshed my memory of {saved['name']}. "
                f"I know {saved['count']}/{saved['max']} object(s)."
            ),
        }

    def _cancel_learn_object(self, args: Dict[str, Any]) -> dict:
        """Cancel a staged object learn before it is saved."""
        token = str(args.get("token") or "").strip()
        if not token:
            return {"ok": False, "error": "No learn token was provided."}

        cancelled = self._memory.cancel_learn(token)
        if self._active_operation == "learn":
            self._active_operation = None
            self._cancel_event.clear()

        return {
            "ok": True,
            "cancelled": cancelled,
            "message": (
                "Learn cancelled. Nothing was saved."
                if cancelled else
                "No staged learn to cancel."
            ),
        }

    # ---------------------------------------------------------------- delete / list
    def _delete_learned_object(self, args: Dict[str, Any]) -> dict:
        object_id = str(args.get("object_id") or "").strip()
        if not object_id:
            return {"ok": False, "error": "No object id was provided."}

        try:
            deleted = self._memory.delete_memory(object_id)
        except Exception as exc:
            logger.error("delete_learned_object failed: %s", exc)
            return {"ok": False, "error": f"Could not delete the object: {exc}"}

        if not deleted:
            return {"ok": False, "error": "No learned object with that id."}

        return {
            "ok": True,
            "count": self._memory.count(),
            "max": 20,
            "message": f"Deleted the object. Memory: {self._memory.count()}/20.",
        }

    def _list_learned_objects(self) -> dict:
        try:
            items = self._memory.list_memories()
        except Exception as exc:
            logger.error("list_learned_objects failed: %s", exc)
            return {"ok": False, "error": f"Could not list objects: {exc}"}

        return {
            "ok": True,
            "count": self._memory.count(),
            "max": MAX_OBJECTS,
            "objects": items,
            "message": (
                f"{self._memory.count()}/{MAX_OBJECTS} objects remembered."
            ),
        }

    @staticmethod
    def _find_object_message(request: str,
                             best: Optional[dict], scene: dict) -> str:
        """Plain-language result: conversational format."""
        if not best:
            msg = f"I can't see your {request} right now."
            if scene.get("detail"):
                msg += f" The view is {scene['detail']}."
            else:
                msg += " Try moving it closer or improving the lighting."
            return msg

        label = str(best.get("label") or "object")
        score = float(best.get("score") or 0.0)
        percent = int(round(score * 100))
        confident_at = float(config.get("vision", "confident_threshold", 0.45))
        position = best.get("position") or {}
        
        if score >= confident_at:
            # Confident detection - use "I found your..." format
            message = f"I found your {label}"
            if position.get('description'):
                message += f" {position['description']}"
            message += f" ({percent}%)"
        else:
            # Uncertain detection - use "might see" format
            message = f"I might see your {label}"
            if position.get('description'):
                message += f" {position['description']}"
            message += f" ({percent}%) but I can't be sure."

        count = int(best.get("same_category_count") or 1)
        if count > 1:
            message += f" ({count} total)"
        
        # Add scene quality warning if applicable
        if scene.get("detail"):
            message += f" Note: the view is {scene['detail']}."
        
        return message

    # ---------------------------------------------------------- examine image
    def _examine_image(self, args: Dict[str, Any]) -> dict:
        """Answer a scene/attribute question about the current camera view."""
        question = str(args.get("question") or "").strip()
        if not question:
            return {"ok": False, "error": "No question was specified."}

        state = self._camera_state()
        if not state.get("running"):
            opened = self._open()
            state = opened.get("camera") or self._camera_state()

        frame = self._wait_for_frame(timeout=4.0)
        if frame is None:
            return {
                "ok": False,
                "error": "The camera is not producing frames yet.",
                "camera": state,
            }

        scene = _scene_quality(frame)
        image_b64 = self._encode_frame(frame)
        detections, _ = self._detections_for_frame(frame)
        enriched = [_enrich_detection(det, scene, detections) for det in detections]
        labels: List[str] = []
        for det in enriched:
            label = det.get("label")
            if label and label not in labels:
                labels.append(label)

        vlm_model = str(config.get("vision", "vlm_model", "") or "").strip()
        try:
            timeout = max(5.0, float(config.get("vision", "vlm_timeout_sec", 90)))
        except (TypeError, ValueError):
            timeout = 90.0

        answer = None
        if vlm_model and image_b64:
            answer = self._ask_vision_model(vlm_model, question, image_b64, timeout)

        if answer:
            return {
                "ok": True,
                "question": question,
                "method": "vision-language-model",
                "model": vlm_model,
                "answer": answer,
                "message": answer,
                "detections": enriched,
                "object_count": len(enriched),
                "labels": labels,
                "scene": scene,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "image_mime": "image/jpeg",
                "_image_base64": image_b64,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
            }

        # VLM unavailable: describe what the object detectors found, honestly.
        if labels:
            counts: Dict[str, int] = {}
            for det in enriched:
                label = det.get("label")
                counts[label] = counts.get(label, 0) + 1
            parts = [
                f"{n} {label}" if n > 1 else label
                for label, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            message = (
                "I can't examine the image with a vision model "
                f"({vlm_model or 'none configured'}); based on object detection "
                f"I can see: {', '.join(parts[:6])}."
            )
            if len(parts) > 6:
                message += f" and {len(parts) - 6} more."
            if not scene.get("usable") and scene.get("detail"):
                message += f" The view is {scene['detail']}, so this may be unreliable."
        else:
            message = (
                "I can't examine the image with a vision model, and object "
                "detection didn't find anything clearly identifiable."
            )
            if not scene.get("usable") and scene.get("detail"):
                message += f" The view is {scene['detail']}."
        return {
            "ok": True,
            "question": question,
            "method": "object-detection-fallback",
            "model": YOLO_DISPLAY_NAME,
            "answer": message,
            "message": message,
            "detections": enriched,
            "object_count": len(enriched),
            "labels": labels,
            "scene": scene,
            "vision_model_unavailable": True,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "image_mime": "image/jpeg",
            "_image_base64": image_b64,
            "captured_at": datetime.now().isoformat(timespec="seconds"),
        }

    def _ask_vision_model(self, model: str, question: str,
                          image_b64: str, timeout: float) -> Optional[str]:
        """Ask an Ollama vision-language model about the camera frame.

        Returns the answer text, or None when Ollama or the model is not
        reachable.  Never raises: the caller falls back to detection.
        """
        import json
        import urllib.error
        import urllib.request

        host = str(config.get("llm", "ollama_host", "http://localhost:11434")).rstrip("/")
        prompt = (
            "You are Desk Buddy's visual assistant. Answer the question about "
            "the attached camera image directly and honestly. Say what you can "
            "see and where it is (left, center, right, approximate distance), "
            "and say when you are unsure. Do not guess a species, exact model "
            "number or anything you cannot see. Keep the answer short."
            f"\n\nQuestion: {question}"
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
            "stream": False,
        }
        try:
            req = urllib.request.Request(
                f"{host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = json.loads(response.read() or b"{}")
            answer = str((data.get("message") or {}).get("content") or "").strip()
            return answer or None
        except Exception as exc:
            logger.warning("Vision-language model %s failed: %s", model, exc)
            return None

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
