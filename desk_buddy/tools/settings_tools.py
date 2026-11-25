"""Settings tools for runtime configuration changes via LLM."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from desk_buddy.tools.runner import ToolDefinition
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


class SettingsToolExecutor:
    """Executes settings management tools for the LLM."""

    def __init__(self):
        pass

    def handles(self, name: str) -> bool:
        return name in _SETTINGS_TOOL_BY_NAME

    def tool_definitions(self) -> List[dict]:
        return [definition.to_openai() for definition in SETTINGS_TOOL_DEFINITIONS]

    def execute(self, name: str, args: Dict[str, Any]) -> dict:
        handler = _SETTINGS_TOOL_BY_NAME.get(name)
        if handler is None:
            return {"ok": False, "error": f"Unknown settings tool: {name}"}
        try:
            return handler(self, args)
        except Exception as exc:
            logger.error(f"Settings tool {name} failed: {exc}")
            return {"ok": False, "error": str(exc)}


def _save_config() -> bool:
    """Save current config to disk."""
    try:
        return config.save()
    except Exception as exc:
        logger.error(f"Failed to save config: {exc}")
        return False


def _get_camera_service():
    from desk_buddy.camera_service import camera_service
    return camera_service()


# --- Tool implementations ---

def _toggle_camera_preview(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Show or hide the camera preview window."""
    show = args.get("show")
    if show is None:
        # Toggle current state
        current = config.get("gui", "show_camera_window", False)
        show = not current
    
    config.set("gui", "show_camera_window", bool(show))
    if _save_config():
        msg = f"Camera preview {'enabled' if show else 'disabled'}. "
        if show:
            msg += "Opening camera window..."
            # Trigger camera window open if in GUI mode
            try:
                from desk_buddy.desk_buddy_gui import get_gui
                gui = get_gui()
                if gui:
                    gui._ui_call(gui._open_camera_window)
            except Exception:
                pass
        else:
            msg += "Camera still runs in background for detection."
        return {"ok": True, "show_camera_window": show, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _toggle_detection(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Enable or disable continuous object detection."""
    enabled = args.get("enabled")
    if enabled is None:
        current = config.get("vision", "detection_enabled", True)
        enabled = not current
    
    config.set("vision", "detection_enabled", bool(enabled))
    if _save_config():
        msg = f"Object detection {'enabled' if enabled else 'disabled'}."
        if enabled:
            msg += " Continuous detection will start on next camera frame."
            # Restart continuous detection if buddy is running
            try:
                from desk_buddy.main import get_buddy
                buddy = get_buddy()
                if buddy and buddy._running:
                    buddy._start_continuous_detection()
            except Exception:
                pass
        else:
            msg += " Camera still runs but won't analyze frames."
        return {"ok": True, "detection_enabled": enabled, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _toggle_face_recognition(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Enable or disable face recognition."""
    enabled = args.get("enabled")
    if enabled is None:
        current = config.get("face_recognition", "enabled", True)
        enabled = not current
    
    config.set("face_recognition", "enabled", bool(enabled))
    if _save_config():
        msg = f"Face recognition {'enabled' if enabled else 'disabled'}."
        return {"ok": True, "face_recognition_enabled": enabled, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _set_detection_interval(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Set the detection interval in seconds."""
    interval = args.get("interval")
    if interval is None:
        return {"ok": False, "error": "interval parameter required"}
    
    try:
        interval = float(interval)
        if interval < 0.1:
            interval = 0.1
        if interval > 10.0:
            interval = 10.0
    except (ValueError, TypeError):
        return {"ok": False, "error": "interval must be a number"}
    
    config.set("vision", "detection_interval_sec", interval)
    if _save_config():
        msg = f"Detection interval set to {interval:.1f}s."
        return {"ok": True, "detection_interval_sec": interval, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _set_detection_confidence(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Set the detection confidence threshold."""
    threshold = args.get("threshold")
    if threshold is None:
        return {"ok": False, "error": "threshold parameter required"}
    
    try:
        threshold = float(threshold)
        if threshold < 0.1:
            threshold = 0.1
        if threshold > 0.9:
            threshold = 0.9
    except (ValueError, TypeError):
        return {"ok": False, "error": "threshold must be a number between 0.1 and 0.9"}
    
    config.set("vision", "yolo_score_threshold", threshold)
    if _save_config():
        msg = f"Detection confidence threshold set to {threshold:.2f}."
        return {"ok": True, "yolo_score_threshold": threshold, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _set_max_detections(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Set the maximum number of objects to detect."""
    max_results = args.get("max_results")
    if max_results is None:
        return {"ok": False, "error": "max_results parameter required"}
    
    try:
        max_results = int(max_results)
        if max_results < 1:
            max_results = 1
        if max_results > 30:
            max_results = 30
    except (ValueError, TypeError):
        return {"ok": False, "error": "max_results must be an integer"}
    
    config.set("vision", "max_results", max_results)
    if _save_config():
        msg = f"Maximum detections set to {max_results}."
        return {"ok": True, "max_results": max_results, "message": msg}
    return {"ok": False, "error": "Failed to save config"}


def _get_current_settings(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Get current settings summary."""
    settings = {
        "camera_preview": config.get("gui", "show_camera_window", False),
        "auto_open_camera": config.get("advanced", "auto_open_camera", True),
        "detection_enabled": config.get("vision", "detection_enabled", True),
        "detection_interval_sec": config.get("vision", "detection_interval_sec", 0.3),
        "detection_confidence": config.get("vision", "yolo_score_threshold", 0.25),
        "max_detections": config.get("vision", "max_results", 15),
        "face_recognition": config.get("face_recognition", "enabled", True),
        "personality_proactive": config.get("personality", "proactive", True),
        "personality_ask_unknown": config.get("personality", "ask_about_unknown", False),
        "tts_enabled": config.get("audio", "tts_enabled", True),
        "stt_model": config.get("stt", "model_size", "tiny"),
        "llm_model": config.get("llm", "ollama_model", "qwen3.5:4b"),
    }
    return {"ok": True, "settings": settings, "message": "Current settings retrieved"}


def _reset_settings(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Reset settings to defaults."""
    defaults = {
        "gui": {"show_camera_window": False, "auto_open_camera": False},
        "vision": {
            "detection_enabled": True,
            "detection_interval_sec": 0.3,
            "yolo_score_threshold": 0.25,
            "confident_threshold": 0.35,
            "max_results": 15,
            "min_box_area": 0.002,
            "min_box_side": 0.02,
            "min_scene_brightness": 25,
            "min_scene_sharpness": 15,
        },
        "face_recognition": {"enabled": True, "threshold": 0.25},
        "personality": {"enabled": True, "proactive": True, "ask_about_unknown": False, "cooldown_sec": 45, "silence": False, "max_remark_len": 60},
        "audio": {"tts_enabled": True},
        "stt": {"model_size": "tiny"},
        "llm": {"ollama_model": "qwen3.5:4b"},
    }
    for section, values in defaults.items():
        for key, value in values.items():
            config.set(section, key, value)
    if _save_config():
        return {"ok": True, "message": "Settings reset to defaults"}
    return {"ok": False, "error": "Failed to save config"}


def _restart_camera(executor: SettingsToolExecutor, args: Dict[str, Any]) -> dict:
    """Restart the camera service."""
    svc = _get_camera_service()
    svc.stop()
    import time
    time.sleep(0.5)
    started = svc.start()
    return {"ok": started, "message": "Camera restarted" if started else "Camera restart failed"}


# --- Tool definitions ---

SETTINGS_TOOL_DEFINITIONS: List[ToolDefinition] = [
    ToolDefinition(
        name="toggle_camera_preview",
        description="Show or hide the camera preview window. Camera still runs in background for detection.",
        parameters={
            "type": "object",
            "properties": {
                "show": {"type": "boolean", "description": "True to show, false to hide. Omit to toggle."}
            },
            "required": [],
        },
        handler=_toggle_camera_preview,
    ),
    ToolDefinition(
        name="toggle_detection",
        description="Enable or disable continuous object detection.",
        parameters={
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "True to enable, false to disable. Omit to toggle."}
            },
            "required": [],
        },
        handler=_toggle_detection,
    ),
    ToolDefinition(
        name="toggle_face_recognition",
        description="Enable or disable face recognition (Aadi/Aami detection).",
        parameters={
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "True to enable, false to disable. Omit to toggle."}
            },
            "required": [],
        },
        handler=_toggle_face_recognition,
    ),
    ToolDefinition(
        name="set_detection_interval",
        description="Set how often to run object detection (seconds). Lower = faster but more CPU.",
        parameters={
            "type": "object",
            "properties": {
                "interval": {"type": "number", "description": "Interval in seconds (0.1 to 10.0)"}
            },
            "required": ["interval"],
        },
        handler=_set_detection_interval,
    ),
    ToolDefinition(
        name="set_detection_confidence",
        description="Set the confidence threshold for object detection. Lower = more detections but more false positives.",
        parameters={
            "type": "object",
            "properties": {
                "threshold": {"type": "number", "description": "Confidence threshold (0.1 to 0.9)"}
            },
            "required": ["threshold"],
        },
        handler=_set_detection_confidence,
    ),
    ToolDefinition(
        name="set_max_detections",
        description="Set maximum number of objects to detect per frame.",
        parameters={
            "type": "object",
            "properties": {
                "max_results": {"type": "integer", "description": "Max objects to detect (1 to 30)"}
            },
            "required": ["max_results"],
        },
        handler=_set_max_detections,
    ),
    ToolDefinition(
        name="get_settings",
        description="Get current settings summary.",
        parameters={"type": "object", "properties": {}},
        handler=_get_current_settings,
    ),
    ToolDefinition(
        name="reset_settings",
        description="Reset all settings to defaults.",
        parameters={"type": "object", "properties": {}},
        handler=_reset_settings,
    ),
    ToolDefinition(
        name="restart_camera",
        description="Restart the camera service (useful if camera gets stuck).",
        parameters={"type": "object", "properties": {}},
        handler=_restart_camera,
    ),
]

_SETTINGS_TOOL_BY_NAME = {definition.name: definition.handler for definition in SETTINGS_TOOL_DEFINITIONS}