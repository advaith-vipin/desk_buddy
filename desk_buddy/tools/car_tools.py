"""Car control tools for the LLM.

The LLM gets tools to control the Arduino car:
* ``car_move`` - Move the car in a direction (forward, backward, left, right)
* ``car_stop`` - Stop the car immediately (highest priority)
* ``car_resume`` - Resume movement after user stop (continues if face detected)
* ``car_set_speed`` - Set the car speed (0-250)
* ``car_timed_move`` - Move for a specific duration
* ``car_autonomous`` - Start/stop autonomous wall-avoidance mode (move forward forever, avoid walls)
* ``car_status`` - Get car connection and movement status
* ``car_raw_command`` - Send any raw Arduino command directly (full control)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from desk_buddy.photos.tools import ToolDefinition
from desk_buddy.car.controller import get_car_controller
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


def _object_schema(
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


CAR_TOOL_DEFINITIONS: List[ToolDefinition] = [
    ToolDefinition(
        "car_move",
        "Move the car in a direction. The car will continue moving until stopped or a wall is detected. "
        "Use car_stop to stop immediately. Use car_resume to resume after a user stop.",
        _object_schema({
            "direction": {
                "type": "string",
                "enum": ["forward", "backward", "left", "right"],
                "description": "Direction to move the car",
            },
        }, required=["direction"]),
    ),
    ToolDefinition(
        "car_stop",
        "Stop the car immediately. This is the highest priority safety command. "
        "Stops autonomous mode if running.",
        _object_schema({}),
    ),
    ToolDefinition(
        "car_set_speed",
        "Set the car speed (0-250). Lower values are slower, higher values are faster. "
        "Default is 250. Changes take effect on the next movement command.",
        _object_schema({
            "speed": {
                "type": "integer",
                "minimum": 0,
                "maximum": 250,
                "description": "Speed value (0-250)",
            },
        }, required=["speed"]),
    ),
    ToolDefinition(
        "car_timed_move",
        "Move the car in a direction for a specific duration (milliseconds). "
        "The car will automatically stop after the duration. Maximum 10000ms (10 seconds).",
        _object_schema({
            "direction": {
                "type": "string",
                "enum": ["forward", "backward", "left", "right"],
                "description": "Direction to move the car",
            },
            "duration_ms": {
                "type": "integer",
                "minimum": 100,
                "maximum": 10000,
                "description": "Duration in milliseconds (100-10000)",
            },
        }, required=["direction", "duration_ms"]),
    ),
    ToolDefinition(
        "car_autonomous",
        "Start or stop autonomous wall-avoidance mode. In this mode, the car moves forward continuously "
        "and automatically avoids walls using IR sensors (backs up and turns when a wall is detected). "
        "Use 'start' to begin, 'stop' to end autonomous mode.",
        _object_schema({
            "action": {
                "type": "string",
                "enum": ["start", "stop"],
                "description": "Start or stop autonomous mode",
            },
        }, required=["action"]),
    ),
    ToolDefinition(
        "car_status",
        "Get the current car status: connection state, speed, movement state, face detection, user stop state, and port.",
        _object_schema({}),
    ),
    ToolDefinition(
        "car_raw_command",
        "Send any raw Arduino command directly for full low-level control. "
        "Valid commands: FORWARD, BACKWARD, LEFT, RIGHT, STOP, + (speed up), - (speed down), "
        "SPEED:<0-250>, TIMED:<command>,<ms>, STATUS, SENSORS/IR (read IR sensors). "
        "Use this for complex sequences or direct control not covered by other tools.",
        _object_schema({
            "command": {
                "type": "string",
                "description": "Raw Arduino command (e.g., 'FORWARD', 'SPEED:200', 'TIMED:F,1000', 'SENSORS')",
            },
        }, required=["command"]),
    ),
]

_TOOL_BY_NAME = {definition.name: definition for definition in CAR_TOOL_DEFINITIONS}


class CarToolExecutor:
    """Executes car control tools for the LLM."""

    def __init__(self):
        self._controller = get_car_controller()

    def handles(self, name: str) -> bool:
        return name in _TOOL_BY_NAME

    def tool_definitions(self) -> List[dict]:
        return [definition.to_openai() for definition in CAR_TOOL_DEFINITIONS]

    def execute(
        self,
        name: str,
        args: Dict[str, Any],
        user_message: str = "",
        call_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            if name == "car_move":
                return self._move(args)
            elif name == "car_stop":
                return self._stop()
            elif name == "car_set_speed":
                return self._set_speed(args)
            elif name == "car_timed_move":
                return self._timed_move(args)
            elif name == "car_autonomous":
                return self._autonomous(args)
            elif name == "car_status":
                return self._status()
            elif name == "car_raw_command":
                return self._raw_command(args)
            else:
                return {"ok": False, "error": f"Unknown car tool '{name}'."}
        except Exception as exc:
            logger.error("Car tool %s failed: %s", name, exc)
            return {"ok": False, "error": f"Car tool failed: {exc}"}

    def _move(self, args: Dict[str, Any]) -> dict:
        direction = str(args.get("direction") or "").strip().lower()
        if not direction:
            return {"ok": False, "error": "No direction specified."}

        valid_directions = {"forward", "backward", "left", "right"}
        if direction not in valid_directions:
            return {"ok": False, "error": f"Invalid direction '{direction}'. Valid: {', '.join(valid_directions)}. Use car_raw_command for diagonal movements."}

        result = self._controller.send_command(direction, {}, priority=10)
        return result

    def _stop(self) -> dict:
        """Stop command has highest priority. Stops autonomous mode and car."""
        result = self._controller.send_command("stop", {}, priority=100)
        return result

    def _set_speed(self, args: Dict[str, Any]) -> dict:
        try:
            speed = int(args.get("speed", 250))
        except (TypeError, ValueError):
            return {"ok": False, "error": "Speed must be an integer."}

        if speed < 0 or speed > 250:
            return {"ok": False, "error": "Speed must be between 0 and 250."}

        result = self._controller.send_command("set_speed", {"speed": speed}, priority=20)
        return result

    def _timed_move(self, args: Dict[str, Any]) -> dict:
        direction = str(args.get("direction") or "").strip().lower()
        try:
            duration = int(args.get("duration_ms", 1000))
        except (TypeError, ValueError):
            return {"ok": False, "error": "Duration must be an integer."}

        valid_directions = {"forward", "backward", "left", "right"}
        if direction not in valid_directions:
            return {"ok": False, "error": f"Invalid direction '{direction}'. Valid: {', '.join(valid_directions)}."}

        if duration < 100 or duration > 10000:
            return {"ok": False, "error": "Duration must be between 100 and 10000 ms."}

        result = self._controller.send_command("timed_move", {"command": direction, "duration_ms": duration}, priority=15)
        return result

    def _autonomous(self, args: Dict[str, Any]) -> dict:
        """Start or stop autonomous wall-avoidance mode."""
        action = str(args.get("action") or "").strip().lower()
        if action not in ("start", "stop"):
            return {"ok": False, "error": "Action must be 'start' or 'stop'."}

        if action == "start":
            result = self._controller.send_command("raw", {"command": "AUTONOMOUS"}, priority=10)
        else:
            result = self._controller.send_command("stop", {}, priority=100)
        return result

    def _status(self) -> dict:
        result = self._controller.send_command("status", {})
        state = self._controller.get_state()
        return {
            "ok": True,
            "connected": state.connected,
            "port": state.port,
            "speed": state.speed,
            "moving": state.moving,
            "last_command": state.last_command,
            "face_detected": state.face_detected,
            "message": f"Car is {'connected' if state.connected else 'disconnected'} on {state.port or 'unknown port'}. Speed: {state.speed}. Moving: {state.moving}. Face detected: {state.face_detected}.",
        }

    def _raw_command(self, args: Dict[str, Any]) -> dict:
        """Send a raw Arduino command directly."""
        command = str(args.get("command") or "").strip().upper()
        if not command:
            return {"ok": False, "error": "No command specified."}

        valid_commands = {
            "FORWARD", "BACKWARD", "LEFT", "RIGHT",
            "STOP", "+", "-", "STATUS", "SENSORS", "IR"
        }
        
        is_known = command in valid_commands
        is_speed = command.startswith("SPEED:")
        is_timed = command.startswith("TIMED:")
        
        if not (is_known or is_speed or is_timed):
            return {"ok": False, "error": f"Unknown command: {command}. Valid: {', '.join(sorted(valid_commands))}, SPEED:<0-250>, TIMED:<cmd>,<ms>"}

        result = self._controller.send_command("raw", {"command": command}, priority=10)
        return result


def get_car_tools() -> Optional[CarToolExecutor]:
    """Best-effort factory used by DeskBuddy; never raises."""
    try:
        return CarToolExecutor()
    except Exception as exc:
        logger.warning("Car tools are unavailable: %s", exc)
        return None