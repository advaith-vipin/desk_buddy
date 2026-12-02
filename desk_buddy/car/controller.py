"""Arduino car controller with serial communication, safety features, and reconnection."""

from __future__ import annotations

import glob
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import serial
from serial.tools import list_ports

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


@dataclass
class CarState:
    """Current state of the car."""
    connected: bool = False
    port: Optional[str] = None
    speed: int = 250
    moving: bool = False
    last_command: Optional[str] = None
    last_command_time: float = 0.0
    error: Optional[str] = None


@dataclass
class Command:
    """A queued command for the car."""
    name: str
    args: Dict[str, Any]
    priority: int = 0  # Higher = more urgent (stop = 100)
    timestamp: float = field(default_factory=time.monotonic)
    future: Optional[threading.Event] = None
    result: Optional[Dict[str, Any]] = None


class ArduinoCarController:
    """Controls the Arduino car via serial with safety features."""

    # Command timeout (ms) - matches Arduino COMMAND_TIMEOUT
    COMMAND_TIMEOUT_MS = 2000
    # Reconnection interval (seconds)
    RECONNECT_INTERVAL = 5.0
    # Serial read timeout
    SERIAL_TIMEOUT = 1.0

    # Valid movement commands
    MOVEMENT_COMMANDS = {
        "forward", "backward", "left", "right",
        "forward_left", "forward_right", "backward_left", "backward_right",
        "stop"
    }

    def __init__(self):
        self._lock = threading.RLock()
        self._serial_lock = threading.Lock()  # Separate lock for serial I/O
        self._state = CarState()
        self._serial: Optional[serial.Serial] = None
        self._command_queue: queue.PriorityQueue[tuple[int, float, Command]] = queue.PriorityQueue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._reconnect_thread: Optional[threading.Thread] = None
        self._last_movement_start: float = 0.0
        self._current_movement: Optional[str] = None
        self._callbacks: List[callable] = []

    def add_state_callback(self, callback: callable) -> None:
        """Add a callback for state changes."""
        with self._lock:
            self._callbacks.append(callback)

    def _notify_state_change(self) -> None:
        """Notify all callbacks of state change."""
        for callback in self._callbacks:
            try:
                callback(self.get_state())
            except Exception:
                pass

    def get_state(self) -> CarState:
        """Get a copy of the current car state."""
        with self._lock:
            return CarState(
                connected=self._state.connected,
                port=self._state.port,
                speed=self._state.speed,
                moving=self._state.moving,
                last_command=self._state.last_command,
                last_command_time=self._state.last_command_time,
                error=self._state.error,
            )

    def _set_connected(self, connected: bool, port: Optional[str] = None, error: Optional[str] = None) -> None:
        """Update connection state."""
        with self._lock:
            self._state.connected = connected
            if port:
                self._state.port = port
            self._state.error = error
        self._notify_state_change()

    def _set_moving(self, moving: bool, command: Optional[str] = None) -> None:
        """Update movement state."""
        with self._lock:
            self._state.moving = moving
            if command:
                self._state.last_command = command
                self._state.last_command_time = time.monotonic()
        self._notify_state_change()

    def _set_speed(self, speed: int) -> None:
        """Update speed."""
        with self._lock:
            self._state.speed = max(0, min(250, speed))
        self._notify_state_change()

    def start(self) -> bool:
        """Start the controller and connect to Arduino."""
        if self._worker_thread and self._worker_thread.is_alive():
            return True

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="car-worker", daemon=True)
        self._worker_thread.start()

        self._reconnect_thread = threading.Thread(target=self._reconnect_loop, name="car-reconnect", daemon=True)
        self._reconnect_thread.start()

        return True

    def stop(self) -> None:
        """Stop the controller and disconnect."""
        self._stop_event.set()

        # Send stop command immediately
        self.send_command("stop", {}, priority=100)

        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
        if self._reconnect_thread:
            self._reconnect_thread.join(timeout=2.0)

        self._close_serial()
        self._set_connected(False)

    def _worker_loop(self) -> None:
        """Main worker loop: process command queue and maintain connection."""
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    connected = self._state.connected
                if not connected:
                    self._try_connect()
                    with self._lock:
                        connected = self._state.connected
                    if not connected:
                        time.sleep(1.0)
                        continue

                # Process commands
                self._process_commands()

                # Check for timeout
                self._check_timeout()

            except Exception as e:
                logger.error(f"Car worker error: {e}")
                import traceback
                traceback.print_exc()
                self._handle_disconnect(str(e))

            time.sleep(0.05)  # Small delay to prevent busy loop

    def _reconnect_loop(self) -> None:
        """Background reconnection loop."""
        while not self._stop_event.is_set():
            if not self._state.connected and not self._stop_event.is_set():
                time.sleep(self.RECONNECT_INTERVAL)
                if not self._stop_event.is_set():
                    self._try_connect()
            else:
                time.sleep(1.0)

    def _try_connect(self) -> bool:
        """Attempt to connect to Arduino."""
        port = self._find_arduino_port()
        if not port:
            return False

        # Close any existing serial connection first
        self._close_serial()

        try:
            baudrate = config.get("car", "baud_rate", 9600)
            if baudrate is None:
                baudrate = 9600
            self._serial = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=self.SERIAL_TIMEOUT,
                write_timeout=1.0,
            )
            time.sleep(2.5)  # Wait for Arduino reset and startup message
            if self._serial:
                self._serial.reset_input_buffer()
                self._serial.reset_output_buffer()

                # Send a test command to verify connection
                self._serial.write(b"STATUS\n")
                self._serial.flush()
                time.sleep(0.2)

                response = self._serial.readline().decode("utf-8", errors="ignore").strip()
                if "STATUS" in response or "OK" in response or "REMOTE" in response or "ARDUINO CAR READY" in response:
                    self._set_connected(True, port)
                    logger.info(f"Connected to Arduino on {port}")
                    return True
                else:
                    logger.warning(f"Arduino handshake failed: '{response}'")
                    self._close_serial()
                    return False
            else:
                logger.warning(f"Failed to open serial port {port}")
                return False

        except Exception as e:
            logger.warning(f"Failed to connect to Arduino on {port}: {e}")
            self._close_serial()
            return False

    def _find_arduino_port(self) -> Optional[str]:
        """Find the Arduino serial port."""
        # First check config
        configured_port = config.get("car", "serial_port", "")
        if configured_port:
            # Skip auto-detection if port is explicitly configured
            # (testing the port resets Arduino and causes issues with concurrent threads)
            return configured_port

        # Auto-detect: look for common Arduino ports
        candidates = []

        # By USB vendor/product (Arduino Uno, Nano, Mega)
        for port in list_ports.comports():
            if port.vid in (0x2341, 0x1A86, 0x10C4, 0x0403):  # Arduino, CH340, CP2102, FTDI
                candidates.append(port.device)
            elif "arduino" in (port.description or "").lower():
                candidates.append(port.device)
            elif "ch340" in (port.description or "").lower():
                candidates.append(port.device)
            elif "cp210" in (port.description or "").lower():
                candidates.append(port.device)
            elif "ftdi" in (port.description or "").lower():
                candidates.append(port.device)

        # Fallback: /dev/ttyUSB* and /dev/ttyACM*
        candidates.extend(glob.glob("/dev/ttyUSB*"))
        candidates.extend(glob.glob("/dev/ttyACM*"))

        # Test each candidate
        for port in candidates:
            if self._test_port(port):
                return port

        return None

    def _test_port(self, port: str) -> bool:
        """Quick test if a port has an Arduino."""
        try:
            with serial.Serial(port, 9600, timeout=0.5) as ser:
                time.sleep(2.5)  # Wait for Arduino reset and startup
                ser.reset_input_buffer()
                # Check for startup message
                for _ in range(10):
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if "ARDUINO CAR READY" in line:
                        return True
                    time.sleep(0.1)
                ser.write(b"STATUS\n")
                ser.flush()
                time.sleep(0.2)
                response = ser.readline().decode("utf-8", errors="ignore").strip()
                return "STATUS" in response or "OK" in response or "REMOTE" in response or "ARDUINO CAR READY" in response
        except Exception:
            return False

    def _close_serial(self) -> None:
        """Close serial connection."""
        if self._serial:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None

    def _handle_disconnect(self, error: str) -> None:
        """Handle disconnection."""
        logger.warning(f"Arduino disconnected: {error}")
        self._close_serial()
        self._set_connected(False, error=error)
        self._set_moving(False)
        self._current_movement = None

    def send_command(self, name: str, args: Dict[str, Any] = None, priority: int = 0) -> Dict[str, Any]:
        """Queue a command for the car. Returns immediately with a future-like result."""
        args = args or {}
        cmd = Command(name=name, args=args, priority=-priority)  # Negative for max-heap behavior
        cmd.future = threading.Event()

        self._command_queue.put((cmd.priority, cmd.timestamp, cmd))

        # Wait for result with timeout
        if cmd.future.wait(timeout=5.0):
            return cmd.result or {"ok": False, "error": "No result"}
        else:
            return {"ok": False, "error": "Command timeout"}

    def _process_commands(self) -> None:
        """Process queued commands."""
        processed = 0
        while not self._command_queue.empty() and processed < 10:
            try:
                _, _, cmd = self._command_queue.get_nowait()
            except queue.Empty:
                break

            result = self._execute_command(cmd)
            if cmd.future:
                cmd.result = result
                cmd.future.set()
            processed += 1

    def _execute_command(self, cmd: Command) -> Dict[str, Any]:
        """Execute a single command."""
        if not self._serial or not self._state.connected:
            return {"ok": False, "error": "Not connected"}

        name = cmd.name.lower()
        args = cmd.args

        try:
            if name == "stop":
                return self._cmd_stop()
            elif name == "forward":
                return self._cmd_forward(args)
            elif name == "backward":
                return self._cmd_backward(args)
            elif name == "left":
                return self._cmd_left(args)
            elif name == "right":
                return self._cmd_right(args)
            elif name == "forward_left":
                return self._cmd_forward_left(args)
            elif name == "forward_right":
                return self._cmd_forward_right(args)
            elif name == "backward_left":
                return self._cmd_backward_left(args)
            elif name == "backward_right":
                return self._cmd_backward_right(args)
            elif name == "speed_up":
                return self._cmd_speed_up(args)
            elif name == "speed_down":
                return self._cmd_speed_down(args)
            elif name == "set_speed":
                return self._cmd_set_speed(args)
            elif name == "timed_move":
                return self._cmd_timed_move(args)
            elif name == "status":
                return self._cmd_status()
            elif name == "raw":
                return self._cmd_raw(args)
            else:
                return {"ok": False, "error": f"Unknown command: {name}"}
        except Exception as e:
            logger.error(f"Command {name} failed: {e}")
            self._handle_disconnect(str(e))
            return {"ok": False, "error": str(e)}

    def _send_raw(self, cmd: str) -> Optional[str]:
        """Send raw command and read response."""
        if not self._serial:
            return None
        with self._serial_lock:
            try:
                self._serial.reset_input_buffer()
                self._serial.write((cmd + "\n").encode("utf-8"))
                self._serial.flush()
                # Wait for response - check in_waiting first to avoid blocking
                deadline = time.monotonic() + 2.0  # 2 second total timeout
                while time.monotonic() < deadline:
                    if self._serial.in_waiting:
                        response = self._serial.readline().decode("utf-8", errors="ignore").strip()
                        if response:
                            # Handle async timeout notification
                            if "TIMEOUT: AUTO STOP" in response:
                                self._set_moving(False)
                                self._current_movement = None
                                # Continue waiting for the actual command response
                                continue
                            return response
                    time.sleep(0.02)
                return None
            except Exception as e:
                logger.error(f"Serial write failed: {e}")
                self._handle_disconnect(str(e))
                return None

    def _cmd_stop(self) -> Dict[str, Any]:
        """Stop the car immediately."""
        response = self._send_raw("STOP")
        self._set_moving(False)
        self._current_movement = None
        if response and "OK" in response:
            return {"ok": True, "message": "Car stopped"}
        return {"ok": False, "error": "Stop command failed"}

    def _cmd_forward(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("FORWARD")
        if response and "OK" in response:
            self._set_moving(True, "forward")
            self._current_movement = "forward"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving forward"}
        return {"ok": False, "error": "Forward command failed"}

    def _cmd_backward(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("BACKWARD")
        if response and "OK" in response:
            self._set_moving(True, "backward")
            self._current_movement = "backward"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving backward"}
        return {"ok": False, "error": "Backward command failed"}

    def _cmd_left(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("LEFT")
        if response and "OK" in response:
            self._set_moving(True, "left")
            self._current_movement = "left"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Turning left"}
        return {"ok": False, "error": "Left command failed"}

    def _cmd_right(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("RIGHT")
        if response and "OK" in response:
            self._set_moving(True, "right")
            self._current_movement = "right"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Turning right"}
        return {"ok": False, "error": "Right command failed"}

    def _cmd_forward_left(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("FORWARD_LEFT")
        if response and "OK" in response:
            self._set_moving(True, "forward_left")
            self._current_movement = "forward_left"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving forward-left"}
        return {"ok": False, "error": "Forward-left command failed"}

    def _cmd_forward_right(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("FORWARD_RIGHT")
        if response and "OK" in response:
            self._set_moving(True, "forward_right")
            self._current_movement = "forward_right"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving forward-right"}
        return {"ok": False, "error": "Forward-right command failed"}

    def _cmd_backward_left(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("BACKWARD_LEFT")
        if response and "OK" in response:
            self._set_moving(True, "backward_left")
            self._current_movement = "backward_left"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving backward-left"}
        return {"ok": False, "error": "Backward-left command failed"}

    def _cmd_backward_right(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("BACKWARD_RIGHT")
        if response and "OK" in response:
            self._set_moving(True, "backward_right")
            self._current_movement = "backward_right"
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": "Moving backward-right"}
        return {"ok": False, "error": "Backward-right command failed"}

    def _cmd_speed_up(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("+")
        if response and "OK" in response:
            # Extract speed from response like "OK: SPEED 200"
            import re
            match = re.search(r"SPEED\s+(\d+)", response)
            if match:
                self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Speed increased", "speed": self._state.speed}
        return {"ok": False, "error": "Speed up failed"}

    def _cmd_speed_down(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("-")
        if response and "OK" in response:
            import re
            match = re.search(r"SPEED\s+(\d+)", response)
            if match:
                self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Speed decreased", "speed": self._state.speed}
        return {"ok": False, "error": "Speed down failed"}

    def _cmd_set_speed(self, args: Dict) -> Dict[str, Any]:
        speed = int(args.get("speed", 250))
        speed = max(0, min(250, speed))
        response = self._send_raw(f"SPEED:{speed}")
        if response and "OK" in response:
            self._set_speed(speed)
            return {"ok": True, "message": f"Speed set to {speed}", "speed": speed}
        return {"ok": False, "error": "Set speed failed"}

    def _cmd_timed_move(self, args: Dict) -> Dict[str, Any]:
        """Execute a timed movement command."""
        move_cmd = args.get("command", "").upper()
        duration = int(args.get("duration_ms", 1000))
        duration = max(100, min(10000, duration))  # Clamp to 100ms-10s

        # Map friendly names to Arduino commands
        cmd_map = {
            "forward": "F", "backward": "B", "left": "L", "right": "R",
            "forward_left": "FL", "forward_right": "FR",
            "backward_left": "BL", "backward_right": "BR",
        }
        arduino_cmd = cmd_map.get(move_cmd.lower(), move_cmd)

        response = self._send_raw(f"TIMED:{arduino_cmd},{duration}")
        if response and "OK" in response:
            self._set_moving(True, move_cmd)
            self._current_movement = move_cmd
            self._last_movement_start = time.monotonic()
            return {"ok": True, "message": f"Moving {move_cmd} for {duration}ms"}
        return {"ok": False, "error": "Timed move failed"}

    def _cmd_status(self) -> Dict[str, Any]:
        response = self._send_raw("STATUS")
        return {
            "ok": True,
            "connected": self._state.connected,
            "port": self._state.port,
            "speed": self._state.speed,
            "moving": self._state.moving,
            "last_command": self._state.last_command,
            "arduino_response": response,
        }

    def _cmd_raw(self, args: Dict) -> Dict[str, Any]:
        """Execute a raw Arduino command directly."""
        command = str(args.get("command") or "").strip().upper()
        if not command:
            return {"ok": False, "error": "No command specified."}

        response = self._send_raw(command)
        # Accept OK or STATUS in response as success
        success = response and ("OK" in response or command == "STATUS" and "STATUS" in response or command in {"SENSORS", "IR"} and "IR:" in response)
        if success:
            # Update movement state based on command
            if command in {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "FORWARD_LEFT", "FORWARD_RIGHT", "BACKWARD_LEFT", "BACKWARD_RIGHT"}:
                self._set_moving(True, command.lower())
                self._current_movement = command.lower()
                self._last_movement_start = time.monotonic()
            elif command == "STOP":
                self._set_moving(False)
                self._current_movement = None
            elif command.startswith("SPEED:"):
                import re
                match = re.search(r"SPEED\s+(\d+)", response)
                if match:
                    self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Raw command executed: {command}", "response": response}
        return {"ok": False, "error": f"Raw command failed: {command}", "response": response}

    def _check_timeout(self) -> None:
        """Check if current movement has exceeded max time."""
        if self._current_movement and self._state.moving:
            elapsed = (time.monotonic() - self._last_movement_start) * 1000
            max_time = config.get("car", "max_movement_time_ms", 5000)
            if elapsed > max_time:
                logger.warning(f"Movement timeout ({elapsed:.0f}ms), stopping car")
                self._cmd_stop()

    def _read_responses(self) -> None:
        """Read any asynchronous responses from Arduino."""
        if not self._serial:
            return
        with self._serial_lock:
            try:
                while self._serial.in_waiting:
                    line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        logger.debug(f"Arduino: {line}")
                        # Handle timeout notification from Arduino
                        if "TIMEOUT: AUTO STOP" in line:
                            self._set_moving(False)
                            self._current_movement = None
            except Exception:
                pass


# Global instance
_car_controller: Optional[ArduinoCarController] = None


def get_car_controller() -> ArduinoCarController:
    """Get the global car controller instance."""
    global _car_controller
    if _car_controller is None:
        _car_controller = ArduinoCarController()
    return _car_controller