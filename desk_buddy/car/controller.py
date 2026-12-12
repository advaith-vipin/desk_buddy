"""Arduino car controller with serial communication, face-following, and wall avoidance."""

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
    face_detected: bool = False
    autonomous_mode: bool = False


@dataclass
class Command:
    """A queued command for the car."""
    name: str
    args: Dict[str, Any]
    priority: int = 0
    timestamp: float = field(default_factory=time.monotonic)
    future: Optional[threading.Event] = None
    result: Optional[Dict[str, Any]] = None


class ArduinoCarController:
    """Controls the Arduino car via serial with face-following and wall avoidance."""

    COMMAND_TIMEOUT_MS = 86400000
    RECONNECT_INTERVAL = 0.1
    SERIAL_TIMEOUT = 0.5
    SENSOR_CHECK_INTERVAL = 0.1

    def __init__(self):
        self._lock = threading.RLock()
        self._serial_lock = threading.Lock()
        self._connect_lock = threading.Lock()
        self._state = CarState()
        self._serial: Optional[serial.Serial] = None
        self._command_queue: queue.PriorityQueue[tuple[int, float, Command]] = queue.PriorityQueue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._reconnect_thread: Optional[threading.Thread] = None
        self._last_sensor_check: float = 0.0
        self._last_turn_time: float = 0.0
        self._turning: bool = False
        self._callbacks: List[callable] = []
        self._initial_connect = True
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10
        self._configured_port_failures = 0
        self._max_configured_port_failures = 5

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
                face_detected=self._state.face_detected,
                autonomous_mode=self._state.autonomous_mode,
            )

    def _set_connected(self, connected: bool, port: Optional[str] = None, error: Optional[str] = None) -> None:
        """Update connection state."""
        with self._lock:
            self._state.connected = connected
            if port:
                self._state.port = port
            self._state.error = error
            if not connected:
                self._state.moving = False
                self._state.face_detected = False
                self._state.autonomous_mode = False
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

    def _set_face_detected(self, detected: bool) -> None:
        """Update face detection state."""
        with self._lock:
            self._state.face_detected = detected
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

        self.send_command("stop", {}, priority=100)

        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
        if self._reconnect_thread:
            self._reconnect_thread.join(timeout=2.0)

        self._close_serial()
        self._set_connected(False)

    def _worker_loop(self) -> None:
        """Main worker loop: process commands, check sensors, manage movement."""
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    connected = self._state.connected
                if not connected:
                    # Check if we've exceeded max configured port failures
                    if self._configured_port_failures >= self._max_configured_port_failures:
                        logger.error(f"Max configured port failures ({self._max_configured_port_failures}) reached. Stopping connection attempts.")
                        break
                    self._try_connect()
                    with self._lock:
                        connected = self._state.connected
                    if not connected:
                        time.sleep(1.0)
                        continue

                self._process_commands()
                self._check_sensors()

            except Exception as e:
                logger.error(f"Car worker error: {e}")
                import traceback
                traceback.print_exc()
                self._handle_disconnect(str(e))

    def _reconnect_loop(self) -> None:
        """Background reconnection loop with exponential backoff."""
        while not self._stop_event.is_set():
            if not self._state.connected and not self._stop_event.is_set():
                # Check if we've exceeded max configured port failures
                if self._configured_port_failures >= self._max_configured_port_failures:
                    logger.error(f"Max configured port failures ({self._max_configured_port_failures}) reached. Stopping reconnection attempts.")
                    self._set_connected(False, error=f"Arduino not found on configured port after {self._max_configured_port_failures} attempts")
                    break
                
                if self._reconnect_attempts >= self._max_reconnect_attempts:
                    logger.warning("Max reconnect attempts reached, waiting longer...")
                    time.sleep(10)
                    self._reconnect_attempts = 0
                else:
                    time.sleep(self.RECONNECT_INTERVAL * (1 + self._reconnect_attempts * 0.5))
                    self._reconnect_attempts += 1
                if not self._stop_event.is_set():
                    self._try_connect()
            else:
                if self._state.connected:
                    self._reconnect_attempts = 0
                    self._configured_port_failures = 0
                time.sleep(0.1)

    def _try_connect(self) -> bool:
        """Attempt to connect to Arduino."""
        # Prevent concurrent connection attempts
        if not self._connect_lock.acquire(blocking=False):
            logger.debug("Connection attempt already in progress")
            return False

        try:
            port = self._find_arduino_port()
            if not port:
                return False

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
                # Wait for Arduino to settle (if fresh boot, it sends startup msg; if running, it's ready)
                time.sleep(2.0)
                if self._serial:
                    # Clear any pending data
                    self._serial.reset_input_buffer()
                    
                    # Send STOP to ensure known state
                    self._serial.write(b"STOP\n")
                    self._serial.flush()
                    time.sleep(0.1)
                    
                    # Set movement delay from config
                    movement_delay = config.get("car", "movement_delay_ms", 150)
                    if movement_delay is not None:
                        self._serial.write(f"MOVE_DELAY:{movement_delay}\n".encode("utf-8"))
                        self._serial.flush()
                        time.sleep(0.1)
                    
                    # Send STATUS to verify communication
                    self._serial.write(b"STATUS\n")
                    self._serial.flush()
                    
                    # Read response
                    response = self._serial.readline().decode("utf-8", errors="ignore").strip()
                    
                    # Check for OK response (Arduino running) or OK <speed> <active>
                    response_ok = "OK" in response or response.startswith("STATUS:") or response.startswith("OK")
                    
                    if response_ok:
                        self._set_connected(True, port)
                        logger.info(f"Connected to Arduino on {port}: {response}")
                        # Don't auto-start autonomous mode - it starts on face detection or chat window open
                        self._initial_connect = False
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
        finally:
            self._connect_lock.release()

    def _find_arduino_port(self) -> Optional[str]:
        """Find the Arduino serial port."""
        configured_port = config.get("car", "serial_port", "")
        if configured_port:
            if self._test_port(configured_port):
                self._configured_port_failures = 0
                return configured_port
            
            self._configured_port_failures += 1
            if self._configured_port_failures >= self._max_configured_port_failures:
                logger.error(f"Configured port {configured_port} failed test after {self._max_configured_port_failures} attempts. Stopping port search.")
                return None
            
            logger.warning(f"Configured port {configured_port} failed test (attempt {self._configured_port_failures}/{self._max_configured_port_failures}), searching...")
            return None

        candidates = []

        for port in list_ports.comports():
            if port.vid in (0x2341, 0x1A86, 0x10C4, 0x0403):
                candidates.append(port.device)
            elif "arduino" in (port.description or "").lower():
                candidates.append(port.device)
            elif "ch340" in (port.description or "").lower():
                candidates.append(port.device)
            elif "cp210" in (port.description or "").lower():
                candidates.append(port.device)
            elif "ftdi" in (port.description or "").lower():
                candidates.append(port.device)

        candidates.extend(glob.glob("/dev/ttyUSB*"))
        candidates.extend(glob.glob("/dev/ttyACM*"))

        for port in candidates:
            if self._test_port(port):
                return port

        return None

    def _test_port(self, port: str) -> bool:
        """Quick test if a port has an Arduino."""
        try:
            with serial.Serial(port, 9600, timeout=0.5, write_timeout=1.0) as ser:
                time.sleep(1.5)  # Let Arduino settle
                ser.reset_input_buffer()
                
                # Send STOP to ensure known state
                ser.write(b"STOP\n")
                ser.flush()
                time.sleep(0.1)
                
                # Set movement delay from config
                movement_delay = config.get("car", "movement_delay_ms", 150)
                if movement_delay is not None:
                    ser.write(f"MOVE_DELAY:{movement_delay}\n".encode("utf-8"))
                    ser.flush()
                    time.sleep(0.1)
                
                # Send STATUS to verify communication
                ser.write(b"STATUS\n")
                ser.flush()
                
                response = ser.readline().decode("utf-8", errors="ignore").strip()
                return "OK" in response or response.startswith("STATUS:") or response.startswith("OK")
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

    def send_command(self, name: str, args: Dict[str, Any] = None, priority: int = 0) -> Dict[str, Any]:
        """Queue a command for the car. Returns immediately with a future-like result."""
        args = args or {}
        cmd = Command(name=name, args=args, priority=-priority)
        cmd.future = threading.Event()

        self._command_queue.put((cmd.priority, cmd.timestamp, cmd))

        if cmd.future.wait(timeout=86400.0):
            return cmd.result or {"ok": False, "error": "No result"}
        else:
            return {"ok": False, "error": "Command timeout"}

    def _process_commands(self) -> None:
        """Process queued commands."""
        processed = 0
        while not self._command_queue.empty() and processed < 50:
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
            elif name == "face_detected":
                return self._cmd_face_detected(args)
            elif name == "face_lost":
                return self._cmd_face_lost(args)
            elif name == "speed_up":
                return self._cmd_speed_up(args)
            elif name == "speed_down":
                return self._cmd_speed_down(args)
            elif name == "set_speed":
                return self._cmd_set_speed(args)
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
        with self._serial_lock:
            if not self._serial or not self._state.connected:
                return None
            for attempt in range(2):
                try:
                    logger.info(f"ARDUINO CMD: {cmd}")
                    self._serial.write((cmd + "\n").encode("utf-8"))
                    self._serial.flush()
                    
                    # Small delay to allow Arduino to process and respond (includes movement delay)
                    time.sleep(0.2)
                    
                    response = self._serial.readline().decode("utf-8", errors="ignore").strip()
                    if response:
                        logger.info(f"ARDUINO RESP: {response}")
                        if "TIMEOUT: AUTO STOP" in response:
                            self._set_moving(False)
                            continue
                        return response
                    
                    # Empty response (timeout) - retry once
                    if attempt == 0:
                        continue
                        
                except (serial.SerialException, OSError, ValueError) as e:
                    logger.error(f"Serial write failed (attempt {attempt+1}): {e}")
                    if attempt == 0:
                        continue
                    self._handle_disconnect(str(e))
                    return None
                except Exception as e:
                    logger.error(f"Unexpected serial error: {e}")
                    if attempt == 0:
                        continue
                    self._handle_disconnect(str(e))
                    return None
            return None

    def _cmd_stop(self) -> Dict[str, Any]:
        """Stop the car immediately."""
        response = self._send_raw("STOP")
        self._set_moving(False)
        if response and ("OK" in response or "BLOCKED" in response):
            return {"ok": True, "message": "Car stopped"}
        return {"ok": False, "error": "Stop command failed"}

    def _cmd_forward(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("FORWARD")
        if response and "OK" in response:
            self._set_moving(True, "forward")
            return {"ok": True, "message": "Moving forward"}
        elif response and "BLOCKED" in response:
            self._set_moving(False)
            return {"ok": True, "message": response}
        return {"ok": False, "error": "Forward command failed"}

    def _cmd_backward(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("BACKWARD")
        if response and "OK" in response:
            self._set_moving(True, "backward")
            return {"ok": True, "message": "Moving backward"}
        return {"ok": False, "error": "Backward command failed"}

    def _cmd_left(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("LEFT")
        if response and "OK" in response:
            self._set_moving(True, "left")
            return {"ok": True, "message": "Turning left"}
        return {"ok": False, "error": "Left command failed"}

    def _cmd_right(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("RIGHT")
        if response and "OK" in response:
            self._set_moving(True, "right")
            return {"ok": True, "message": "Turning right"}
        return {"ok": False, "error": "Right command failed"}

    def _cmd_face_detected(self, args: Dict) -> Dict[str, Any]:
        """Face detected - start autonomous mode."""
        self._set_face_detected(True)
        if not self._state.autonomous_mode:
            self._start_autonomous_mode()
        return {"ok": True, "message": "Face detected, autonomous mode started"}

    def _cmd_face_lost(self, args: Dict) -> Dict[str, Any]:
        """Face lost - update state only, DO NOT stop car."""
        self._set_face_detected(False)
        return {"ok": True, "message": "Face lost (car continues running)"}

    def _cmd_stop(self) -> Dict[str, Any]:
        """Stop the car immediately."""
        response = self._send_raw("STOP")
        self._set_moving(False)
        with self._lock:
            self._state.autonomous_mode = False
        self._notify_state_change()
        if response and ("OK" in response or "BLOCKED" in response):
            return {"ok": True, "message": "Car stopped"}
        return {"ok": False, "error": "Stop command failed"}

    def _start_autonomous_mode(self) -> bool:
        """Start autonomous wall-avoidance mode (always forward, turn from walls)."""
        if not self._serial or not self._state.connected:
            return False
        response = self._send_raw("AUTONOMOUS")
        if response and "OK" in response:
            with self._lock:
                self._state.autonomous_mode = True
                self._state.moving = True
                self._state.last_command = "autonomous"
                self._state.last_command_time = time.monotonic()
            self._notify_state_change()
            logger.info("Autonomous mode started")
            return True
        return False

    def _stop_autonomous_mode(self) -> None:
        """Stop autonomous mode."""
        self._send_raw("STOP")
        with self._lock:
            self._state.autonomous_mode = False
            self._state.moving = False
        self._notify_state_change()
        logger.info("Autonomous mode stopped")

    def _cmd_speed_up(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("+")
        if response and response.startswith("OK"):
            import re
            match = re.search(r"OK\s+(\d+)", response)
            if match:
                self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Speed increased", "speed": self._state.speed}
        return {"ok": False, "error": "Speed up failed"}

    def _cmd_speed_down(self, args: Dict) -> Dict[str, Any]:
        response = self._send_raw("-")
        if response and response.startswith("OK"):
            import re
            match = re.search(r"OK\s+(\d+)", response)
            if match:
                self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Speed decreased", "speed": self._state.speed}
        return {"ok": False, "error": "Speed down failed"}

    def _cmd_set_speed(self, args: Dict) -> Dict[str, Any]:
        speed = int(args.get("speed", 250))
        speed = max(0, min(250, speed))
        response = self._send_raw(f"SPEED:{speed}")
        if response and response.startswith("OK"):
            self._set_speed(speed)
            return {"ok": True, "message": f"Speed set to {speed}", "speed": speed}
        return {"ok": False, "error": "Set speed failed"}

    def _cmd_status(self) -> Dict[str, Any]:
        response = self._send_raw("STATUS")
        speed = self._state.speed
        active = 0
        if response and response.startswith("OK"):
            parts = response.split()
            if len(parts) >= 3:
                try:
                    speed = int(parts[1])
                    active = int(parts[2])
                except (ValueError, IndexError):
                    pass
        return {
            "ok": True,
            "connected": self._state.connected,
            "port": self._state.port,
            "speed": speed,
            "moving": bool(active),
            "last_command": self._state.last_command,
            "face_detected": self._state.face_detected,
            "autonomous_mode": self._state.autonomous_mode,
            "arduino_response": response,
        }

    def _cmd_raw(self, args: Dict) -> Dict[str, Any]:
        """Execute a raw Arduino command directly."""
        command = str(args.get("command") or "").strip().upper()
        if not command:
            return {"ok": False, "error": "No command specified."}

        response = self._send_raw(command)
        success = response and ("OK" in response or command == "STATUS" and "STATUS" in response or command in {"SENSORS", "IR"} and "IR:" in response)
        if success:
            if command in {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}:
                self._set_moving(True, command.lower())
                with self._lock:
                    self._state.autonomous_mode = False
            elif command in {"AUTONOMOUS", "AUTO"}:
                with self._lock:
                    self._state.autonomous_mode = True
                    self._state.moving = True
                    self._state.last_command = "autonomous"
                    self._state.last_command_time = time.monotonic()
                self._notify_state_change()
            elif command == "STOP":
                self._set_moving(False)
                with self._lock:
                    self._state.autonomous_mode = False
            elif command.startswith("SPEED:"):
                import re
                match = re.search(r"SPEED\s+(\d+)", response)
                if match:
                    self._set_speed(int(match.group(1)))
            return {"ok": True, "message": f"Raw command executed: {command}", "response": response}
        return {"ok": False, "error": f"Raw command failed: {command}", "response": response}

    def _check_sensors(self) -> None:
        """Check IR sensors for wall detection. Only used in manual mode; autonomous mode handled by Arduino."""
        now = time.monotonic()
        if now - self._last_sensor_check < self.SENSOR_CHECK_INTERVAL:
            return
        self._last_sensor_check = now

        # Skip sensor checking in autonomous mode - Arduino handles it
        if self._state.autonomous_mode:
            return

        if not self._serial or not self._state.connected or not self._state.moving:
            return

        # Don't interrupt an active turn
        if self._turning:
            return

        response = self._send_raw("SENSORS")
        if not response or not response.startswith("OK"):
            return

        try:
            parts = response.split()
            if len(parts) >= 4:
                left_val = int(parts[1])
                right_val = int(parts[2])
                wall_detected = int(parts[3]) == 1
                
                if wall_detected and self._state.moving:
                    left_wall = left_val > right_val
                    right_wall = right_val > left_val
                    both_walls = left_val > 500 and right_val > 500  # both high = wall ahead
                    
                    if both_walls:
                        # Wall ahead - back up and turn right
                        logger.info(f"Wall ahead (L:{left_val} R:{right_val}) - backing up and turning right")
                        self._turning = True
                        self._send_raw("BACKWARD")
                        time.sleep(0.3)
                        self._send_raw("RIGHT")
                        time.sleep(0.5)
                        self._send_raw("FORWARD")
                        self._turning = False
                        self._last_turn_time = now
                    elif left_wall:
                        # Wall on left - turn right
                        logger.info(f"Wall on left (L:{left_val} R:{right_val}) - turning right")
                        self._turning = True
                        self._send_raw("RIGHT")
                        time.sleep(0.4)
                        self._send_raw("FORWARD")
                        self._turning = False
                        self._last_turn_time = now
                    elif right_wall:
                        # Wall on right - turn left
                        logger.info(f"Wall on right (L:{left_val} R:{right_val}) - turning left")
                        self._turning = True
                        self._send_raw("LEFT")
                        time.sleep(0.4)
                        self._send_raw("FORWARD")
                        self._turning = False
                        self._last_turn_time = now
                        
        except (ValueError, IndexError):
            pass

        # Safety: ensure we're still moving forward after any turn completed
        if not self._turning and self._state.moving and self._state.last_command == "forward":
            # Verify we're actually moving forward by checking Arduino status
            pass  # Arduino handles continuous forward motion


_car_controller: Optional[ArduinoCarController] = None


def get_car_controller() -> ArduinoCarController:
    """Get the global car controller instance."""
    global _car_controller
    if _car_controller is None:
        _car_controller = ArduinoCarController()
    return _car_controller