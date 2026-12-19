#!/usr/bin/env python3
"""RC Car Serial Communication for Desk Buddy.

Provides send_command() function to control the physical RC car
via Arduino over USB serial (BAUD 9600).
"""

import serial
import time
import sys
import glob


class RCCarController:
    def __init__(self, port=None, baudrate=9600):
        self.port = port or self._find_arduino_port()
        self.baudrate = baudrate
        self.ser = None
        self._connected = False

    def _find_arduino_port(self):
        """Find Arduino serial port automatically."""
        candidates = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        for port in candidates:
            try:
                with serial.Serial(port, 9600, timeout=0.5) as ser:
                    time.sleep(2.5)
                    ser.reset_input_buffer()
                    for _ in range(10):
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if line == "OK" or "Commands:" in line:
                            return port
            except Exception:
                pass
        return "/dev/ttyACM0"

    def connect(self):
        """Connect to Arduino."""
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1.0,
                write_timeout=1.0,
            )
            time.sleep(2.5)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()

            for _ in range(20):
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    print(f"Arduino: {line}")
                    if line == "OK" or "Commands:" in line:
                        break
                time.sleep(0.1)

            self.ser.write(b"STATUS\n")
            self.ser.flush()
            time.sleep(0.2)
            response = self.ser.readline().decode("utf-8", errors="ignore").strip()
            print(f"Status: {response}")

            if "OK" in response or response.startswith("STATUS:"):
                print(f"Connected to Arduino on {self.port}")
                self._connected = True
                return True
            else:
                print(f"Handshake failed: {response}")
                return False

        except Exception as e:
            print(f"Failed to connect: {e}")
            return False

    def _send_raw(self, arduino_cmd):
        """Send raw command to Arduino and return response."""
        if not self.ser or not self._connected:
            print("Not connected to Arduino")
            return None
        try:
            self.ser.write((arduino_cmd + "\n").encode("utf-8"))
            self.ser.flush()
            time.sleep(0.1)
            response = self.ser.readline().decode("utf-8", errors="ignore").strip()
            return response
        except Exception as e:
            print(f"Serial error: {e}")
            self._connected = False
            return None

    def send_command(self, command):
        """Send a user command to the RC car.

        Valid commands:
        - "MOVE FORWARD"     -> Moves the RC car forward
        - "MOVE BACKWARD"    -> Moves the RC car backward
        - "TURN LEFT"        -> Turns the RC car left
        - "TURN RIGHT"       -> Turns the RC car right
        - "STOP"             -> Stops all motors

        Args:
            command: One of the valid commands above

        Returns:
            Arduino response string, or None on error
        """
        cmd_map = {
            "MOVE FORWARD": "FORWARD",
            "MOVE BACKWARD": "BACKWARD",
            "TURN LEFT": "LEFT",
            "TURN RIGHT": "RIGHT",
            "STOP": "STOP",
        }

        cmd_upper = command.strip().upper()
        if cmd_upper not in cmd_map:
            print(f"Invalid command: '{command}'. Valid: {', '.join(cmd_map.keys())}")
            return None

        arduino_cmd = cmd_map[cmd_upper]
        print(f"Sending: {arduino_cmd}")
        return self._send_raw(arduino_cmd)

    def move_for_duration(self, command, duration_seconds):
        """Move for a specific duration then stop.

        Args:
            command: One of "MOVE FORWARD", "MOVE BACKWARD", "TURN LEFT", "TURN RIGHT"
            duration_seconds: Time to move (float, seconds)
        """
        valid_move = {"MOVE FORWARD", "MOVE BACKWARD", "TURN LEFT", "TURN RIGHT"}
        if command.upper() not in valid_move:
            print(f"Invalid movement command: '{command}'. Valid: {', '.join(valid_move)}")
            return

        self.send_command(command)
        time.sleep(duration_seconds)
        self.send_command("STOP")

    def close(self):
        """Close serial connection."""
        if self.ser:
            self.ser.close()
            self._connected = False
            print("Disconnected")


def send_command(command):
    """Module-level function to send a command to the RC car.

    Creates a controller, connects, sends command, and disconnects.
    Use this for simple one-off commands.

    Args:
        command: One of "MOVE FORWARD", "MOVE BACKWARD", "TURN LEFT", "TURN RIGHT", "STOP"

    Returns:
        Arduino response string, or None on error
    """
    controller = RCCarController()
    if not controller.connect():
        return None
    try:
        return controller.send_command(command)
    finally:
        controller.close()


def move_for_duration(command, duration_seconds):
    """Module-level function to move for a duration then stop.

    Args:
        command: One of "MOVE FORWARD", "MOVE BACKWARD", "TURN LEFT", "TURN RIGHT"
        duration_seconds: Time to move (float, seconds)
    """
    controller = RCCarController()
    if not controller.connect():
        return
    try:
        controller.move_for_duration(command, duration_seconds)
    finally:
        controller.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Control RC Car via Arduino")
    parser.add_argument("command", nargs="?", help="Command: MOVE FORWARD, MOVE BACKWARD, TURN LEFT, TURN RIGHT, STOP")
    parser.add_argument("--duration", "-d", type=float, help="Duration in seconds for movement")
    parser.add_argument("--port", "-p", help="Serial port (default: auto-detect)")
    args = parser.parse_args()

    if not args.command:
        print("Usage: python rc_car_control.py <COMMAND> [--duration SECONDS]")
        print("Commands: MOVE FORWARD, MOVE BACKWARD, TURN LEFT, TURN RIGHT, STOP")
        sys.exit(1)

    controller = RCCarController(port=args.port)
    if not controller.connect():
        sys.exit(1)

    try:
        if args.duration:
            controller.move_for_duration(args.command, args.duration)
        else:
            response = controller.send_command(args.command)
            if response:
                print(f"Response: {response}")
    finally:
        controller.close()