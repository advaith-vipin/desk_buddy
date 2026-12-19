#!/usr/bin/env python3
"""Direct car control - sends hardcoded commands to Arduino via serial."""

import serial
import time
import sys


class DirectCarControl:
    def __init__(self, port=None, baudrate=9600):
        self.port = port or self._find_arduino_port()
        self.baudrate = baudrate
        self.ser = None

    def _find_arduino_port(self):
        """Find Arduino serial port."""
        import glob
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
            
            # Wait for startup message
            for _ in range(20):
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    print(f"Arduino: {line}")
                    if line == "OK" or "Commands:" in line:
                        break
                time.sleep(0.1)
            
            # Test connection
            self.ser.write(b"STATUS\n")
            self.ser.flush()
            time.sleep(0.2)
            response = self.ser.readline().decode("utf-8", errors="ignore").strip()
            print(f"Status: {response}")
            
            if "OK" in response or response.startswith("STATUS:"):
                print(f"Connected to Arduino on {self.port}")
                return True
            else:
                print(f"Handshake failed: {response}")
                return False
                
        except Exception as e:
            print(f"Failed to connect: {e}")
            return False

    def send_command(self, cmd):
        """Send a command and read response."""
        if not self.ser:
            print("Not connected")
            return None
        try:
            self.ser.write((cmd + "\n").encode("utf-8"))
            self.ser.flush()
            time.sleep(0.1)
            response = self.ser.readline().decode("utf-8", errors="ignore").strip()
            return response
        except Exception as e:
            print(f"Serial error: {e}")
            return None

    def move_forward(self):
        return self.send_command("FORWARD")

    def move_backward(self):
        return self.send_command("BACKWARD")

    def turn_left(self):
        return self.send_command("LEFT")

    def turn_right(self):
        return self.send_command("RIGHT")

    def stop(self):
        return self.send_command("STOP")

    def set_speed(self, speed):
        return self.send_command(f"SPEED:{speed}")

    def autonomous(self):
        return self.send_command("AUTONOMOUS")

    def status(self):
        """Return the Arduino's current status response."""
        return self.send_command("STATUS")

    def close(self):
        if self.ser:
            self.ser.close()


def main():
    car = DirectCarControl()
    
    if not car.connect():
        print("Failed to connect to Arduino")
        sys.exit(1)
    
    print("\n--- Direct Car Control ---")
    print("Commands: f=forward, b=backward, l=left, r=right, s=stop, q=quit")
    print("Speed: + (faster), - (slower), or number 0-250")
    print("Status: ?")
    print("Autonomous: a (start autonomous wall-avoidance mode)")
    print()
    
    try:
        while True:
            cmd = input("Command: ").strip().lower()
            
            if cmd in ('q', 'quit', 'exit'):
                car.stop()
                break
            elif cmd in ('f', 'forward'):
                print("Moving forward...")
                print(f"Response: {car.move_forward()}")
            elif cmd in ('b', 'backward', 'back'):
                print("Moving backward...")
                print(f"Response: {car.move_backward()}")
            elif cmd in ('l', 'left'):
                print("Turning left...")
                print(f"Response: {car.turn_left()}")
            elif cmd in ('r', 'right'):
                print("Turning right...")
                print(f"Response: {car.turn_right()}")
            elif cmd in ('s', 'stop'):
                print("Stopping...")
                print(f"Response: {car.stop()}")
            elif cmd == '+':
                print("Speed up...")
                print(f"Response: {car.send_command('+')}")
            elif cmd == '-':
                print("Speed down...")
                print(f"Response: {car.send_command('-')}")
            elif cmd.isdigit():
                speed = int(cmd)
                if 0 <= speed <= 250:
                    print(f"Setting speed to {speed}...")
                    print(f"Response: {car.set_speed(speed)}")
                else:
                    print("Speed must be 0-250")
            elif cmd in ('?', 'status'):
                print(f"Status: {car.status()}")
            elif cmd in ('a', 'auto', 'autonomous'):
                print("Starting autonomous mode...")
                print(f"Response: {car.autonomous()}")
            elif cmd == '':
                continue
            else:
                print(f"Unknown command: {cmd}")
                
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        car.stop()
        car.close()
        print("Disconnected")


if __name__ == "__main__":
    main()
