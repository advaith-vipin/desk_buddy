
#include <IRremote.h>

// ==================================================
// DESK BUDDY RC CAR
// Arduino Motor Controller
// Communication: Python / Kilo AI through Serial
// ==================================================


// MOTOR DRIVER PINS
const int A_1B = 5;
const int A_1A = 6;
const int B_1B = 9;
const int B_1A = 10;


// MOTOR SPEED (0 - 255)
int motorSpeed = 150;


// VARIABLE TO STORE PYTHON COMMAND
String command = "";


// ==================================================
// SETUP
// ==================================================

void setup() {

  // Start serial communication with Python
  Serial.begin(9600);

  // Set serial reading timeout
  Serial.setTimeout(50);

  // Configure motor pins
  pinMode(A_1B, OUTPUT);
  pinMode(A_1A, OUTPUT);
  pinMode(B_1B, OUTPUT);
  pinMode(B_1A, OUTPUT);

  // Stop motors when Arduino starts
  stopCar();

  Serial.println("Desk Buddy RC Car Ready!");
  Serial.println("Waiting for Kilo AI commands...");
}


// ==================================================
// MAIN LOOP
// ==================================================

void loop() {

  // Check if Python has sent a command
  if (Serial.available() > 0) {

    // Read the complete command until newline
    command = Serial.readStringUntil('\n');

    // Remove extra spaces
    command.trim();

    // Convert command to uppercase
    command.toUpperCase();


    // ==============================================
    // PROCESS COMMANDS USING IF / ELSE IF
    // ==============================================

    if (command == "MOVE FORWARD") {

      moveForward(motorSpeed);

    }

    else if (command == "MOVE BACKWARD") {

      moveBackward(motorSpeed);

    }

    else if (command == "TURN LEFT") {

      turnLeft(motorSpeed);

    }

    else if (command == "TURN RIGHT") {

      turnRight(motorSpeed);

    }

    else if (command == "STOP") {

      stopCar();

    }

    else {

      // Stop the car if an invalid command is received
      stopCar();

      Serial.println("Unknown command received!");

    }

  }

}


// ==================================================
// MOVEMENT FUNCTIONS
// ==================================================


// MOVE FORWARD
void moveForward(int speed) {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);

  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);

  Serial.println("Moving Forward");

}


// MOVE BACKWARD
void moveBackward(int speed) {

  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);

  Serial.println("Moving Backward");

}


// TURN RIGHT
void turnRight(int speed) {

  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);

  Serial.println("Turning Right");

}


// TURN LEFT
void turnLeft(int speed) {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);

  Serial.println("Turning Left");

}


// STOP CAR
void stopCar() {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, 0);

  Serial.println("Car Stopped");

}



#include <IRremote.h>

// ==================================================
// DESK BUDDY RC CAR
// Arduino Motor Controller
// Communication: Python / Kilo AI through Serial
// ==================================================


// MOTOR DRIVER PINS
const int A_1B = 5;
const int A_1A = 6;
const int B_1B = 9;
const int B_1A = 10;


// MOTOR SPEED (0 - 255)
int motorSpeed = 150;


// VARIABLE TO STORE PYTHON COMMAND
String command = "";


// ==================================================
// SETUP
// ==================================================

void setup() {

  // Start serial communication with Python
  Serial.begin(9600);

  // Set serial reading timeout
  Serial.setTimeout(50);

  // Configure motor pins
  pinMode(A_1B, OUTPUT);
  pinMode(A_1A, OUTPUT);
  pinMode(B_1B, OUTPUT);
  pinMode(B_1A, OUTPUT);

  // Stop motors when Arduino starts
  stopCar();

  Serial.println("Desk Buddy RC Car Ready!");
  Serial.println("Waiting for Kilo AI commands...");
}


// ==================================================
// MAIN LOOP
// ==================================================

void loop() {

  // Check if Python has sent a command
  if (Serial.available() > 0) {

    // Read the complete command until newline
    command = Serial.readStringUntil('\n');

    // Remove extra spaces
    command.trim();

    // Convert command to uppercase
    command.toUpperCase();


    // ==============================================
    // PROCESS COMMANDS USING IF / ELSE IF
    // ==============================================

    if (command == "MOVE FORWARD") {

      moveForward(motorSpeed);

    }

    else if (command == "MOVE BACKWARD") {

      moveBackward(motorSpeed);

    }

    else if (command == "TURN LEFT") {

      turnLeft(motorSpeed);

    }

    else if (command == "TURN RIGHT") {

      turnRight(motorSpeed);

    }

    else if (command == "STOP") {

      stopCar();

    }

    else {

      // Stop the car if an invalid command is received
      stopCar();

      Serial.println("Unknown command received!");

    }

  }

}


// ==================================================
// MOVEMENT FUNCTIONS
// ==================================================


// MOVE FORWARD
void moveForward(int speed) {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);

  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);

  Serial.println("Moving Forward");

}


// MOVE BACKWARD
void moveBackward(int speed) {

  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);

  Serial.println("Moving Backward");

}


// TURN RIGHT
void turnRight(int speed) {

  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);

  Serial.println("Turning Right");

}


// TURN LEFT
void turnLeft(int speed) {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);

  Serial.println("Turning Left");

}


// STOP CAR
void stopCar() {

  analogWrite(A_1B, 0);
  analogWrite(A_1A, 0);

  analogWrite(B_1B, 0);
  analogWrite(B_1A, 0);

  Serial.println("Car Stopped");

}


// ==================================================
// KILO AI INSTRUCTIONS
// ==================================================

/*

IMPORTANT INSTRUCTIONS FOR KILO AI:

You are controlling Desk Buddy's physical RC car.

The Arduino is connected to the Raspberry Pi through USB.
Python must use the PySerial library to communicate
with the Arduino.

BAUD RATE: 9600

You must create a Python serial communication function
called send_command(command).

The function must send commands to Arduino as text,
followed by a newline character.

Example:
arduino.write((command + "\n").encode())

ONLY USE THESE EXACT COMMANDS:

1. "MOVE FORWARD"
   Moves the RC car forward.

2. "MOVE BACKWARD"
   Moves the RC car backward.

3. "TURN LEFT"
   Turns the RC car left.

4. "TURN RIGHT"
   Turns the RC car right.

5. "STOP"
   Stops all motors.

HOW TO RESPOND TO USER INSTRUCTIONS:

User: Move forward.
Send: "MOVE FORWARD"

User: Move backward.
Send: "MOVE BACKWARD"

User: Turn left.
Send: "TURN LEFT"

User: Turn right.
Send: "TURN RIGHT"

User: Stop.
Send: "STOP"

MOVEMENT DURATION:

If the user specifies a duration, use Python to:
1. Send the movement command.
2. Wait for the requested duration.
3. Send "STOP" automatically.

Example:
send_command("MOVE FORWARD")
time.sleep(2)
send_command("STOP")

IMPORTANT SAFETY RULES:

- Never invent new commands.
- Never send Python code directly to Arduino.
- Never send natural language directly to Arduino.
- Always use the send_command() function.
- If the user says STOP, send STOP immediately.
- If the instruction is unclear, do not move.
- Do not move the car just because the user is
  having a normal conversation.
- If Arduino communication fails, inform the user.
- Never assume a command was successful without
  checking the communication response.

YOUR MAIN GOAL:

Allow the user to control the physical RC car
naturally through voice or text using Desk Buddy AI.

Translate the user's movement instructions into
the exact Arduino commands listed above.

*/

// ==================================================
// END OF DESK BUDDY RC CAR CODE
// ==================================================
