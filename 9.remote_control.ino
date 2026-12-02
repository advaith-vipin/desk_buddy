const int A_1B = 5;
const int A_1A = 6;
const int B_1B = 9;
const int B_1A = 10;

const int IR_LEFT_PIN = A4;
const int IR_RIGHT_PIN = A5;
const int IR_THRESHOLD = 500;

int speed = 250;

unsigned long last_command_time = 0;
const unsigned long COMMAND_TIMEOUT = 2000;
bool serial_command_active = false;

String serial_buffer = "";

void setup() {
  Serial.begin(9600);

  pinMode(A_1B, OUTPUT);
  pinMode(A_1A, OUTPUT);
  pinMode(B_1B, OUTPUT);
  pinMode(B_1A, OUTPUT);
  pinMode(IR_LEFT_PIN, INPUT);
  pinMode(IR_RIGHT_PIN, INPUT);

  stopMove();
  Serial.println("ARDUINO CAR READY");
}

void loop() {
  handleSerialCommands();
  checkCommandTimeout();
}

void handleSerialCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serial_buffer.length() > 0) {
        processSerialCommand(serial_buffer);
        serial_buffer = "";
      }
    } else {
      serial_buffer += c;
      if (serial_buffer.length() > 64) {
        serial_buffer = "";
      }
    }
  }
}

void processSerialCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "STOP" || cmd == "S") {
    stopMove();
    serial_command_active = false;
    Serial.println("OK: STOPPED");
    return;
  }

  if (cmd == "FORWARD" || cmd == "F") {
    moveForward(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: FORWARD");
    return;
  }

  if (cmd == "BACKWARD" || cmd == "B") {
    moveBackward(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: BACKWARD");
    return;
  }

  if (cmd == "LEFT" || cmd == "L") {
    turnLeft(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: LEFT");
    return;
  }

  if (cmd == "RIGHT" || cmd == "R") {
    turnRight(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: RIGHT");
    return;
  }

  if (cmd == "FORWARD_LEFT" || cmd == "FL") {
    moveLeft(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: FORWARD_LEFT");
    return;
  }

  if (cmd == "FORWARD_RIGHT" || cmd == "FR") {
    moveRight(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: FORWARD_RIGHT");
    return;
  }

  if (cmd == "BACKWARD_LEFT" || cmd == "BL") {
    backLeft(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: BACKWARD_LEFT");
    return;
  }

  if (cmd == "BACKWARD_RIGHT" || cmd == "BR") {
    backRight(speed);
    serial_command_active = true;
    last_command_time = millis();
    Serial.println("OK: BACKWARD_RIGHT");
    return;
  }

  if (cmd == "+" || cmd == "SPEED_UP") {
    speed += 25;
    if (speed > 250) speed = 250;
    Serial.println("OK: SPEED " + String(speed));
    return;
  }

  if (cmd == "-" || cmd == "SPEED_DOWN") {
    speed -= 25;
    if (speed < 0) speed = 0;
    Serial.println("OK: SPEED " + String(speed));
    return;
  }

  if (cmd.startsWith("SPEED:")) {
    int new_speed = cmd.substring(6).toInt();
    if (new_speed >= 0 && new_speed <= 250) {
      speed = new_speed;
      Serial.println("OK: SPEED " + String(speed));
    } else {
      Serial.println("ERROR: SPEED MUST BE 0-250");
    }
    return;
  }

  if (cmd.startsWith("TIMED:")) {
    int comma = cmd.indexOf(',');
    if (comma > 0) {
      String move_cmd = cmd.substring(6, comma);
      int duration = cmd.substring(comma + 1).toInt();
      if (duration > 0 && duration <= 10000) {
        executeTimedCommand(move_cmd, duration);
        return;
      }
    }
    Serial.println("ERROR: USE TIMED:CMD,MILLIS");
    return;
  }

  if (cmd == "STATUS") {
    Serial.println("STATUS: SPEED=" + String(speed) + ", ACTIVE=" + String(serial_command_active ? "1" : "0"));
    return;
  }

  if (cmd == "SENSORS" || cmd == "IR") {
    int leftVal = analogRead(IR_LEFT_PIN);
    int rightVal = analogRead(IR_RIGHT_PIN);
    bool wall = isWallDetected();
    Serial.println("IR: LEFT=" + String(leftVal) + " RIGHT=" + String(rightVal) + " THRESHOLD=" + String(IR_THRESHOLD) + " WALL=" + String(wall ? "1" : "0"));
    return;
  }

  Serial.println("ERROR: UNKNOWN COMMAND: " + cmd);
}

void executeTimedCommand(String move_cmd, int duration) {
  move_cmd.toUpperCase();
  if (move_cmd == "F" || move_cmd == "FORWARD") {
    moveForward(speed);
  } else if (move_cmd == "B" || move_cmd == "BACKWARD") {
    moveBackward(speed);
  } else if (move_cmd == "L" || move_cmd == "LEFT") {
    turnLeft(speed);
  } else if (move_cmd == "R" || move_cmd == "RIGHT") {
    turnRight(speed);
  } else if (move_cmd == "FL" || move_cmd == "FORWARD_LEFT") {
    moveLeft(speed);
  } else if (move_cmd == "FR" || move_cmd == "FORWARD_RIGHT") {
    moveRight(speed);
  } else if (move_cmd == "BL" || move_cmd == "BACKWARD_LEFT") {
    backLeft(speed);
  } else if (move_cmd == "BR" || move_cmd == "BACKWARD_RIGHT") {
    backRight(speed);
  } else {
    Serial.println("ERROR: UNKNOWN TIMED COMMAND");
    return;
  }
  serial_command_active = true;
  last_command_time = millis();
  Serial.println("OK: TIMED " + move_cmd + " " + String(duration) + "ms");
}

void checkCommandTimeout() {
  if (serial_command_active && (millis() - last_command_time > COMMAND_TIMEOUT)) {
    stopMove();
    serial_command_active = false;
    Serial.println("TIMEOUT: AUTO STOP");
  }
}

bool isWallDetected() {
  int leftVal = analogRead(IR_LEFT_PIN);
  int rightVal = analogRead(IR_RIGHT_PIN);
  return (leftVal > IR_THRESHOLD) && (rightVal > IR_THRESHOLD);
}

void moveForward(int speed) {
  if (isWallDetected()) {
    Serial.println("BLOCKED: Both IR sensors detect obstacle - cannot move");
    stopMove();
    return;
  }
  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);
  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);
}

void moveBackward(int speed) {
  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);
}

void turnRight(int speed) {
  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);
}

void turnLeft(int speed) {
  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);
}

void moveLeft(int speed) {
  if (isWallDetected()) {
    Serial.println("BLOCKED: Both IR sensors detect obstacle - cannot move");
    stopMove();
    return;
  }
  analogWrite(A_1B, 0);
  analogWrite(A_1A, speed);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, 0);
}

void moveRight(int speed) {
  if (isWallDetected()) {
    Serial.println("BLOCKED: Both IR sensors detect obstacle - cannot move");
    stopMove();
    return;
  }
  analogWrite(A_1B, 0);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, speed);
  analogWrite(B_1A, 0);
}

void backLeft(int speed) {
  analogWrite(A_1B, speed);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, 0);
}

void backRight(int speed) {
  analogWrite(A_1B, 0);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, speed);
}

void stopMove() {
  analogWrite(A_1B, 0);
  analogWrite(A_1A, 0);
  analogWrite(B_1B, 0);
  analogWrite(B_1A, 0);
}