const int IN1_PIN = 5;
const int IN2_PIN = 6;
const int IN3_PIN = 9;
const int IN4_PIN = 10;

const int IR_LEFT_PIN = A4;
const int IR_RIGHT_PIN = A5;
const int IR_THRESHOLD = 500;  // IR readings above this value trigger detection

int speed = 250;

bool serial_command_active = false;
bool forward_active = false;
bool translation_active = false;
unsigned long movement_deadline = 0;
bool movement_deadline_active = false;
unsigned long last_wall_check = 0;
const unsigned long WALL_CHECK_INTERVAL = 50;  // Check walls every 50ms
enum AvoidanceState { AVOID_NONE, AVOID_TURN };
AvoidanceState avoidance_state = AVOID_NONE;
unsigned long avoidance_deadline = 0;
bool avoidance_turn_right = true;
bool manual_turn_pending = false;
unsigned long manual_turn_deadline = 0;
const unsigned long MOVE_DURATION_MS = 2000;
// Tune this for the chassis so a pivot turn measures approximately 90 degrees.
const unsigned long TURN_90_DURATION_MS = 500;

char serial_buffer[64];
uint8_t serial_buffer_len = 0;

void setup() {
  Serial.begin(9600);

  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(IN3_PIN, OUTPUT);
  pinMode(IN4_PIN, OUTPUT);
  pinMode(IR_LEFT_PIN, INPUT);
  pinMode(IR_RIGHT_PIN, INPUT);

  stopMove();
  //runStartupMovementTest();
  Serial.println("OK");
}

void runStartupMovementTest() {
  for (int cycle = 0; cycle < 5; cycle++) {
   moveForward(speed);
    delay(2000);

    moveBackward(speed);
    delay(2000);

 turnLeft(speed);
 delay(2000);

  turnRight(speed);
  delay(2000);
  }

  stopMove();
}

void loop() {
 // Serial.println("Looping");
  handleSerialCommands();

  unsigned long now = millis();
  if (movement_deadline_active && (long)(now - movement_deadline) >= 0) {
    movement_deadline_active = false;
    translation_active = false;
    forward_active = false;
    serial_command_active = false;
    stopMove();
  }

  if (manual_turn_pending && (long)(now - manual_turn_deadline) >= 0) {
    manual_turn_pending = false;
    stopMove();
  }

  if (avoidance_state == AVOID_TURN && (long)(now - avoidance_deadline) >= 0) {
    avoidance_state = AVOID_NONE;
    stopMove();
  }

  // Obstacle avoidance may interrupt forward travel only. Side or reverse
  // movement commands must keep the direction explicitly requested.
  monitorWalls();
}

void handleSerialCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serial_buffer_len > 0) {
        serial_buffer[serial_buffer_len] = '\0';
        processSerialCommand(serial_buffer);
        serial_buffer_len = 0;
      }
    } else if (serial_buffer_len < 63) {
      serial_buffer[serial_buffer_len++] = c;
    }
  }
}

bool isMovementCommand(const char* cmd) {
  return strcmp(cmd, "FORWARD") == 0 || strcmp(cmd, "F") == 0 ||
         strcmp(cmd, "BACKWARD") == 0 || strcmp(cmd, "B") == 0 ||
         strcmp(cmd, "LEFT") == 0 || strcmp(cmd, "L") == 0 ||
         strcmp(cmd, "RIGHT") == 0 || strcmp(cmd, "R") == 0 ||
         strcmp(cmd, "FORWARD_LEFT") == 0 || strcmp(cmd, "FL") == 0 ||
         strcmp(cmd, "FORWARD_RIGHT") == 0 || strcmp(cmd, "FR") == 0 ||
         strcmp(cmd, "BACKWARD_LEFT") == 0 || strcmp(cmd, "BL") == 0 ||
         strcmp(cmd, "BACKWARD_RIGHT") == 0 || strcmp(cmd, "BR") == 0 ||
         strncmp(cmd, "TIMED:", 6) == 0;
}

bool isForwardCommand(const char* cmd) {
  if (strcmp(cmd, "FORWARD") == 0 || strcmp(cmd, "F") == 0) {
    return true;
    }
    if (strncmp(cmd, "TIMED:", 6) == 0) {
      const char* timed_direction = cmd + 6;
      return strncmp(timed_direction, "FORWARD,", 8) == 0 ||
             strncmp(timed_direction, "F,", 2) == 0;
    }
    return false;
  }
  
  bool isBackwardCommand(const char* cmd) {
  if (strcmp(cmd, "BACKWARD") == 0 || strcmp(cmd, "B") == 0) {
    return true;
  }
  if (strncmp(cmd, "TIMED:", 6) == 0) {
    const char* timed_direction = cmd + 6;
    return strncmp(timed_direction, "BACKWARD,", 9) == 0 ||
           strncmp(timed_direction, "B,", 2) == 0;
  }
  return false;
}

void processSerialCommand(char* cmd) {
  // Convert to uppercase in place
  for (int i = 0; cmd[i]; i++) {
    if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] -= 32;
  }
  // Keep diagnostics on their own line so the Python serial reader can skip
  // them and parse the command's response reliably.
  Serial.println(String("RX: ") + cmd);
  if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "S") == 0) {
    stopMove();
    forward_active = false;
    translation_active = false;
    movement_deadline_active = false;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    serial_command_active = false;
    Serial.println("OK");
    return;
  }

  // A backward command is an explicit override for forward motion and for an
  // IR avoidance turn. Other direction changes wait until the current action
  // finishes, unless STOP is sent.
  if (isMovementCommand(cmd) &&
      ((forward_active && !isForwardCommand(cmd) && !isBackwardCommand(cmd)) ||
       (avoidance_state == AVOID_TURN && !isBackwardCommand(cmd)))) {
    Serial.println("ERR: FORWARD DIRECTION LOCKED; STOP FIRST");
    return;
  }

  if (strcmp(cmd, "FORWARD") == 0 || strcmp(cmd, "F") == 0) {
    // Translation is explicitly requested and limited to two seconds.
    forward_active = true;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    serial_command_active = false;
    moveForward(speed);
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD") == 0 || strcmp(cmd, "B") == 0) {
    forward_active = false;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    moveBackward(speed);
    serial_command_active = true;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "LEFT") == 0 || strcmp(cmd, "L") == 0) {
    // Pivot approximately 90 degrees once, then stop.
    forward_active = false;
    translation_active = false;
    movement_deadline_active = false;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = true;
    manual_turn_deadline = millis() + TURN_90_DURATION_MS;
    turnLeft(speed);
    serial_command_active = false;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "RIGHT") == 0 || strcmp(cmd, "R") == 0) {
    // Turn once on command, then stop.
    forward_active = false;
    translation_active = false;
    movement_deadline_active = false;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = true;
    manual_turn_deadline = millis() + TURN_90_DURATION_MS;
    turnRight(speed);
    serial_command_active = false;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "FORWARD_LEFT") == 0 || strcmp(cmd, "FL") == 0) {
    forward_active = false;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    moveLeft(speed);
    serial_command_active = true;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "FORWARD_RIGHT") == 0 || strcmp(cmd, "FR") == 0) {
    forward_active = false;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    moveRight(speed);
    serial_command_active = true;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD_LEFT") == 0 || strcmp(cmd, "BL") == 0) {
    forward_active = false;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    backLeft(speed);
    serial_command_active = true;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD_RIGHT") == 0 || strcmp(cmd, "BR") == 0) {
    forward_active = false;
    translation_active = true;
    movement_deadline = millis() + MOVE_DURATION_MS;
    movement_deadline_active = true;
    avoidance_state = AVOID_NONE;
    manual_turn_pending = false;
    backRight(speed);
    serial_command_active = true;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "+") == 0 || strcmp(cmd, "SPEED_UP") == 0) {
    speed += 25;
    if (speed > 250) speed = 250;
    Serial.print("OK ");
    Serial.println(speed);
    return;
  }

  if (strcmp(cmd, "-") == 0 || strcmp(cmd, "SPEED_DOWN") == 0) {
    speed -= 25;
    if (speed < 0) speed = 0;
    Serial.print("OK ");
    Serial.println(speed);
    return;
  }

  if (strncmp(cmd, "SPEED:", 6) == 0) {
    int new_speed = atoi(cmd + 6);
    if (new_speed >= 0 && new_speed <= 250) {
      speed = new_speed;
      Serial.print("OK ");
      Serial.println(speed);
    } else {
      Serial.println("ERR");
    }
    return;
  }

  if (strncmp(cmd, "TIMED:", 6) == 0) {
    char* comma = strchr(cmd + 6, ',');
    if (comma) {
      *comma = '\0';
      char* move_cmd = cmd + 6;
      int duration = atoi(comma + 1);
      if (duration > 0 && duration <= 10000) {
        executeTimedCommand(move_cmd, duration);
        return;
      }
    }
    Serial.println("ERR");
    return;
  }

  if (strcmp(cmd, "STATUS") == 0) {
    Serial.print("OK ");
    Serial.print(speed);
    Serial.print(" ");
    Serial.println((serial_command_active || forward_active || manual_turn_pending ||
                    avoidance_state != AVOID_NONE) ? 1 : 0);
    return;
  }

  if (strcmp(cmd, "SENSORS") == 0 || strcmp(cmd, "IR") == 0) {
    int leftVal = analogRead(IR_LEFT_PIN);
    int rightVal = analogRead(IR_RIGHT_PIN);
    bool wall = isWallDetected();
    Serial.print("OK ");
    Serial.print(leftVal);
    Serial.print(" ");
    Serial.print(rightVal);
    Serial.print(" ");
    Serial.println(wall ? 1 : 0);
    return;
  }

  Serial.println("ERR");
}

void executeTimedCommand(char* move_cmd, int duration) {
  // Convert to uppercase
  for (int i = 0; move_cmd[i]; i++) {
    if (move_cmd[i] >= 'a' && move_cmd[i] <= 'z') move_cmd[i] -= 32;
    Serial.println("Timed Command");
  }
  
  forward_active = false;
  translation_active = false;
  movement_deadline_active = false;
  avoidance_state = AVOID_NONE;
  manual_turn_pending = false;

  if (strcmp(move_cmd, "F") == 0 || strcmp(move_cmd, "FORWARD") == 0) {
    forward_active = true;
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    moveForward(speed);
  } else if (strcmp(move_cmd, "B") == 0 || strcmp(move_cmd, "BACKWARD") == 0) {
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    moveBackward(speed);
  } else if (strcmp(move_cmd, "L") == 0 || strcmp(move_cmd, "LEFT") == 0) {
    manual_turn_pending = true;
    manual_turn_deadline = millis() + TURN_90_DURATION_MS;
    turnLeft(speed);
  } else if (strcmp(move_cmd, "R") == 0 || strcmp(move_cmd, "RIGHT") == 0) {
    manual_turn_pending = true;
    manual_turn_deadline = millis() + TURN_90_DURATION_MS;
    turnRight(speed);
  } else if (strcmp(move_cmd, "FL") == 0 || strcmp(move_cmd, "FORWARD_LEFT") == 0) {
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    moveLeft(speed);
  } else if (strcmp(move_cmd, "FR") == 0 || strcmp(move_cmd, "FORWARD_RIGHT") == 0) {
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    moveRight(speed);
  } else if (strcmp(move_cmd, "BL") == 0 || strcmp(move_cmd, "BACKWARD_LEFT") == 0) {
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    backLeft(speed);
  } else if (strcmp(move_cmd, "BR") == 0 || strcmp(move_cmd, "BACKWARD_RIGHT") == 0) {
    translation_active = true;
    movement_deadline = millis() + min((unsigned long)duration, MOVE_DURATION_MS);
    movement_deadline_active = true;
    backRight(speed);
  } else {
    forward_active = false;
    translation_active = false;
    movement_deadline_active = false;
    serial_command_active = false;
    manual_turn_pending = false;
    stopMove();
    Serial.println("ERR");
    return;
  }
  serial_command_active = translation_active && !forward_active;
  Serial.println("OK");
}

bool isWallDetected() {
  int leftVal = analogRead(IR_LEFT_PIN);
  int rightVal = analogRead(IR_RIGHT_PIN);
  return (leftVal > IR_THRESHOLD) && (rightVal > IR_THRESHOLD);
}

void moveBackward(int speed) {
  // Left motor reverses while right motor moves forward.
  analogWrite(IN1_PIN, speed);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, speed);
}

void turnRight(int speed) {
  analogWrite(IN1_PIN, speed);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, speed);
  analogWrite(IN4_PIN, 0);
}

void moveForward(int speed) {
  // Left motor moves forward while right motor reverses.
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, speed);
  analogWrite(IN3_PIN, speed);
  analogWrite(IN4_PIN, 0);
}

void turnLeft(int speed) {
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, speed);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, speed);
}

void moveLeft(int speed) {
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, speed);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, 0);
}

void moveRight(int speed) {
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, speed);
}

void backLeft(int speed) {
  analogWrite(IN1_PIN, speed);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, 0);
}

void backRight(int speed) {
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, speed);
  analogWrite(IN4_PIN, 0);
}

void stopMove() {
  analogWrite(IN1_PIN, 0);
  analogWrite(IN2_PIN, 0);
  analogWrite(IN3_PIN, 0);
  analogWrite(IN4_PIN, 0);
}

void monitorWalls() {
  // Poll during translation only. Wall avoidance replaces the current move
  // with one 90-degree turn, then stops; it never resumes on its own.
  if (!translation_active || !forward_active || avoidance_state != AVOID_NONE) {
    return;
  }

  unsigned long now = millis();
  if (now - last_wall_check < WALL_CHECK_INTERVAL) {
    return;
  }
  last_wall_check = now;

  int leftVal = analogRead(IR_LEFT_PIN);
  int rightVal = analogRead(IR_RIGHT_PIN);
  bool leftWall = leftVal > IR_THRESHOLD;
  bool rightWall = rightVal > IR_THRESHOLD;

  // Require both sensors to detect an obstacle before interrupting a forward
  // command. A single high reading can be sensor noise and must not steer the
  // car away from the requested direction. When both detect an obstacle, turn
  // away from the stronger reading, then stop and wait for a new command.
  if (!leftWall || !rightWall) {
    return;
  }

  manual_turn_pending = false;
  forward_active = false;
  translation_active = false;
  movement_deadline_active = false;
  serial_command_active = false;
  stopMove();

  if (leftVal > rightVal) {
    avoidance_turn_right = true;
  } else if (rightVal > leftVal) {
    avoidance_turn_right = false;
  } else {
    // Keep exact ties predictable instead of alternating directions.
    avoidance_turn_right = true;
  }

  if (avoidance_turn_right) {
    turnRight(speed);
  } else {
    turnLeft(speed);
  }
  avoidance_state = AVOID_TURN;
  avoidance_deadline = now + TURN_90_DURATION_MS;
}
