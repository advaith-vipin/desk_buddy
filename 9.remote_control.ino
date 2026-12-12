const int A_1A = 6;  // Motor A In1
const int A_1B = 5;  // Motor A In2
const int B_1A = 10; // Motor B In3
const int B_1B = 9;  // Motor B In4

const int IR_LEFT_PIN = A4;
const int IR_RIGHT_PIN = A5;

int speed = 250;
unsigned long movement_start_delay = 150;

unsigned long last_command_time = 0;
const unsigned long COMMAND_TIMEOUT = 4294967295;
bool serial_command_active = false;
bool is_timed_move = false;
char current_movement[16] = "";

bool auto_avoid_enabled = false;
unsigned long last_wall_check = 0;
const unsigned long WALL_CHECK_INTERVAL = 20;

int ir_left_threshold = 800;
int ir_right_threshold = 800;
int ir_hysteresis = 100;

int ir_left_filtered = 0;
int ir_right_filtered = 0;
const float IR_FILTER_ALPHA = 0.3;

bool left_wall_active = false;
bool right_wall_active = false;
unsigned long last_turn_start = 0;
const unsigned long TURN_DURATION = 400;
const unsigned long BACKUP_DURATION = 300;
const unsigned long MIN_TURN_INTERVAL = 1500;
const unsigned long RECOVERY_COOLDOWN = 1000;

enum AvoidState {
  AVOID_NONE,
  AVOID_BACKUP,
  AVOID_TURN_LEFT,
  AVOID_TURN_RIGHT,
  AVOID_RECOVER
};
AvoidState avoid_state = AVOID_NONE;
bool was_moving_forward = false;
unsigned long last_recovery_time = 0;

bool motor_swapped = false;
bool ir_digital_mode = false;
unsigned long last_sensor_print = 0;
bool sensor_stream_enabled = false;

char serial_buffer[64];
uint8_t serial_buffer_len = 0;

void setup() {
  Serial.begin(9600);

  pinMode(A_1A, OUTPUT);
  pinMode(A_1B, OUTPUT);
  pinMode(B_1A, OUTPUT);
  pinMode(B_1B, OUTPUT);

  if (ir_digital_mode) {
    pinMode(IR_LEFT_PIN, INPUT_PULLUP);
    pinMode(IR_RIGHT_PIN, INPUT_PULLUP);
  } else {
    pinMode(IR_LEFT_PIN, INPUT);
    pinMode(IR_RIGHT_PIN, INPUT);
  }

  ir_left_filtered = readIRSensor(IR_LEFT_PIN);
  ir_right_filtered = readIRSensor(IR_RIGHT_PIN);

  stopMove();
  Serial.println("OK");
  Serial.println("Commands: FORWARD, BACKWARD, LEFT, RIGHT, STOP, SENSORS, MOTOR_TEST, MOTOR_SWAP, IR_DIGITAL, IR_ANALOG, AVOID_ON, AVOID_OFF, IR_THRESH:<val>");
}

void loop() {
  handleSerialCommands();
  
  if (serial_command_active && !is_timed_move) {
    checkCommandTimeout();
  }
  
  updateIRSensors();
  
  if (sensor_stream_enabled && millis() - last_sensor_print > 100) {
    last_sensor_print = millis();
    printSensorReadings();
  }
  
  if (auto_avoid_enabled && serial_command_active && isMovingForward()) {
    handleWallAvoidance();
  }
  
  if (avoid_state != AVOID_NONE) {
    processAvoidance();
  }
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

void processSerialCommand(char* cmd) {
  for (int i = 0; cmd[i]; i++) {
    if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] -= 32;
  }

  if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "S") == 0) {
    stopMove();
    serial_command_active = false;
    is_timed_move = false;
    current_movement[0] = '\0';
    avoid_state = AVOID_NONE;
    left_wall_active = false;
    right_wall_active = false;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "FORWARD") == 0 || strcmp(cmd, "F") == 0) {
    moveForward(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "FORWARD");
    was_moving_forward = true;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD") == 0 || strcmp(cmd, "B") == 0) {
    moveBackward(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "BACKWARD");
    was_moving_forward = false;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "LEFT") == 0 || strcmp(cmd, "L") == 0) {
    turnLeft(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "LEFT");
    was_moving_forward = false;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "RIGHT") == 0 || strcmp(cmd, "R") == 0) {
    turnRight(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "RIGHT");
    was_moving_forward = false;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "FORWARD_LEFT") == 0 || strcmp(cmd, "FL") == 0) {
    moveLeft(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "FORWARD_LEFT");
    was_moving_forward = true;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "FORWARD_RIGHT") == 0 || strcmp(cmd, "FR") == 0) {
    moveRight(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "FORWARD_RIGHT");
    was_moving_forward = true;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD_LEFT") == 0 || strcmp(cmd, "BL") == 0) {
    backLeft(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "BACKWARD_LEFT");
    was_moving_forward = false;
    avoid_state = AVOID_NONE;
    Serial.println("OK");
    return;
  }

  if (strcmp(cmd, "BACKWARD_RIGHT") == 0 || strcmp(cmd, "BR") == 0) {
    backRight(speed);
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "BACKWARD_RIGHT");
    was_moving_forward = false;
    avoid_state = AVOID_NONE;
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
    Serial.println(serial_command_active ? 1 : 0);
    return;
  }

  if (strcmp(cmd, "SENSORS") == 0 || strcmp(cmd, "IR") == 0) {
    printSensorReadings();
    return;
  }

  if (strcmp(cmd, "SENSORS_STREAM") == 0) {
    sensor_stream_enabled = !sensor_stream_enabled;
    Serial.print("OK SENSOR_STREAM ");
    Serial.println(sensor_stream_enabled ? "ON" : "OFF");
    return;
  }

  if (strcmp(cmd, "MOTOR_TEST") == 0) {
    runMotorTest();
    return;
  }

  if (strcmp(cmd, "MOTOR_SWAP") == 0) {
    motor_swapped = !motor_swapped;
    Serial.print("OK MOTOR_SWAP ");
    Serial.println(motor_swapped ? "ON (A=right, B=left)" : "OFF (A=left, B=right)");
    return;
  }

  if (strcmp(cmd, "IR_DIGITAL") == 0) {
    ir_digital_mode = true;
    pinMode(IR_LEFT_PIN, INPUT_PULLUP);
    pinMode(IR_RIGHT_PIN, INPUT_PULLUP);
    Serial.println("OK IR_DIGITAL mode enabled (INPUT_PULLUP)");
    return;
  }

  if (strcmp(cmd, "IR_ANALOG") == 0) {
    ir_digital_mode = false;
    pinMode(IR_LEFT_PIN, INPUT);
    pinMode(IR_RIGHT_PIN, INPUT);
    Serial.println("OK IR_ANALOG mode enabled (INPUT)");
    return;
  }

  if (strncmp(cmd, "IR_THRESH:", 10) == 0) {
    int val = atoi(cmd + 10);
    if (val >= 0 && val <= 1023) {
      ir_left_threshold = val;
      ir_right_threshold = val;
      Serial.print("OK THRESHOLD ");
      Serial.println(val);
    } else {
      Serial.println("ERR");
    }
    return;
  }

  if (strncmp(cmd, "MOVE_DELAY:", 11) == 0) {
    int val = atoi(cmd + 11);
    if (val >= 0 && val <= 1000) {
      movement_start_delay = val;
      Serial.print("OK MOVE_DELAY ");
      Serial.println(val);
    } else {
      Serial.println("ERR");
    }
    return;
  }

  if (strncmp(cmd, "IR_LEFT_THRESH:", 15) == 0) {
    int val = atoi(cmd + 15);
    if (val >= 0 && val <= 1023) {
      ir_left_threshold = val;
      Serial.print("OK LEFT_THRESH ");
      Serial.println(val);
    } else {
      Serial.println("ERR");
    }
    return;
  }

  if (strncmp(cmd, "IR_RIGHT_THRESH:", 16) == 0) {
    int val = atoi(cmd + 16);
    if (val >= 0 && val <= 1023) {
      ir_right_threshold = val;
      Serial.print("OK RIGHT_THRESH ");
      Serial.println(val);
    } else {
      Serial.println("ERR");
    }
    return;
  }

  if (strcmp(cmd, "AVOID_ON") == 0) {
    auto_avoid_enabled = true;
    Serial.println("OK AVOID ON");
    return;
  }

  if (strcmp(cmd, "AVOID_OFF") == 0) {
    auto_avoid_enabled = false;
    avoid_state = AVOID_NONE;
    Serial.println("OK AVOID OFF");
    return;
  }

  if (strcmp(cmd, "AUTONOMOUS") == 0 || strcmp(cmd, "AUTO") == 0) {
    auto_avoid_enabled = true;
    serial_command_active = true;
    is_timed_move = false;
    strcpy(current_movement, "FORWARD");
    was_moving_forward = true;
    avoid_state = AVOID_NONE;
    Serial.println("OK AUTONOMOUS STARTED");
    moveForward(speed);
    return;
  }

  Serial.println("ERR");
}

void executeTimedCommand(char* move_cmd, int duration) {
  for (int i = 0; move_cmd[i]; i++) {
    if (move_cmd[i] >= 'a' && move_cmd[i] <= 'z') move_cmd[i] -= 32;
  }
  
  if (strcmp(move_cmd, "F") == 0 || strcmp(move_cmd, "FORWARD") == 0) {
    moveForward(speed);
  } else if (strcmp(move_cmd, "B") == 0 || strcmp(move_cmd, "BACKWARD") == 0) {
    moveBackward(speed);
  } else if (strcmp(move_cmd, "L") == 0 || strcmp(move_cmd, "LEFT") == 0) {
    turnLeft(speed);
  } else if (strcmp(move_cmd, "R") == 0 || strcmp(move_cmd, "RIGHT") == 0) {
    turnRight(speed);
  } else if (strcmp(move_cmd, "FL") == 0 || strcmp(move_cmd, "FORWARD_LEFT") == 0) {
    moveLeft(speed);
  } else if (strcmp(move_cmd, "FR") == 0 || strcmp(move_cmd, "FORWARD_RIGHT") == 0) {
    moveRight(speed);
  } else if (strcmp(move_cmd, "BL") == 0 || strcmp(move_cmd, "BACKWARD_LEFT") == 0) {
    backLeft(speed);
  } else if (strcmp(move_cmd, "BR") == 0 || strcmp(move_cmd, "BACKWARD_RIGHT") == 0) {
    backRight(speed);
  } else {
    Serial.println("ERR");
    return;
  }
  serial_command_active = true;
  is_timed_move = true;
  last_command_time = millis();
  Serial.println("OK");
}

void checkCommandTimeout() {
  if (is_timed_move && (millis() - last_command_time > COMMAND_TIMEOUT)) {
    stopMove();
    serial_command_active = false;
    is_timed_move = false;
    Serial.println("TIMEOUT: AUTO STOP");
  }
}

int readIRSensor(int pin) {
  if (ir_digital_mode) {
    return digitalRead(pin) == HIGH ? 1023 : 0;
  } else {
    return analogRead(pin);
  }
}

void updateIRSensors() {
  unsigned long now = millis();
  if (now - last_wall_check < WALL_CHECK_INTERVAL) {
    return;
  }
  last_wall_check = now;

  int leftRaw = readIRSensor(IR_LEFT_PIN);
  int rightRaw = readIRSensor(IR_RIGHT_PIN);

  ir_left_filtered = (int)(IR_FILTER_ALPHA * leftRaw + (1.0 - IR_FILTER_ALPHA) * ir_left_filtered);
  ir_right_filtered = (int)(IR_FILTER_ALPHA * rightRaw + (1.0 - IR_FILTER_ALPHA) * ir_right_filtered);

  bool leftDetected = false;
  bool rightDetected = false;

  if (!left_wall_active && ir_left_filtered > ir_left_threshold) {
    leftDetected = true;
  } else if (left_wall_active && ir_left_filtered < (ir_left_threshold - ir_hysteresis)) {
    leftDetected = false;
  } else {
    leftDetected = left_wall_active;
  }

  if (!right_wall_active && ir_right_filtered > ir_right_threshold) {
    rightDetected = true;
  } else if (right_wall_active && ir_right_filtered < (ir_right_threshold - ir_hysteresis)) {
    rightDetected = false;
  } else {
    rightDetected = right_wall_active;
  }

  left_wall_active = leftDetected;
  right_wall_active = rightDetected;
}

void printSensorReadings() {
  int leftRaw = readIRSensor(IR_LEFT_PIN);
  int rightRaw = readIRSensor(IR_RIGHT_PIN);
  
  if (ir_digital_mode) {
    Serial.print("Left IR: ");
    Serial.print(leftRaw == 1023 ? "HIGH" : "LOW");
    Serial.print(" | Right IR: ");
    Serial.println(rightRaw == 1023 ? "HIGH" : "LOW");
  } else {
    Serial.print("Left IR: ");
    Serial.print(leftRaw);
    Serial.print(" (filt: ");
    Serial.print(ir_left_filtered);
    Serial.print(", thresh: ");
    Serial.print(ir_left_threshold);
    Serial.print(", wall: ");
    Serial.print(left_wall_active ? "YES" : "NO");
    Serial.print(") | Right IR: ");
    Serial.print(rightRaw);
    Serial.print(" (filt: ");
    Serial.print(ir_right_filtered);
    Serial.print(", thresh: ");
    Serial.print(ir_right_threshold);
    Serial.print(", wall: ");
    Serial.print(right_wall_active ? "YES" : "NO");
    Serial.println(")");
  }
}

void runMotorTest() {
  Serial.println("MOTOR TEST START");
  Serial.println("Testing Motor A (pins 5,6)...");
  Serial.println("A forward...");
  setMotorA(1, 200);
  delay(1000);
  stopMove();
  delay(500);
  Serial.println("A backward...");
  setMotorA(-1, 200);
  delay(1000);
  stopMove();
  delay(500);
  
  Serial.println("Testing Motor B (pins 9,10)...");
  Serial.println("B forward...");
  setMotorB(1, 200);
  delay(1000);
  stopMove();
  delay(500);
  Serial.println("B backward...");
  setMotorB(-1, 200);
  delay(1000);
  stopMove();
  
  Serial.println("MOTOR TEST COMPLETE");
}

bool isMovingForward() {
  return serial_command_active && (
    strcmp(current_movement, "FORWARD") == 0 ||
    strcmp(current_movement, "FORWARD_LEFT") == 0 ||
    strcmp(current_movement, "FORWARD_RIGHT") == 0
  );
}

void handleWallAvoidance() {
  if (avoid_state != AVOID_NONE) {
    return;
  }

  unsigned long now = millis();
  if (now - last_turn_start < MIN_TURN_INTERVAL) {
    return;
  }
  if (now - last_recovery_time < RECOVERY_COOLDOWN) {
    return;
  }

  if (left_wall_active && right_wall_active) {
    startAvoidance(AVOID_BACKUP);
  } else if (left_wall_active) {
    startAvoidance(AVOID_TURN_RIGHT);
  } else if (right_wall_active) {
    startAvoidance(AVOID_TURN_LEFT);
  }
}

void startAvoidance(AvoidState newState) {
  avoid_state = newState;
  last_turn_start = millis();
  
  switch (newState) {
    case AVOID_BACKUP:
      moveBackward(speed);
      break;
    case AVOID_TURN_LEFT:
      turnLeft(speed);
      break;
    case AVOID_TURN_RIGHT:
      turnRight(speed);
      break;
    default:
      break;
  }
}

void processAvoidance() {
  unsigned long now = millis();
  unsigned long elapsed = now - last_turn_start;

  switch (avoid_state) {
    case AVOID_BACKUP:
      if (elapsed >= BACKUP_DURATION) {
        avoid_state = AVOID_TURN_RIGHT;
        last_turn_start = now;
        turnRight(speed);
      }
      break;

    case AVOID_TURN_LEFT:
      if (elapsed >= TURN_DURATION) {
        avoid_state = AVOID_RECOVER;
        last_turn_start = now;
      }
      break;

    case AVOID_TURN_RIGHT:
      if (elapsed >= TURN_DURATION) {
        avoid_state = AVOID_RECOVER;
        last_turn_start = now;
      }
      break;

    case AVOID_RECOVER:
      if (elapsed >= 100) {
        if (!left_wall_active && !right_wall_active) {
          avoid_state = AVOID_NONE;
          last_recovery_time = now;
          if (was_moving_forward && serial_command_active) {
            moveForward(speed);
          }
        }
      }
      break;

    default:
      avoid_state = AVOID_NONE;
      break;
  }
}

void setMotorA(int dir, int spd) {
  if (motor_swapped) {
    setMotorPins(B_1A, B_1B, dir, spd);
  } else {
    setMotorPins(A_1A, A_1B, dir, spd);
  }
}

void setMotorB(int dir, int spd) {
  if (motor_swapped) {
    setMotorPins(A_1A, A_1B, dir, spd);
  } else {
    setMotorPins(B_1A, B_1B, dir, spd);
  }
}

void setMotorPins(int pin1, int pin2, int dir, int spd) {
  if (dir > 0) {
    analogWrite(pin1, spd);
    analogWrite(pin2, 0);
  } else if (dir < 0) {
    analogWrite(pin1, 0);
    analogWrite(pin2, spd);
  } else {
    analogWrite(pin1, 0);
    analogWrite(pin2, 0);
  }
}

void applyMovementDelay() {
  if (movement_start_delay > 0) {
    delay(movement_start_delay);
  }
}

void moveForward(int speed) {
  applyMovementDelay();
  setMotorA(1, speed);
  setMotorB(1, speed);
}

void moveBackward(int speed) {
  applyMovementDelay();
  setMotorA(-1, speed);
  setMotorB(-1, speed);
}

void turnRight(int speed) {
  applyMovementDelay();
  setMotorA(-1, speed);
  setMotorB(1, speed);
}

void turnLeft(int speed) {
  applyMovementDelay();
  setMotorA(1, speed);
  setMotorB(-1, speed);
}

void moveLeft(int speed) {
  applyMovementDelay();
  setMotorA(1, speed);
  setMotorB(0, speed);
}

void moveRight(int speed) {
  applyMovementDelay();
  setMotorA(0, speed);
  setMotorB(1, speed);
}

void backLeft(int speed) {
  applyMovementDelay();
  setMotorA(0, speed);
  setMotorB(-1, speed);
}

void backRight(int speed) {
  applyMovementDelay();
  setMotorA(-1, speed);
  setMotorB(0, speed);
}

void stopMove() {
  setMotorA(0, 0);
  setMotorB(0, 0);
}