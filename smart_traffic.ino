// ==============================================================================
//  SMART ADAPTIVE TRAFFIC CONTROL SYSTEM - ARDUINO UNO CONTROLLER (v5.1)
//  Companion Script : live_test_v8.3.py (9600 baud, Serial ASCII commands)
//  Commands         : '0'-'3' Normal lane switch | '4'-'7' Fast emergency switch
//                     '8' Deep sleep (all LEDs off)
// ==============================================================================

// --- 1. Configuration & Constants ---
const unsigned long BAUDRATE      = 9600;
const int NORMAL_TRANS_DELAY      = 4000;  // 4 s amber clearance (normal)
const int EMERG_TRANS_DELAY       = 3000;  // 3 s amber clearance (emergency)

// --- 2. Pin Mapping (Direct Wiring, 4 Lanes x 3 LEDs) ---
// Analog pin A0 acts as software GND for Lane 4 to fit within Uno digital pins.
const int softwareGND_A0 = A0;

// Index: [0]=Lane 1, [1]=Lane 2, [2]=Lane 3, [3]=Lane 4
const int redPins[] = { 2,  5,  8, 11 };
const int yelPins[] = { 3,  6,  9, 12 };
const int grnPins[] = { 4,  7, 10, 13 };

// --- 3. System State ---
int  currentLane  = 0;      // -1 = Deep Sleep; 0-3 = Active green lane
bool bootSyncDone = false;  // Ensures initial sync with Python on startup

// --- 4. Setup ---
void setup() {
  Serial.begin(BAUDRATE);

  pinMode(softwareGND_A0, OUTPUT);
  digitalWrite(softwareGND_A0, LOW);

  for (int i = 0; i < 4; i++) {
    pinMode(redPins[i], OUTPUT);
    pinMode(yelPins[i], OUTPUT);
    pinMode(grnPins[i], OUTPUT);

    if (i == currentLane) {
      digitalWrite(grnPins[i], HIGH);
      digitalWrite(yelPins[i], LOW);
      digitalWrite(redPins[i], LOW);
    } else {
      digitalWrite(grnPins[i], LOW);
      digitalWrite(yelPins[i], LOW);
      digitalWrite(redPins[i], HIGH);
    }
  }
}

// --- 5. Main Loop ---
void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();

    // Deep Sleep mode: turn off all LEDs
    if (command == '8') {
      turnAllOff();
      currentLane  = -1;
      bootSyncDone = true;
      return;
    }

    int targetLane = -1;
    int transDelay = NORMAL_TRANS_DELAY;

    if (command >= '0' && command <= '3') {
      targetLane = command - '0';
      transDelay = NORMAL_TRANS_DELAY;
    } else if (command >= '4' && command <= '7') {
      targetLane = command - '4';
      transDelay = EMERG_TRANS_DELAY;
    }

    if (targetLane == -1) return;  // Ignore unrecognized bytes (e.g., CR/LF)

    // Force-apply the first startup command from Python even if target == current
    if (!bootSyncDone) {
      forceApplyLane(targetLane);
      bootSyncDone = true;
      return;
    }

    if (targetLane != currentLane) {
      switchToLane(targetLane, transDelay);
    }
  }
}

// --- 6. Hardware Helper Functions ---
void turnAllOff() {
  for (int i = 0; i < 4; i++) {
    digitalWrite(grnPins[i], LOW);
    digitalWrite(yelPins[i], LOW);
    digitalWrite(redPins[i], LOW);
  }
}

void forceApplyLane(int target) {
  for (int i = 0; i < 4; i++) {
    if (i == target) {
      digitalWrite(grnPins[i], HIGH);
      digitalWrite(yelPins[i], LOW);
      digitalWrite(redPins[i], LOW);
    } else {
      digitalWrite(grnPins[i], LOW);
      digitalWrite(yelPins[i], LOW);
      digitalWrite(redPins[i], HIGH);
    }
  }
  currentLane = target;
}

void switchToLane(int target, int delayTime) {
  // Instant wake-up from Deep Sleep (no amber phase needed)
  if (currentLane == -1) {
    forceApplyLane(target);
    return;
  }

  // Standard transition with amber safety clearance
  digitalWrite(grnPins[currentLane], LOW);
  digitalWrite(yelPins[currentLane], HIGH);
  delay(delayTime);

  digitalWrite(yelPins[currentLane], LOW);
  digitalWrite(redPins[currentLane], HIGH);

  digitalWrite(redPins[target], LOW);
  digitalWrite(grnPins[target], HIGH);

  currentLane = target;
}
