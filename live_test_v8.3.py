import cv2
import numpy as np
from ultralytics import YOLO
import json
import os
import serial
import time
import math
import threading

# ==============================================================================
#  INTELLIGENT TRAFFIC CONTROL SYSTEM v8.3 (Smart Round-Robin + Density Override)
#  ----------------------------------------------------------------------------
#  - Default: Round-Robin (1 -> 2 -> 3 -> 4)
#  - Override: Jumps to max density ONLY IF diff >= 2 vs. next sequential lane.
#  - Dynamic Fallback: 20s fixed cycle if the camera disconnects.
#  - Ambulance Validation: Filters false positives via aspect ratio & ROI cap.
#  - v8.3 Updates:
#      1. Switched inference to ONNX at full 640x640 resolution (benchmark match).
#      2. Added emergency_active lock to prevent multi-ambulance ping-pong.
#      3. Fixed real AI inference FPS telemetry on the dashboard.
# ==============================================================================

# -- Configuration -------------------------------------------------------------
ARDUINO_PORT         = 'COM3'
MODEL_NAME           = 'Traffic_Model_Best.onnx'
CONFIDENCE           = 0.45
STABILITY_THRESHOLD  = 0.4
MIN_GREEN_TIME       = 6.0
MAX_GREEN_TIME       = 27.0
FIRST_VEHICLE_TIME   = 3.0
EXTRA_VEHICLE_TIME   = 2.0
EMERGENCY_BASE_TIME  = 5.0
STARVATION_LIMIT     = 2

TRANSITION_DELAY     = 3.5
SLEEP_IDLE_THRESHOLD = 2.0
SLEEP_CMD            = 8

# -- Ambulance Validation Filters ----------------------------------------------
# Filter 1: Bounding-box width/height ratio expected for a vehicle
AMB_MIN_ASPECT       = 0.5
AMB_MAX_ASPECT       = 4.0

# Filter 2: Reject oversized false detections (e.g., hands close to camera)
# Any box covering more than 35% of its containing ROI area is ignored
AMB_MAX_ROI_FRACTION = 0.35

# -- Fallback Green Time -------------------------------------------------------
FALLBACK_GREEN_TIME  = 20.0

# -- Performance ---------------------------------------------------------------
INFERENCE_SKIP       = 3
INFERENCE_IMGSZ      = 640

# ==============================================================================
#  DESIGN SYSTEM
# ==============================================================================
C_BG         = (18,  14,  28)
C_PANEL      = (25,  20,  42)
C_BORDER     = (55,  45,  80)
C_ACCENT     = (20, 230, 180)
C_ACCENT2    = (80, 200, 255)
C_WARN       = (30, 190, 255)
C_DANGER     = (60,  60, 240)
C_TEXT       = (230, 228, 245)
C_MUTED      = (100,  90, 130)
C_GOLD       = (40, 215, 255)
C_SLEEP      = (70,  65, 100)
C_GLASS      = (30,  25,  50)
C_RESET      = (255, 160,  40)

C_LANE_COLS  = [
    (80,  240, 130),
    (80,  170, 255),
    (210, 120, 255),
    (80,  220, 255),
]

DASH_W, DASH_H   = 1280, 720
CAM_PANEL_W      = 820
PANEL_X          = CAM_PANEL_W + 18
PANEL_W          = DASH_W - PANEL_X - 10


# ==============================================================================
#  DRAWING UTILITIES
# ==============================================================================

def filled_rect(img, x1, y1, x2, y2, color, alpha=1.0):
    if alpha >= 1.0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    else:
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def bordered_rect(img, x1, y1, x2, y2, fill, border, alpha=0.88, thickness=1):
    filled_rect(img, x1, y1, x2, y2, fill, alpha)
    cv2.rectangle(img, (x1, y1), (x2, y2), border, thickness)


def label(img, text, x, y, scale=0.55, color=C_TEXT, thickness=1,
          font=cv2.FONT_HERSHEY_DUPLEX):
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def progress_bar(img, x, y, w, h, pct, fg, bg=(22, 18, 38), radius=3):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    fill_w = max(0, int(w * pct))
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), fg, -1)
        tip_x = min(x + fill_w + 2, x + w)
        cv2.rectangle(img, (tip_x - 3, y - 1), (tip_x, y + h + 1),
                      tuple(min(c + 80, 255) for c in fg), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), C_BORDER, 1)


def dot_indicator(img, cx, cy, r, color, outline=(40, 35, 60)):
    cv2.circle(img, (cx, cy), r + 3, outline, -1)
    cv2.circle(img, (cx, cy), r,     color,   -1)


def draw_scan_lines(img, x1, y1, x2, y2, gap=10):
    overlay = img.copy()
    for y in range(y1, y2, gap):
        cv2.line(overlay, (x1, y), (x2, y), (0, 0, 0), 1)
    cv2.addWeighted(overlay, 0.06, img, 0.94, 0, img)


def corner_marks(img, x1, y1, x2, y2, color, size=12, t=2):
    pts  = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    dirs = [(1, 1),  (-1, 1),  (1, -1), (-1, -1)]
    for (px, py), (dx, dy) in zip(pts, dirs):
        cv2.line(img, (px, py), (px + dx * size, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * size), color, t, cv2.LINE_AA)


def pulsing_ring(img, cx, cy, r, color, t=0.0):
    pulse     = 0.5 + 0.5 * math.sin(t * 3.0)
    radius    = int(r + pulse * 6)
    alpha_val = int(160 * pulse)
    overlay   = img.copy()
    cv2.circle(overlay, (cx, cy), radius, color, 2)
    cv2.addWeighted(overlay, alpha_val / 255.0, img, 1 - alpha_val / 255.0, 0, img)


def draw_grid_bg(img, x1, y1, x2, y2, step=40):
    overlay = img.copy()
    for gx in range(x1, x2, step):
        for gy in range(y1, y2, step):
            cv2.circle(overlay, (gx, gy), 1, (50, 42, 72), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)


def draw_hex_badge(img, cx, cy, r, fill_color, border_color):
    pts = []
    for k in range(6):
        angle = math.radians(60 * k - 30)
        pts.append((int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))))
    pts_arr = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [pts_arr], fill_color)
    cv2.polylines(img, [pts_arr], True, border_color, 1, cv2.LINE_AA)


def draw_signal_icon(img, x, y, state: str, lane_col):
    housing_h = 52
    housing_w = 22
    bordered_rect(img, x, y, x + housing_w, y + housing_h,
                  (18, 14, 28), (55, 45, 80), 1.0, 1)
    dots = [
        (y + 10, (60, 60, 240),  'red'),
        (y + 26, (30, 180, 255), 'amber'),
        (y + 42, (20, 230, 180), 'green'),
    ]
    for dy, active_col, which in dots:
        cx = x + housing_w // 2
        is_on = (state == which)
        col = active_col if is_on else (30, 28, 45)
        if is_on:
            cv2.circle(img, (cx, dy), 8, tuple(max(0, c - 60) for c in col), -1)
        cv2.circle(img, (cx, dy), 6, col, -1)


def calc_green_time(vehicle_count: int) -> float:
    if vehicle_count == 0:
        return MIN_GREEN_TIME
    t = FIRST_VEHICLE_TIME + (vehicle_count - 1) * EXTRA_VEHICLE_TIME
    return max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, t))


# ==============================================================================
#  AMBULANCE GEOMETRIC VALIDATION
# ==============================================================================

def is_valid_ambulance(bx1, by1, bx2, by2, roi_x, roi_y, roi_w, roi_h) -> tuple[bool, str]:
    """
    Validate that an ambulance detection matches realistic vehicle geometry.
    Returns (True, "") if valid, or (False, rejection_reason) otherwise.
    """
    box_w = float(bx2) - float(bx1)
    box_h = float(by2) - float(by1)

    if box_h < 1:
        return False, "ZERO HEIGHT"

    # Filter 1: Aspect ratio check
    aspect = box_w / box_h
    if aspect < AMB_MIN_ASPECT or aspect > AMB_MAX_ASPECT:
        return False, f"ASPECT {aspect:.1f}"

    # Filter 2: Relative area check against containing ROI
    box_area = box_w * box_h
    roi_area = max(1, roi_w * roi_h)
    fraction = box_area / roi_area
    if fraction > AMB_MAX_ROI_FRACTION:
        return False, f"TOO LARGE {fraction:.0%}"

    return True, ""


# ==============================================================================
#  CAMERA BUFFER THREAD
# ==============================================================================

class CameraBuffer:
    def __init__(self, cap: cv2.VideoCapture):
        self._cap     = cap
        self._lock    = threading.Lock()
        ret, frame    = cap.read()
        self._ret     = ret
        self._frame   = frame
        self._stopped = False
        t = threading.Thread(target=self._update, daemon=True)
        t.start()

    def _update(self):
        while not self._stopped:
            ret, frame = self._cap.read()
            with self._lock:
                self._ret   = ret
                self._frame = frame
            time.sleep(0.01)

    def read(self):
        with self._lock:
            if self._ret and self._frame is not None:
                return True, self._frame.copy()
            return False, None

    def stop(self):
        self._stopped = True


# ==============================================================================
#  ARDUINO - SERIAL INTERFACE
# ==============================================================================

try:
    arduino    = serial.Serial(ARDUINO_PORT, 9600, timeout=1)
    print(f"[OK]  Arduino connected on {ARDUINO_PORT}")
    time.sleep(2)
    arduino_ok = True
except Exception:
    print("[WARN] Arduino not found - running in simulation mode.")
    arduino    = None
    arduino_ok = False


def send_arduino(cmd: int):
    if arduino:
        arduino.write(str(cmd).encode())
        print(f"[SERIAL] -> {cmd}")


# ==============================================================================
#  STATE RESET FUNCTION
# ==============================================================================

RESET_READING_DELAY = 2.0


def reset_state():
    global current_green, last_switch, current_duration
    global skip_counts, decision_reason, amb_detect_start
    global system_start, cycle_count, sleeping, all_empty_since
    global signal_states, reset_flash_timer, emergency_active
    global reset_reading_mode, reset_reading_start, reset_reading_counts

    skip_counts       = [0, 0, 0, 0]
    amb_detect_start  = [0.0, 0.0, 0.0, 0.0]
    system_start      = time.time()
    cycle_count       = 0
    sleeping          = False
    emergency_active  = False
    all_empty_since   = 0.0
    reset_flash_timer = time.time()

    reset_reading_mode   = True
    reset_reading_start  = time.time()
    reset_reading_counts = [[] for _ in range(4)]

    current_green    = -1
    current_duration = 0.0
    last_switch      = time.time()
    decision_reason  = "READING LANES...  PLEASE WAIT"
    signal_states    = ['off', 'off', 'off', 'off']

    send_arduino(SLEEP_CMD)
    print("[RESET] Reading mode started - will decide in", RESET_READING_DELAY, "seconds.")


# ==============================================================================
#  MODEL & CAMERA
# ==============================================================================
print(f"[INFO] Loading AI model ({MODEL_NAME}) ...")
model = YOLO(MODEL_NAME, task='detect')

_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
_cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
CAM_X, CAM_Y, CAM_W, CAM_H = 290, 5, 1164, 1075

cam = CameraBuffer(_cap)

# -- Lane ROI Setup ------------------------------------------------------------
CONFIG_FILE = "lanes_rects.json"


def select_lanes():
    ok, img = _cap.read()
    if not ok or img is None:
        print("[ERROR] Camera missing during setup! Using default regions.")
        return [[100, 100, 150, 150], [300, 100, 150, 150],
                [500, 100, 150, 150], [700, 100, 150, 150]]
    crop  = img[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W]
    rects = []
    print("\n[SETUP] Draw each of the 4 lane regions then press ENTER.\n")
    for i in range(4):
        title = f"Lane {i+1} - draw ROI then press ENTER"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 900, 675)
        r = cv2.selectROI(title, crop, fromCenter=False, showCrosshair=True)
        rects.append(list(r))
        cv2.destroyWindow(title)
    return rects


if os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE) as f:
        rects = json.load(f)
        if not rects or len(rects) < 4:
            rects = [[100, 100, 150, 150], [300, 100, 150, 150],
                     [500, 100, 150, 150], [700, 100, 150, 150]]
else:
    rects = select_lanes()
    with open(CONFIG_FILE, 'w') as f:
        json.dump(rects, f)

# -- Initial State -------------------------------------------------------------
current_green     = 0
last_switch       = time.time()
current_duration  = calc_green_time(0)
skip_counts       = [0, 0, 0, 0]
decision_reason   = "SYSTEM INITIALIZING  -  LANE 1 DEFAULT"
amb_detect_start  = [0.0, 0.0, 0.0, 0.0]
system_start      = time.time()
cycle_count       = 0
sleeping          = False
emergency_active  = False
all_empty_since   = 0.0
signal_states     = ['red', 'red', 'red', 'red']
signal_states[0]  = 'green'
reset_flash_timer = 0.0

reset_reading_mode   = False
reset_reading_start  = 0.0
reset_reading_counts = [[] for _ in range(4)]

send_arduino(current_green)

dash_template = np.full((DASH_H, DASH_W, 3), C_BG, dtype=np.uint8)

frame_counter  = 0
cached_results = None
ai_fps         = 0.0

cv2.namedWindow("Traffic AI", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Traffic AI", 1280, 720)
fullscreen = False

print("[READY] System is live")

# ==============================================================================
#  MAIN LOOP
# ==============================================================================
while True:
    ok, frame = cam.read()
    now = time.time()

    is_fallback = False

    # =========================================================================
    # FALLBACK MODE (Triggered if camera disconnects)
    # =========================================================================
    if not ok or frame is None:
        is_fallback = True
        ai_fps      = 0.0
        img = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)

        cv2.putText(img, "CAMERA DISCONNECTED!", (CAM_W // 2 - 280, CAM_H // 2 - 30),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, C_DANGER, 3, cv2.LINE_AA)
        cv2.putText(img, f"DYNAMIC FALLBACK ACTIVATED: {FALLBACK_GREEN_TIME:.0f}s ROUND-ROBIN",
                    (CAM_W // 2 - 320, CAM_H // 2 + 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, C_WARN, 1, cv2.LINE_AA)

        lane_counts = [1, 1, 1, 1]
        raw_amb     = [False, False, False, False]

    else:
        # =====================================================================
        # NORMAL AI MODE
        # =====================================================================
        img = frame[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W]

        frame_counter += 1
        if frame_counter % INFERENCE_SKIP == 0 or cached_results is None:
            t_inf_start = time.perf_counter()
            cached_results = model.predict(
                source=img,
                conf=CONFIDENCE,
                imgsz=INFERENCE_IMGSZ,
                verbose=False
            )
            inf_dt = time.perf_counter() - t_inf_start
            if inf_dt > 0:
                ai_fps = 1.0 / inf_dt

        results = cached_results

        lane_counts = [0, 0, 0, 0]
        raw_amb     = [False, False, False, False]

        for i, (rx, ry, rw, rh) in enumerate(rects):
            rx = max(0, min(rx, CAM_W - 1))
            ry = max(0, min(ry, CAM_H - 1))
            rw = max(1, min(rw, CAM_W - rx))
            rh = max(1, min(rh, CAM_H - ry))

            col      = C_LANE_COLS[i]
            is_green = (i == current_green) and not sleeping
            bdr      = col if is_green else tuple(c // 2 for c in col)
            cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), bdr, 2 if is_green else 1)
            filled_rect(img, rx, ry - 22, rx + 75, ry, col, 0.9)
            cv2.putText(img, f"LANE {i+1}", (rx + 5, ry - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, (10, 10, 10), 1, cv2.LINE_AA)

        for box in results[0].boxes:
            bx1, by1, bx2, by2 = box.xyxy[0]
            cx, cy     = int((bx1 + bx2) / 2), int((by1 + by2) / 2)
            cls_idx    = int(box.cls[0])
            class_name = model.names.get(cls_idx, "unknown").lower()
            conf_score = float(box.conf[0])

            is_amb = (class_name == 'ambulance')

            # Validate ambulance detections before accepting them
            reject_reason = ""
            if is_amb:
                containing_roi = None
                for rx, ry, rw, rh in rects:
                    if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                        containing_roi = (rx, ry, rw, rh)
                        break
                # Fall back to full frame bounds if center is outside all ROIs
                if containing_roi is None:
                    containing_roi = (0, 0, CAM_W, CAM_H)

                valid, reject_reason = is_valid_ambulance(
                    bx1, by1, bx2, by2,
                    containing_roi[0], containing_roi[1],
                    containing_roi[2], containing_roi[3]
                )
                if not valid:
                    is_amb = False
                    class_name = "ignored"

            if class_name == "ignored":
                cv2.rectangle(img, (int(bx1), int(by1)), (int(bx2), int(by2)), C_MUTED, 1)
                cv2.putText(img, f"IGN:{reject_reason}", (int(bx1), int(by1) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_MUTED, 1, cv2.LINE_AA)
                continue

            for i, (rx, ry, rw, rh) in enumerate(rects):
                if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                    if is_amb:
                        raw_amb[i] = True
                    else:
                        lane_counts[i] += 1
                    break

            box_color = C_DANGER if is_amb else C_WARN
            cv2.rectangle(img, (int(bx1), int(by1)), (int(bx2), int(by2)), box_color, 2)
            badge = f"{'AMB' if is_amb else class_name.upper()[:6]}  {conf_score:.0%}"
            cv2.putText(img, badge, (int(bx1), int(by1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_color, 1, cv2.LINE_AA)

    # -- Ambulance Stability Filter --------------------------------------------
    confirmed_amb  = [False] * 4
    amb_status_txt = [""] * 4
    amb_progress   = [0.0] * 4

    for i in range(4):
        if raw_amb[i]:
            if amb_detect_start[i] == 0:
                amb_detect_start[i] = now
            elapsed_amb = now - amb_detect_start[i]
            pct = min(elapsed_amb / STABILITY_THRESHOLD, 1.0)
            amb_progress[i] = pct

            if pct >= 1.0:
                confirmed_amb[i]  = True
                amb_status_txt[i] = "EMERGENCY CONFIRMED"
            else:
                amb_status_txt[i] = f"VERIFYING  {int(pct * 100)}%"
        else:
            amb_detect_start[i] = 0

    # -- Post-ENTER Reading Mode -----------------------------------------------
    if reset_reading_mode:
        for i in range(4):
            reset_reading_counts[i].append(lane_counts[i])

        reading_elapsed = now - reset_reading_start
        reading_pct     = min(reading_elapsed / RESET_READING_DELAY, 1.0)

        if reading_elapsed >= RESET_READING_DELAY:
            reset_reading_mode = False
            avg_counts = [(sum(lst) / len(lst)) if lst else 0.0 for lst in reset_reading_counts]
            total_avg = sum(avg_counts)
            any_amb_reset = any(confirmed_amb)

            if any_amb_reset:
                chosen = next(i for i, a in enumerate(confirmed_amb) if a)
                decision_reason = f"RESET DECISION  -  EMERGENCY! LANE {chosen+1} PRIORITY"
            elif total_avg > 0:
                chosen = max(range(4), key=lambda x: avg_counts[x])
                decision_reason = f"RESET DECISION  -  LANE {chosen+1} HIGHEST DENSITY"
            else:
                sleeping = True
                emergency_active = False
                all_empty_since = 0.0
                decision_reason = "RESET DECISION  -  ALL EMPTY -> DEEP SLEEP"
                signal_states = ['off'] * 4
                send_arduino(SLEEP_CMD)
                chosen = 0

            if not sleeping:
                current_green = chosen
                if is_fallback:
                    current_duration = FALLBACK_GREEN_TIME
                    emergency_active = False
                    decision_reason = f"FALLBACK MODE  -  LANE {current_green+1} ({FALLBACK_GREEN_TIME:.0f}s)"
                elif any_amb_reset:
                    current_duration = EMERGENCY_BASE_TIME + calc_green_time(int(avg_counts[chosen]))
                    emergency_active = True
                else:
                    current_duration = calc_green_time(int(avg_counts[chosen]))
                    emergency_active = False

                last_switch = now
                cycle_count += 1
                signal_states = ['red'] * 4
                signal_states[current_green] = 'green'
                send_arduino(current_green)
        else:
            decision_reason = f"READING LANES...  {RESET_READING_DELAY - reading_elapsed:.1f}s  REMAINING"

    # -- Deep Sleep / Instant Wake-Up ------------------------------------------
    total_vehicles = sum(lane_counts)
    any_ambulance  = any(confirmed_amb)

    if sleeping:
        if total_vehicles > 0 or any_ambulance:
            sleeping = False
            all_empty_since = 0.0

            if any_ambulance:
                wake_lane = next(i for i, a in enumerate(confirmed_amb) if a)
            else:
                wake_lane = max(range(4), key=lambda x: lane_counts[x])

            current_green = wake_lane
            if is_fallback:
                current_duration = FALLBACK_GREEN_TIME
                emergency_active = False
                decision_reason = f"WAKE-UP FALLBACK  -  LANE {current_green + 1} ({FALLBACK_GREEN_TIME:.0f}s)"
            elif any_ambulance:
                current_duration = EMERGENCY_BASE_TIME + calc_green_time(lane_counts[current_green])
                emergency_active = True
                decision_reason = f"WAKE-UP EMERGENCY  -  LANE {current_green + 1} PRIORITY"
            else:
                current_duration = calc_green_time(lane_counts[current_green])
                emergency_active = False
                decision_reason = f"WAKE-UP  -  LANE {current_green + 1} INSTANT GREEN"

            last_switch = now
            cycle_count += 1
            signal_states = ['red'] * 4
            signal_states[current_green] = 'green'
            send_arduino(current_green)
    else:
        if total_vehicles == 0 and not any_ambulance and not is_fallback:
            if all_empty_since == 0.0:
                all_empty_since = now
            elif now - all_empty_since >= SLEEP_IDLE_THRESHOLD:
                sleeping = True
                emergency_active = False
                all_empty_since = 0.0
                decision_reason = "DEEP SLEEP  -  ALL LANES EMPTY"
                signal_states = ['off'] * 4
                send_arduino(SLEEP_CMD)
        else:
            all_empty_since = 0.0

    # -- Decision Engine (Smart Round-Robin + Density Override) ----------------
    if not sleeping and not reset_reading_mode and current_green >= 0:
        elapsed            = now - last_switch
        effective_duration = current_duration + TRANSITION_DELAY
        emergency_handled  = False

        # Release emergency lock only after the active emergency cycle completes
        if emergency_active and elapsed >= effective_duration:
            emergency_active = False

        amb_candidates = [i for i in range(4) if confirmed_amb[i] and i != current_green]

        if not emergency_active and amb_candidates:
            best_amb = max(amb_candidates, key=lambda i: skip_counts[i])
            skip_counts[best_amb] = 0
            current_green         = best_amb
            current_duration      = EMERGENCY_BASE_TIME + calc_green_time(lane_counts[best_amb])
            last_switch           = now
            emergency_active      = True
            n_amb                 = len(amb_candidates)
            decision_reason       = (
                f"MULTI-EMERGENCY: {n_amb} AMBs  -  LANE {best_amb+1} PRIORITY"
                if n_amb > 1 else f"EMERGENCY OVERRIDE  -  LANE {best_amb+1} PRIORITY"
            )
            cycle_count    += 1
            signal_states   = ['red'] * 4
            signal_states[current_green] = 'green'
            send_arduino(current_green)
            emergency_handled = True

        if not emergency_handled and elapsed >= effective_duration:

            for i in range(4):
                if i != current_green and lane_counts[i] > 0:
                    skip_counts[i] += 1

            waiting_lanes = [i for i in range(4) if i != current_green and lane_counts[i] > 0]

            starving_lane = -1
            max_skip      = 0
            for i in waiting_lanes:
                if skip_counts[i] >= STARVATION_LIMIT and skip_counts[i] > max_skip:
                    max_skip      = skip_counts[i]
                    starving_lane = i

            if starving_lane != -1:
                next_lane       = starving_lane
                decision_reason = f"ANTI-STARVATION  -  LANE {next_lane+1} SELECTED"

            elif not waiting_lanes:
                if lane_counts[current_green] > 0:
                    next_lane       = current_green
                    decision_reason = f"STAY GREEN - ONLY LANE {next_lane+1} HAS CARS"
                else:
                    next_lane       = (current_green + 1) % 4
                    decision_reason = "ALL LANES CLEAR  -  ROUND-ROBIN ADVANCE"

            else:
                next_seq = -1
                for offset in range(1, 4):
                    probe = (current_green + offset) % 4
                    if lane_counts[probe] > 0:
                        next_seq = probe
                        break

                max_lane = max(waiting_lanes, key=lambda x: lane_counts[x])

                if next_seq != -1 and max_lane != next_seq:
                    diff = lane_counts[max_lane] - lane_counts[next_seq]
                    if diff >= 2:
                        next_lane = max_lane
                        decision_reason = f"HIGH DENSITY (+{diff} CARS)  -  LANE {next_lane+1} OVERRIDE"
                    else:
                        next_lane = next_seq
                        decision_reason = f"ROUND-ROBIN  -  LANE {next_lane+1} (DIFF < 2)"
                else:
                    next_lane = next_seq
                    decision_reason = f"ROUND-ROBIN  -  LANE {next_lane+1}"

            skip_counts[next_lane] = 0
            current_green          = next_lane

            if is_fallback:
                current_duration = FALLBACK_GREEN_TIME
                decision_reason = f"FALLBACK MODE  -  LANE {current_green+1} ({FALLBACK_GREEN_TIME:.0f}s)"
            else:
                current_duration = calc_green_time(lane_counts[current_green])

            last_switch            = now
            cycle_count           += 1
            signal_states          = ['red'] * 4
            signal_states[current_green] = 'green'
            send_arduino(current_green)

    # ==========================================================================
    #  DASHBOARD - v8.3
    # ==========================================================================
    dash = dash_template.copy()

    cam_view = cv2.resize(img, (CAM_PANEL_W, DASH_H))
    draw_scan_lines(cam_view, 0, 0, CAM_PANEL_W, DASH_H, gap=9)
    dash[0:DASH_H, 0:CAM_PANEL_W] = cam_view

    for k in range(20):
        alpha = 0.04 * (20 - k) / 20
        filled_rect(dash, k, 0, k + 1, DASH_H, C_BG, alpha)
        filled_rect(dash, CAM_PANEL_W - k - 1, 0, CAM_PANEL_W - k, DASH_H, C_BG, alpha)

    reset_flash_age = now - reset_flash_timer
    if reset_flash_age < 0.4:
        flash_alpha = 0.35 * (1.0 - reset_flash_age / 0.4)
        overlay = dash.copy()
        cv2.rectangle(overlay, (0, 0), (CAM_PANEL_W, DASH_H), C_RESET, -1)
        cv2.addWeighted(overlay, flash_alpha, dash, 1 - flash_alpha, 0, dash)

    active_border = C_DANGER if is_fallback else (C_ACCENT if not sleeping else C_SLEEP)
    corner_marks(dash, 5, 5, CAM_PANEL_W - 5, DASH_H - 5, active_border, size=14)

    uptime    = int(now - system_start)
    h, m, s_  = uptime // 3600, (uptime % 3600) // 60, uptime % 60
    rec_pulse = int(200 + 55 * math.sin(now * 2.0))

    cv2.circle(dash, (14, 20), 6, (60, 60, rec_pulse), -1)
    label(dash, f"REC  {h:02d}:{m:02d}:{s_:02d}", 26, 26, 0.44, (180, 180, rec_pulse), 1)

    cv2.line(dash, (CAM_PANEL_W, 0), (CAM_PANEL_W, DASH_H), C_BORDER, 2)
    cv2.line(dash, (CAM_PANEL_W + 1, 0), (CAM_PANEL_W + 1, DASH_H), tuple(c // 3 for c in C_ACCENT), 1)

    draw_grid_bg(dash, PANEL_X, 0, DASH_W, DASH_H, step=38)

    PX = PANEL_X

    label(dash, "INTELLIGENT TRAFFIC", PX, 28, 0.65, C_ACCENT, 2, cv2.FONT_HERSHEY_DUPLEX)
    label(dash, "CONTROL SYSTEM  v8.3", PX, 50, 0.50, C_MUTED, 1)
    cv2.line(dash, (PX, 60), (DASH_W - 10, 60), C_BORDER, 1)
    cv2.line(dash, (PX, 61), (PX + 180, 61), C_ACCENT, 1)

    hw_col  = C_ACCENT if arduino_ok else C_DANGER
    hw_txt  = "HW CONNECTED" if arduino_ok else "SIM MODE"
    bordered_rect(dash, PX, 68, PX + 132, 88,
                  (14, 30, 22) if arduino_ok else (28, 14, 22), hw_col, 0.92)
    label(dash, hw_txt, PX + 8, 83, 0.38, hw_col, 1)

    ai_col = C_DANGER if is_fallback else C_ACCENT2
    ai_txt = "CAM ERROR" if is_fallback else "AI  ONLINE"
    bordered_rect(dash, PX + 138, 68, PX + 248, 88,
                  (30, 14, 22) if is_fallback else (14, 22, 30), ai_col, 0.92)
    label(dash, ai_txt, PX + 144, 83, 0.38, ai_col, 1)

    bordered_rect(dash, PX + 254, 68, PX + 354, 88, (20, 20, 32), C_MUTED, 0.92)
    label(dash, f"CYCLES: {cycle_count}", PX + 260, 83, 0.38, C_MUTED, 1)

    bordered_rect(dash, PX + 360, 68, PX + 460, 88, (16, 16, 30), C_GOLD, 0.92)
    label(dash, f"SKIP:{INFERENCE_SKIP} SZ:{INFERENCE_IMGSZ}", PX + 366, 83, 0.38, C_GOLD, 1)

    y0 = 98
    if reset_reading_mode:
        reading_elapsed = now - reset_reading_start
        reading_pct     = min(reading_elapsed / RESET_READING_DELAY, 1.0)
        time_left_r     = max(0.0, RESET_READING_DELAY - reading_elapsed)

        pulse_r = 0.5 + 0.5 * math.sin(now * 4.0)
        r_fill  = tuple(int(c * (0.12 + 0.06 * pulse_r)) for c in C_RESET)
        bordered_rect(dash, PX, y0, DASH_W - 10, y0 + 82, r_fill, C_RESET, 0.92)

        for dk in range(3):
            pulse_k = 0.5 + 0.5 * math.sin(now * 3.0 + dk * 1.0)
            dot_c   = tuple(int(c * pulse_k) for c in C_RESET)
            cv2.circle(dash, (PX + 22 + dk * 18, y0 + 42), 5, dot_c, -1)

        label(dash, f"READING LANES...  {time_left_r:.1f}s", PX + 70, y0 + 36, 0.72, C_RESET, 2, cv2.FONT_HERSHEY_DUPLEX)
        label(dash, "ANALYZING TRAFFIC - PRIORITY WILL BE ASSIGNED", PX + 70, y0 + 60, 0.42, C_TEXT, 1)
        progress_bar(dash, PX + 70, y0 + 68, PANEL_W - 78, 8, reading_pct, C_RESET)

    elif sleeping:
        bordered_rect(dash, PX, y0, DASH_W - 10, y0 + 82, (14, 12, 26), C_SLEEP, 0.92)
        for dk in range(3):
            pulse_k = 0.5 + 0.5 * math.sin(now * 2.0 + dk * 1.2)
            dot_col = tuple(int(c * pulse_k) for c in C_SLEEP)
            cv2.circle(dash, (PX + 22 + dk * 18, y0 + 42), 5, dot_col, -1)

        label(dash, "DEEP SLEEP MODE", PX + 70, y0 + 36, 0.75, C_SLEEP, 2, cv2.FONT_HERSHEY_DUPLEX)
        label(dash, "ALL LEDS OFF  -  AWAITING VEHICLE DETECTION", PX + 70, y0 + 60, 0.42, C_MUTED, 1)

    elif current_green >= 0:
        lane_col = C_LANE_COLS[current_green]
        bordered_rect(dash, PX, y0, DASH_W - 10, y0 + 82, (12, 26, 20), lane_col, 0.92)
        corner_marks(dash, PX, y0, DASH_W - 10, y0 + 82, lane_col, size=8)
        draw_signal_icon(dash, PX + 8, y0 + 6, 'green', lane_col)
        pulsing_ring(dash, PX + 54, y0 + 26, 14, lane_col, now)
        dot_indicator(dash, PX + 54, y0 + 26, 10, lane_col)

        label(dash, f"ACTIVE  LANE {current_green + 1}", PX + 76, y0 + 30, 0.78, C_TEXT, 2, cv2.FONT_HERSHEY_DUPLEX)

        elapsed   = now - last_switch
        eff_dur   = current_duration + TRANSITION_DELAY
        time_left = max(0.0, eff_dur - elapsed)
        pct_time  = time_left / eff_dur if eff_dur > 0 else 0

        if elapsed < current_duration:
            phase_col = C_ACCENT
            phase_txt = f"GREEN  {current_duration:.0f}s  +  TRANS {TRANSITION_DELAY:.0f}s  |  {time_left:.1f}s LEFT"
        else:
            phase_col = C_GOLD
            phase_txt = f"TRANSITION / AMBER  |  {time_left:.1f}s REMAINING"

        label(dash, phase_txt, PX + 76, y0 + 56, 0.40, phase_col, 1)
        progress_bar(dash, PX + 76, y0 + 66, PANEL_W - 84, 10, pct_time, phase_col)

    y0 = 196
    bordered_rect(dash, PX, y0, DASH_W - 10, y0 + 44, (16, 14, 32), C_BORDER, 0.92)
    draw_hex_badge(dash, PX + 16, y0 + 22, 10,
                   (30, 28, 50) if not is_fallback else (50, 20, 20),
                   C_GOLD if not is_fallback else C_DANGER)
    label(dash, "DECISION ENGINE", PX + 32, y0 + 16, 0.40, C_MUTED, 1)
    label(dash, decision_reason, PX + 32, y0 + 36, 0.52, C_GOLD if not is_fallback else C_WARN, 1)

    y0 = 256
    label(dash, "LANE  ANALYTICS", PX, y0 + 2, 0.52, C_TEXT, 1, cv2.FONT_HERSHEY_DUPLEX)
    cv2.line(dash, (PX, y0 + 14), (DASH_W - 10, y0 + 14), C_BORDER, 1)

    total_vehs = max(1, sum(lane_counts))
    card_h     = 108
    card_gap   = 2

    for i in range(4):
        ly       = y0 + 20 + i * (card_h + card_gap)
        col      = C_LANE_COLS[i]
        is_green = (i == current_green) and not sleeping and not reset_reading_mode and current_green >= 0

        bg_fill = (14, 28, 20) if is_green else (16, 14, 28)
        border  = col if is_green else C_BORDER
        bordered_rect(dash, PX, ly, DASH_W - 10, ly + card_h - 2, bg_fill, border, 0.90, 1)

        if is_green:
            cv2.rectangle(dash, (PX, ly), (PX + 4, ly + card_h - 2), C_ACCENT, -1)

        sig_state = 'green' if is_green else 'off'
        draw_signal_icon(dash, PX + 8, ly + (card_h // 2) - 28, sig_state, col)

        dot_indicator(dash, PX + 38, ly + 22, 7, col)
        label(dash, f"LANE {i + 1}", PX + 50, ly + 28, 0.58, C_TEXT, 1, cv2.FONT_HERSHEY_DUPLEX)

        vc_text = "ERR" if is_fallback else str(lane_counts[i])
        label(dash, vc_text, PX + 50, ly + 60, 0.88, col if not is_fallback else C_DANGER, 2, cv2.FONT_HERSHEY_DUPLEX)

        vc_w = len(vc_text) * 13
        label(dash, "VEHICLES" if not is_fallback else "OFFLINE", PX + 52 + vc_w, ly + 60, 0.36, C_MUTED, 1)

        calc_t = FALLBACK_GREEN_TIME if is_fallback else calc_green_time(lane_counts[i])
        label(dash, f"EST: {calc_t:.0f}s", PX + 52 + vc_w + 74, ly + 60, 0.36, C_MUTED, 1)

        if confirmed_amb[i]:
            label(dash, "!!! AMB PRIORITY !!!", PX + 52 + vc_w + 160, ly + 60, 0.36, C_DANGER, 1)

        density  = 0.25 if is_fallback else (lane_counts[i] / total_vehs)
        bar_x    = PX + 130
        bar_y    = ly + 16
        bar_w    = PANEL_W - 140
        progress_bar(dash, bar_x, bar_y, bar_w, 12, density, col if not is_fallback else C_WARN)

        if amb_status_txt[i]:
            status_col = C_DANGER if "CONFIRMED" in amb_status_txt[i] else C_WARN
            label(dash, f"  {amb_status_txt[i]}", bar_x, ly + 50, 0.42, status_col, 1)
            progress_bar(dash, bar_x, ly + 56, bar_w, 5, amb_progress[i], status_col)
        else:
            label(dash, f"WAIT CYCLES: {skip_counts[i]}", bar_x, ly + 50, 0.40, C_MUTED, 1)

        bx = DASH_W - 72
        if reset_reading_mode:
            pulse_r2 = int(100 + 80 * math.sin(now * 3.0))
            filled_rect(dash, bx, ly + 10, bx + 58, ly + 30, (30, 18, 5), 0.95)
            label(dash, "READ", bx + 6, ly + 25, 0.37, C_RESET, 1)
            cv2.rectangle(dash, (bx, ly + 10), (bx + 58, ly + 30), (0, pulse_r2 // 3, pulse_r2), 1)

        elif sleeping:
            filled_rect(dash, bx, ly + 10, bx + 58, ly + 30, (22, 20, 38), 0.95)
            label(dash, "SLEEP", bx + 4, ly + 25, 0.37, C_SLEEP, 1)

        elif is_green:
            filled_rect(dash, bx, ly + 10, bx + 58, ly + 30, (0, 80, 40), 0.95)
            label(dash, "GREEN", bx + 4, ly + 25, 0.37, (60, 255, 140), 1)
            pulse_a = int(100 + 80 * math.sin(now * 4.0))
            cv2.rectangle(dash, (bx, ly + 10), (bx + 58, ly + 30), (0, pulse_a, 80), 1)

        else:
            filled_rect(dash, bx, ly + 10, bx + 58, ly + 30, (24, 22, 40), 0.95)
            label(dash, " IDLE", bx + 4, ly + 25, 0.37, C_MUTED, 1)

    cv2.line(dash, (PX, DASH_H - 46), (DASH_W - 10, DASH_H - 46), C_BORDER, 1)
    label(dash, "[Q] QUIT", PX, DASH_H - 30, 0.38, C_MUTED, 1)
    label(dash, "[F] FULLSCREEN", PX + 75, DASH_H - 30, 0.38, C_MUTED, 1)
    label(dash, "[R] RESET LANES", PX + 195, DASH_H - 30, 0.38, C_MUTED, 1)
    label(dash, "[ENTER] SYSTEM RESET", PX + 325, DASH_H - 30, 0.38, C_RESET, 1)

    label(dash, f"AI FPS: {ai_fps:.1f}", DASH_W - 95, DASH_H - 12, 0.38, C_MUTED, 1)
    label(dash, "v8.3 - ONNX 640 | AMB LOCK | 20s FALLBACK",
          PX, DASH_H - 12, 0.34, (50, 45, 70), 1)

    cv2.imshow("Traffic AI", dash)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('f'):
        fullscreen = not fullscreen
        prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty("Traffic AI", cv2.WND_PROP_FULLSCREEN, prop)

    elif key == ord('r'):
        if os.path.exists(CONFIG_FILE):
            os.remove(CONFIG_FILE)
        print("[INFO] Lane config cleared. Restart to re-draw lanes.")
        break

    elif key == 13:
        reset_state()

# -- Cleanup -------------------------------------------------------------------
cam.stop()
if arduino:
    arduino.close()
_cap.release()
cv2.destroyAllWindows()
print("[DONE] Session ended.")