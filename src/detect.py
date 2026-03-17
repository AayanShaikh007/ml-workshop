"""
=============================================================
  Driver Drowsiness Detection — Real-Time Webcam Script
  IEEE ML Workshop
=============================================================
  Requirements: Trained model at models/drowsiness_model.keras
  Usage       : python src/detect.py
  Controls    : Press Q to quit
=============================================================
  Face detection: OpenCV Haar Cascade (built-in, no download needed)
=============================================================
"""

import sys
import time
import pathlib
import threading
import collections

import cv2
import numpy as np
import tensorflow as tf

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH           = pathlib.Path("models/drowsiness_model.keras")
IMG_SIZE             = (227, 227)
CONFIDENCE_THRESHOLD = 0.50       # sigmoid < threshold → Drowsy (class 0)
DROWSY_FRAME_LIMIT   = 40         # consecutive "Drowsy" frames → trigger alarm (~1.5s at 30fps)
SMOOTHING_WINDOW     = 10         # rolling average window to reduce flickering
CAMERA_INDEX         = 0          # webcam index (try 1 or 2 if this doesn't work)

# Colors (BGR)
COLOR_GREEN  = (57, 255, 20)
COLOR_RED    = (0, 0, 220)
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0, 0, 0)
COLOR_YELLOW = (0, 215, 255)

# ─────────────────────────────────────────────
#  ALERT
# ─────────────────────────────────────────────
def play_alert():
    """Play a beep alert in a background thread (non-blocking)."""
    def _beep():
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1200, 350)
                time.sleep(0.05)
        except Exception:
            print("\a\a\a")  # Terminal bell fallback

    threading.Thread(target=_beep, daemon=True).start()


# ─────────────────────────────────────────────
#  OVERLAY HELPERS
# ─────────────────────────────────────────────
def draw_hud(frame, status, confidence, drowsy_frames, fps):
    """Render the heads-up display on the video frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), COLOR_BLACK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 115, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WHITE, 2)

    # Title
    cv2.putText(frame, "DROWSINESS MONITOR", (10, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_WHITE, 2)

    is_drowsy = status == "DROWSY"
    status_color = COLOR_RED if is_drowsy else COLOR_GREEN

    # Status pill background
    status_label = f"  {status}  "
    (tw, th), _ = cv2.getTextSize(status_label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    px, py = 20, 95
    cv2.rectangle(frame, (px - 10, py - 35), (px + tw + 10, py + 12),
                  status_color, -1)
    cv2.putText(frame, status_label, (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_WHITE, 2)

    # Confidence bar
    bar_x, bar_y, bar_w, bar_h = 20, 125, 220, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    fill = int(bar_w * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), status_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_WHITE, 1)
    cv2.putText(frame, f"Confidence: {confidence*100:.0f}%", (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

    # Alert charge bar
    charge_ratio = min(drowsy_frames / DROWSY_FRAME_LIMIT, 1.0)
    bar2_y = 163
    cv2.rectangle(frame, (bar_x, bar2_y), (bar_x + bar_w, bar2_y + bar_h), (50, 50, 50), -1)
    charge_color = COLOR_RED if charge_ratio > 0.8 else COLOR_YELLOW
    cv2.rectangle(frame, (bar_x, bar2_y),
                  (bar_x + int(bar_w * charge_ratio), bar2_y + bar_h), charge_color, -1)
    cv2.rectangle(frame, (bar_x, bar2_y), (bar_x + bar_w, bar2_y + bar_h), COLOR_WHITE, 1)
    cv2.putText(frame, f"Alert Charge: {min(drowsy_frames, DROWSY_FRAME_LIMIT)}/{DROWSY_FRAME_LIMIT}",
                (bar_x, bar2_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_YELLOW, 1)

    # ALARM overlay
    if is_drowsy and drowsy_frames >= DROWSY_FRAME_LIMIT:
        alarm_overlay = frame.copy()
        cv2.rectangle(alarm_overlay, (0, 0), (w, h), (0, 0, 160), -1)
        cv2.addWeighted(alarm_overlay, 0.3, frame, 0.7, 0, frame)

        label = "! WAKE UP !"
        font_scale, thickness = 2.2, 3
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)
        cx = (w - lw) // 2
        cy = h // 2
        # Shadow
        cv2.putText(frame, label, (cx + 4, cy + 4),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, COLOR_BLACK, thickness + 2)
        # Text
        cv2.putText(frame, label, (cx, cy),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, COLOR_RED, thickness)


# ─────────────────────────────────────────────
#  MAIN DETECTION LOOP
# ─────────────────────────────────────────────
def run_detection():
    # 1. Load model
    if not MODEL_PATH.exists():
        print(f"\n❌ Model not found at '{MODEL_PATH}'.")
        print("   Run 'python src/train.py' first to train the model.")
        sys.exit(1)

    print(f"✅ Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(str(MODEL_PATH))
    print("   Model loaded.\n")

    # 2. OpenCV Haar Cascade face detector (built-in, no download)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        print("❌ Haar cascade file not found. Check your OpenCV installation.")
        sys.exit(1)
    print("✅ Face detector loaded (Haar Cascade).\n")

    # 3. Open webcam
    print(f"📷 Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"❌ Cannot open camera index {CAMERA_INDEX}.")
        print("   Try changing CAMERA_INDEX at the top of this file (e.g., 1 or 2).")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print("🎥 Running! Press Q to quit.\n")

    # State
    preds_deque    = collections.deque(maxlen=SMOOTHING_WINDOW)
    drowsy_frames  = 0
    alarm_triggered = False
    prev_time      = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Failed to grab frame. Exiting.")
            break

        cur_time = time.time()
        fps      = 1.0 / max(cur_time - prev_time, 1e-6)
        prev_time = cur_time

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 4. Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )

        status = "NO FACE"
        confidence = 0.0

        if len(faces) > 0:
            # Use the largest detected face
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])

            # Add padding around face
            pad = 20
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + fw + pad)
            y2 = min(h, y + fh + pad)

            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size > 0:
                # 5. Preprocess
                face_resized = cv2.resize(face_crop, IMG_SIZE)
                face_input   = face_resized.astype("float32") / 255.0
                face_input   = np.expand_dims(face_input, axis=0)

                # 6. Predict
                raw_pred = float(model.predict(face_input, verbose=0)[0][0])
                preds_deque.append(raw_pred)
                smoothed = float(np.mean(preds_deque))

                # Alphabetical: Drowsy=0, Non Drowsy=1
                # sigmoid < 0.5 → class 0 → Drowsy
                is_drowsy_pred = smoothed < CONFIDENCE_THRESHOLD
                confidence     = 1.0 - smoothed if is_drowsy_pred else smoothed
                status         = "DROWSY" if is_drowsy_pred else "ACTIVE"

                # 7. Frame counter
                if is_drowsy_pred:
                    drowsy_frames += 1
                else:
                    drowsy_frames = max(0, drowsy_frames - 2)  # Decay on recovery

                # 8. Alarm trigger
                if drowsy_frames >= DROWSY_FRAME_LIMIT and not alarm_triggered:
                    play_alert()
                    alarm_triggered = True
                elif drowsy_frames < DROWSY_FRAME_LIMIT // 2:
                    alarm_triggered = False

                # 9. Draw face box
                box_color = COLOR_RED if is_drowsy_pred else COLOR_GREEN
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        else:
            preds_deque.clear()
            drowsy_frames  = 0
            alarm_triggered = False

        # 10. Draw HUD
        draw_hud(frame, status, confidence, drowsy_frames, fps)

        # 11. Show
        cv2.imshow("Drowsiness Monitor — Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Detection stopped.")


if __name__ == "__main__":
    run_detection()
