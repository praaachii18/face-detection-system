"""
╔══════════════════════════════════════════════════════╗
║           FACE DETECTION SYSTEM - app.py             ║
║     Real-Time Face Detection using OpenCV            ║
╚══════════════════════════════════════════════════════╝

Features:
  - Real-time face + eye detection via webcam
  - Bounding boxes around each detected face/eyes
  - Live FPS counter
  - Face count displayed on screen
  - Press 'q' to quit | Press 's' to save screenshot
"""

import cv2
import time
import os
from utils import (
    load_cascades,
    detect_faces,
    detect_eyes,
    draw_face_box,
    draw_eye_box,
    draw_hud,
    save_screenshot,
)

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
WINDOW_TITLE    = "Face Detection System"
WEBCAM_INDEX    = 0          # 0 = default webcam; change if using external cam
SCALE_FACTOR    = 1.1        # How much image size is reduced at each image scale
MIN_NEIGHBORS   = 5          # Higher = fewer detections but better quality
MIN_FACE_SIZE   = (60, 60)   # Minimum face size in pixels (width, height)
SCREENSHOTS_DIR = "screenshots"


def main():
    # ── Load Haar Cascade classifiers ──────────────────
    face_cascade, eye_cascade = load_cascades()

    # ── Open webcam ────────────────────────────────────
    cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        print("\n[ERROR] Could not access webcam.")
        print("  • Make sure your webcam is connected and not used by another app.")
        print("  • Try changing WEBCAM_INDEX to 1 or 2 in app.py if you have multiple cameras.\n")
        return

    print(f"\n[INFO] Webcam opened successfully (index {WEBCAM_INDEX})")
    print("[INFO] Press  'q'  to quit")
    print("[INFO] Press  's'  to save a screenshot\n")

    # ── Create screenshots folder if it doesn't exist ──
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    # ── FPS tracking variables ─────────────────────────
    prev_time   = time.time()
    fps         = 0.0
    frame_count = 0

    # ─────────────────────────────────────────────────
    #  MAIN DETECTION LOOP
    # ─────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()

        # Handle failed frame reads (e.g., webcam disconnected)
        if not ret:
            print("[ERROR] Failed to read frame from webcam. Exiting.")
            break

        frame_count += 1

        # ── Convert to grayscale (faster for detection) ──
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Equalise histogram for better detection in varied lighting ──
        gray = cv2.equalizeHist(gray)

        # ── Detect faces in the frame ──────────────────
        faces = detect_faces(
            face_cascade, gray,
            scale_factor=SCALE_FACTOR,
            min_neighbors=MIN_NEIGHBORS,
            min_size=MIN_FACE_SIZE,
        )

        face_count = len(faces)

        # ── Process each detected face ─────────────────
        for (x, y, w, h) in faces:
            # Draw bounding box around the face
            draw_face_box(frame, x, y, w, h)

            # Detect eyes only inside the face region (faster + more accurate)
            roi_gray  = gray[y : y + h, x : x + w]
            roi_color = frame[y : y + h, x : x + w]
            eyes = detect_eyes(eye_cascade, roi_gray)

            for (ex, ey, ew, eh) in eyes:
                draw_eye_box(roi_color, ex, ey, ew, eh)

        # ── Calculate FPS every 10 frames ─────────────
        if frame_count % 10 == 0:
            curr_time = time.time()
            fps       = 10 / (curr_time - prev_time)
            prev_time = curr_time

        # ── Draw HUD (FPS, face count, instructions) ──
        draw_hud(frame, fps, face_count)

        # ── Display the final frame ────────────────────
        cv2.imshow(WINDOW_TITLE, frame)

        # ── Keyboard input ─────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("\n[INFO] 'q' pressed — closing Face Detection System.")
            break

        elif key == ord("s"):
            path = save_screenshot(frame, SCREENSHOTS_DIR)
            print(f"[INFO] Screenshot saved → {path}")

    # ── Cleanup ────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Resources released. Goodbye!\n")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()
