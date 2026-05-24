"""
╔══════════════════════════════════════════════════════╗
║           FACE DETECTION SYSTEM - utils.py           ║
║     Helper functions — detection, drawing, I/O       ║
╚══════════════════════════════════════════════════════╝
"""

import cv2
import os
import time


# ─────────────────────────────────────────────────────
#  COLOUR PALETTE  (BGR format — OpenCV uses BGR, not RGB)
# ─────────────────────────────────────────────────────
COLOR_FACE_BOX    = (0, 230, 118)    # Bright green  – face rectangle
COLOR_EYE_BOX     = (66, 165, 245)   # Sky blue      – eye rectangle
COLOR_HUD_BG      = (20, 20, 20)     # Near-black    – HUD background strip
COLOR_HUD_TEXT    = (255, 255, 255)  # White         – main HUD text
COLOR_FPS         = (0, 230, 118)    # Green         – FPS value
COLOR_NO_FACE     = (60, 60, 245)    # Red-ish       – "No Face Detected" label
COLOR_FACE_LABEL  = (0, 230, 118)    # Green         – face count label
COLOR_CORNER      = (0, 230, 118)    # Green         – corner tick marks


# ─────────────────────────────────────────────────────
#  LOAD HAAR CASCADE CLASSIFIERS
# ─────────────────────────────────────────────────────
def load_cascades():
    """
    Load OpenCV's built-in Haar Cascade XML files.
    These files ship with every OpenCV installation — no download needed.

    Returns:
        face_cascade : CascadeClassifier for frontal faces
        eye_cascade  : CascadeClassifier for eyes
    """
    # cv2.data.haarcascades resolves to OpenCV's data directory automatically
    face_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    eye_xml  = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")

    face_cascade = cv2.CascadeClassifier(face_xml)
    eye_cascade  = cv2.CascadeClassifier(eye_xml)

    if face_cascade.empty():
        raise RuntimeError(
            "[ERROR] Could not load face cascade XML.\n"
            "  Make sure OpenCV is installed correctly: pip install opencv-python"
        )
    if eye_cascade.empty():
        raise RuntimeError(
            "[ERROR] Could not load eye cascade XML.\n"
            "  Make sure OpenCV is installed correctly: pip install opencv-python"
        )

    print("[INFO] Cascade classifiers loaded successfully.")
    return face_cascade, eye_cascade


# ─────────────────────────────────────────────────────
#  FACE DETECTION
# ─────────────────────────────────────────────────────
def detect_faces(cascade, gray_frame, scale_factor=1.1, min_neighbors=5, min_size=(60, 60)):
    """
    Detect faces in a grayscale frame using a Haar Cascade classifier.

    Args:
        cascade      : Loaded CascadeClassifier (face)
        gray_frame   : Grayscale (and equalised) frame
        scale_factor : Image pyramid reduction ratio   (1.05 – 1.3 typical)
        min_neighbors: Minimum rectangle neighbours    (3 – 6 typical)
        min_size     : Minimum face size in pixels

    Returns:
        List of (x, y, w, h) tuples — one per detected face
    """
    faces = cascade.detectMultiScale(
        gray_frame,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    # detectMultiScale returns an empty tuple when nothing found — normalise to list
    return faces if len(faces) > 0 else []


# ─────────────────────────────────────────────────────
#  EYE DETECTION  (inside a face ROI)
# ─────────────────────────────────────────────────────
def detect_eyes(cascade, face_gray_roi, scale_factor=1.1, min_neighbors=10):
    """
    Detect eyes within a face region-of-interest (ROI).
    Running detection only on the cropped face region is much faster
    than scanning the whole frame.

    Args:
        cascade        : Loaded CascadeClassifier (eyes)
        face_gray_roi  : Grayscale crop of just the face
        scale_factor   : Pyramid reduction ratio
        min_neighbors  : Minimum neighbours (higher = fewer false positives)

    Returns:
        List of (ex, ey, ew, eh) tuples relative to the face ROI
    """
    eyes = cascade.detectMultiScale(
        face_gray_roi,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(20, 20),
    )
    return eyes if len(eyes) > 0 else []


# ─────────────────────────────────────────────────────
#  DRAWING — FACE BOUNDING BOX (with corner ticks)
# ─────────────────────────────────────────────────────
def draw_face_box(frame, x, y, w, h, label_index=None):
    """
    Draw a stylised bounding box around a detected face.
    Uses corner tick marks instead of a full rectangle for a modern look.

    Args:
        frame       : The colour video frame to draw on (modified in-place)
        x, y, w, h : Face rectangle coordinates
        label_index : Optional integer to label faces (1, 2, 3 …)
    """
    thickness   = 2
    corner_len  = max(12, w // 8)   # Corner tick length scales with face size

    # ── Full thin rectangle (semi-transparent effect via alpha isn't available
    #    in basic OpenCV, so we just draw a low-opacity-looking thin line) ──
    cv2.rectangle(frame, (x, y), (x + w, y + h), (*COLOR_FACE_BOX, 80), 1)

    # ── Corner ticks — top-left ──
    cv2.line(frame, (x, y),              (x + corner_len, y),        COLOR_CORNER, thickness)
    cv2.line(frame, (x, y),              (x, y + corner_len),        COLOR_CORNER, thickness)
    # ── Corner ticks — top-right ──
    cv2.line(frame, (x + w, y),          (x + w - corner_len, y),    COLOR_CORNER, thickness)
    cv2.line(frame, (x + w, y),          (x + w, y + corner_len),    COLOR_CORNER, thickness)
    # ── Corner ticks — bottom-left ──
    cv2.line(frame, (x, y + h),          (x + corner_len, y + h),    COLOR_CORNER, thickness)
    cv2.line(frame, (x, y + h),          (x, y + h - corner_len),    COLOR_CORNER, thickness)
    # ── Corner ticks — bottom-right ──
    cv2.line(frame, (x + w, y + h),      (x + w - corner_len, y + h), COLOR_CORNER, thickness)
    cv2.line(frame, (x + w, y + h),      (x + w, y + h - corner_len), COLOR_CORNER, thickness)

    # ── Face label above the box ──
    if label_index is not None:
        label = f"Face {label_index}"
    else:
        label = "Face"

    label_y = y - 8 if y - 8 > 10 else y + h + 18
    cv2.putText(
        frame, label,
        (x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
        COLOR_FACE_LABEL, 1, cv2.LINE_AA,
    )


# ─────────────────────────────────────────────────────
#  DRAWING — EYE BOUNDING BOX
# ─────────────────────────────────────────────────────
def draw_eye_box(roi_color, ex, ey, ew, eh):
    """
    Draw a simple rectangle around a detected eye within a face ROI.

    Args:
        roi_color      : Colour sub-image (face crop) — modified in-place
        ex, ey, ew, eh : Eye coordinates relative to the face ROI
    """
    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), COLOR_EYE_BOX, 1)


# ─────────────────────────────────────────────────────
#  DRAWING — HUD  (Heads-Up Display)
# ─────────────────────────────────────────────────────
def draw_hud(frame, fps, face_count):
    """
    Overlay a HUD strip at the top of the frame showing:
      • FPS counter
      • Number of faces detected (or "No Face Detected")
      • Keyboard shortcut hints

    Args:
        frame      : Colour frame to draw on (modified in-place)
        fps        : Current frames per second (float)
        face_count : Number of detected faces (int)
    """
    h, w = frame.shape[:2]
    bar_height = 36

    # ── Dark semi-transparent top bar ───────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)   # blend for transparency

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_small = 0.50
    font_tiny  = 0.42
    y_text     = 23   # vertical baseline inside the bar

    # ── FPS (left side) ─────────────────────────────────
    cv2.putText(frame, "FPS:", (8, y_text), font, font_small, COLOR_HUD_TEXT, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.1f}", (46, y_text), font, font_small, COLOR_FPS, 1, cv2.LINE_AA)

    # ── Face count / status (centre) ────────────────────
    if face_count == 0:
        status_text  = "No Face Detected"
        status_color = COLOR_NO_FACE
    elif face_count == 1:
        status_text  = "1 Face Detected"
        status_color = COLOR_FACE_LABEL
    else:
        status_text  = f"{face_count} Faces Detected"
        status_color = COLOR_FACE_LABEL

    text_size, _ = cv2.getTextSize(status_text, font, font_small, 1)
    text_x = (w - text_size[0]) // 2
    cv2.putText(frame, status_text, (text_x, y_text), font, font_small, status_color, 1, cv2.LINE_AA)

    # ── Keyboard hints (right side) ──────────────────────
    hints = "Q: Quit  |  S: Screenshot"
    hint_size, _ = cv2.getTextSize(hints, font, font_tiny, 1)
    cv2.putText(
        frame, hints,
        (w - hint_size[0] - 8, y_text),
        font, font_tiny, (180, 180, 180), 1, cv2.LINE_AA,
    )

    # ── Bottom-right watermark ───────────────────────────
    watermark = "Face Detection System | OpenCV"
    wm_size, _ = cv2.getTextSize(watermark, font, 0.38, 1)
    cv2.putText(
        frame, watermark,
        (w - wm_size[0] - 6, h - 6),
        font, 0.38, (80, 80, 80), 1, cv2.LINE_AA,
    )


# ─────────────────────────────────────────────────────
#  SAVE SCREENSHOT
# ─────────────────────────────────────────────────────
def save_screenshot(frame, directory="screenshots"):
    """
    Save the current frame as a JPEG screenshot with a timestamp filename.

    Args:
        frame     : The colour frame to save
        directory : Folder to save screenshots into (created if missing)

    Returns:
        str : The full file path of the saved screenshot
    """
    os.makedirs(directory, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename  = f"face_detection_{timestamp}.jpg"
    filepath  = os.path.join(directory, filename)
    cv2.imwrite(filepath, frame)
    return filepath
