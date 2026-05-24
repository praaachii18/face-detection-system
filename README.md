# 🎯 Face Detection System
### Real-Time Face & Eye Detection using Python + OpenCV

---

## 📁 Project Structure

```
face_detection/
│
├── app.py              ← Main script (run this)
├── utils.py            ← Helper functions (detection, drawing, I/O)
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── screenshots/        ← Auto-created when you press 'S'
```

---

## ✨ Features

| Feature | Details |
|---|---|
| Real-time face detection | Haar Cascade frontal-face classifier |
| Eye detection | Haar Cascade eye classifier (inside face ROI) |
| Multiple faces | Detects and labels all faces simultaneously |
| Face counter | Live count in HUD ("2 Faces Detected") |
| FPS counter | Live frames-per-second display |
| No-face alert | Displays "No Face Detected" when frame is empty |
| Screenshot | Press **S** to save timestamped JPEG |
| Clean exit | Press **Q** to quit gracefully |
| Error handling | Friendly messages for missing webcam |

---

## 🪟 Windows Setup Guide (VS Code)

### Prerequisites

- Windows 10 or 11
- [Python 3.8+](https://www.python.org/downloads/) — ✅ check **"Add Python to PATH"** during install
- [VS Code](https://code.visualstudio.com/)
- [Python extension for VS Code](https://marketplace.visualstudio.com/items?itemName=ms-python.python)

---

### Step 1 — Open the project in VS Code

```
File → Open Folder → select the face_detection folder
```

---

### Step 2 — Open the integrated terminal

```
Terminal → New Terminal   (or  Ctrl + ` )
```

---

### Step 3 — Create a virtual environment

```bash
python -m venv venv
```

This creates a `venv/` folder inside your project with an isolated Python environment.

---

### Step 4 — Activate the virtual environment

```bash
venv\Scripts\activate
```

Your terminal prompt will now show `(venv)` at the start — this means the virtual environment is active.

> ⚠️ **If you see a PowerShell error** about execution policy, run this once:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then re-run the activate command.

---

### Step 5 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs OpenCV and NumPy. It may take 30–60 seconds.

---

### Step 6 — Run the project

```bash
python app.py
```

A window titled **"Face Detection System"** will open showing your live webcam feed.

---

## ⌨️ Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `S` | Save screenshot to `screenshots/` folder |

---

## 🔧 Configuration

Open `app.py` and adjust these constants at the top of `main()`:

```python
WEBCAM_INDEX  = 0      # 0 = default cam; try 1 or 2 for external webcams
SCALE_FACTOR  = 1.1    # Detection pyramid scale (1.05 = slower+better, 1.3 = faster)
MIN_NEIGHBORS = 5      # Higher = fewer false positives (try 3–8)
MIN_FACE_SIZE = (60,60)# Ignore faces smaller than this (pixels)
```

---

## ❌ Troubleshooting

### Webcam not detected
```
[ERROR] Could not access webcam.
```
- Make sure your webcam is plugged in and not open in another app (Teams, Zoom, etc.)
- Try changing `WEBCAM_INDEX = 1` or `WEBCAM_INDEX = 2` in `app.py`
- Check Device Manager → Imaging Devices to confirm the webcam is recognised

### Too many false detections
- Increase `MIN_NEIGHBORS` (e.g., `7` or `8`)
- Increase `MIN_FACE_SIZE` (e.g., `(80, 80)`)

### Faces not being detected
- Decrease `MIN_NEIGHBORS` (e.g., `3`)
- Improve lighting — face detection works best in well-lit environments
- Face the camera directly (frontal-face classifier works best for straight-on angles)

### Virtual environment not activating
- Make sure you're in the project folder when running the activate command
- Try using Command Prompt instead of PowerShell: `cmd`

### OpenCV import error
```bash
pip install --upgrade opencv-python
```

---

## 🏗️ How It Works

```
Webcam Frame
     │
     ▼
Convert to Grayscale  ──►  Equalise Histogram (better lighting)
     │
     ▼
detectMultiScale()   ◄──  Haar Cascade XML (haarcascade_frontalface_default.xml)
     │
     ├─── For each face ROI:
     │         └── detectMultiScale()  ◄── haarcascade_eye.xml
     │
     ▼
Draw corners + labels + HUD
     │
     ▼
cv2.imshow()  →  "Face Detection System" window
```

---

## 📸 Screenshot Example

Screenshots are saved as:
```
screenshots/face_detection_20240523_143022.jpg
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | ≥ 4.8.0 | Face/eye detection, webcam capture, drawing |
| `numpy` | ≥ 1.24.0 | Array operations (installed with OpenCV) |

> No additional libraries needed — the Haar Cascade XML files are bundled inside the `opencv-python` package.

---

## 📄 License

MIT — free to use, modify, and distribute.
