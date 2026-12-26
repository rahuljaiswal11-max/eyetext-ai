# Desktop Eye-Control OS Automation Guide (`desktop_eye_control/`)

Local-only Python companion that maps webcam **478-point iris + head-pose tracking** to real system-level cursor movement, dwell-clicking, edge scrolling, and blink gestures via **OpenCV + MediaPipe + PyAutoGUI**.

## Modular Architecture
| File | Responsibility |
| --- | --- |
| `desktop_eye_control/config.py` | Typed `EyeControlConfig` (FPS, hybrid weights, Kalman/EMA, dwell, scroll, blink thresholds) |
| `desktop_eye_control/filters.py` | `KalmanGazeFilter2D`, `AdaptiveEMASmoother2D`, `trimmed_median` |
| `desktop_eye_control/calibration.py` | Z-score standardized 5/9-point `GazeCalibrator` + `render_error_vector_map` |
| `desktop_eye_control/triggers.py` | `DwellClickTrigger` (radius + cooldown), `EdgeScrollController`, `BlinkGestureDetector` |
| `desktop_eye_control/gaze_tracker.py` | `MediaPipeHybridTracker` (`refine_landmarks=True`, `cv2.solvePnP` head pose, binocular iris ratio, EAR) |
| `desktop_eye_control/os_actions.py` | `SafeOSActionController` (PyAutoGUI `FAILSAFE=True`, `--dry-run`, optional local `pyttsx3` TTS) |
| `desktop_eye_control/app.py` | Fullscreen calibration overlay, error vector display, Auto-Zoom HUD, hotkeys, `--self-test` |

## Installation & Quick Start (Windows / macOS / Linux)
```bash
# 1. Create virtual environment inside the repo
python -m venv .venv-desktop

# 2. Install desktop dependencies (no Activate.ps1 needed on Windows!)
# Windows PowerShell:
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements-desktop.txt
# macOS / Linux:
./.venv-desktop/bin/python -m pip install -r requirements-desktop.txt

# 3. Run headless math self-test (no webcam needed)
.\.venv-desktop\Scripts\python.exe -m desktop_eye_control.app --self-test

# 4. Safe dry-run first (no OS cursor hijack!)
.\.venv-desktop\Scripts\python.exe -m desktop_eye_control.app --dry-run --mode hybrid --points 5 --filter kalman

# 5. Live OS control (requires explicit consent confirmation)
.\.venv-desktop\Scripts\python.exe -m desktop_eye_control.app --mode hybrid --points 5 --filter kalman
```

## Runtime Hotkeys & Safety Guardrails
- **`ESC` or `Q`**: Immediate quit (or cancel calibration)
- **`SPACE`**: Pause / Resume OS control
- **`C`**: Re-run 5- or 9-point calibration + show error vector map
- **`R`**: Quick-center resting baseline
- **`D`**: Toggle **Dry-Run** mode on/off live
- **Auto-Pause**: Automatically pauses if face tracking is lost for `> 1.2 s`
- **PyAutoGUI FailSafe**: Rapidly moving the physical mouse to the top-left screen corner aborts control

## OS Permissions Notes
- **Windows:** Standard desktop apps work immediately; elevated UAC/admin windows intentionally block synthetic input for security.
- **macOS:** Grant **Camera** and **Accessibility** permissions to your terminal/VS Code in *System Settings → Privacy & Security*.
- **Linux:** Works cleanly on **X11**. On **Wayland**, compositors restrict global pointer warping by design (use X11 session or OS accessibility bridges).

## Privacy & Honest Limitations
- **100% Local:** Video frames never leave memory and are never recorded or uploaded.
- **No Reflection Reading:** This companion tracks gaze/head pose only — it does not capture or infer private screen content from corneal reflections.
- **Accuracy:** Standard 720p webcams give best comfort in **`hybrid`** mode (eyes + gentle head turn). Pure iris-only tracking degrades beyond ~60 cm or under heavy backlight/glasses glare.
