# EyeText AI

Corneal Reflection-Based Text Recognition — Complete prototype covering **capture, eye detection, reflection extraction, image reconstruction, OCR, evaluation benchmarking, Windows Desktop Studio, and Android CameraX + ML Kit app**.

**Pipeline:** `Real eye capture → Eye detection → Reflection extraction → Image reconstruction → Multi-pass OCR → Ground-truth CER/WER evaluation`

## Project Structure

```text
eyetext-ai/
├── android/                         # Phase 9: Native Kotlin + CameraX + ML Kit Android app
│   ├── app/src/main/java/com/eyetext/ai/
│   │   ├── MainActivity.kt          # CameraX live preview + capture + ML Kit OCR
│   │   └── CornealImageProcessor.kt # Kotlin radial unwarp, contrast stretch, sharpness
│   ├── app/src/main/res/layout/activity_main.xml
│   └── README.md
├── data/
│   ├── captures/                    # Saved lossless PNG webcam captures
│   ├── dataset/                     # Synthetic benchmark dataset + ground_truth.json
│   └── benchmark/                   # Stage outputs + benchmark_report.json
├── notebook/
│   └── eyetext_notebook.md          # Running Technical Knowledge + Interview Prep Notebook
├── scripts/
│   ├── list_cameras.py              # Discover working webcam indices & resolutions
│   ├── generate_test_dataset.py     # Generate corneal reflection benchmark dataset
│   ├── run_windows.bat              # One-click Windows CMD launcher
│   └── run_windows.ps1              # One-click Windows PowerShell launcher
├── src/
│   ├── phase1_camera_capture.py     # Phase 1: Real camera capture prototype
│   ├── eye_detector.py              # Phase 2: Haar + macro sclera/iris contour detector
│   ├── reflection_extractor.py      # Phases 3–4: Corneal specular reflection extraction
│   ├── image_reconstructor.py       # Phase 5: Radial unwarp, Lanczos upscale, CLAHE, mask-aware Otsu
│   ├── ocr_engine.py                # Phase 6: Multi-pass Tesseract OCR + confidence gating
│   ├── metrics.py                   # Exact Levenshtein distance, CER, WER, Char Accuracy
│   ├── pipeline.py                  # Phase 7: End-to-end orchestrator + visual strip export
│   ├── benchmark.py                 # Automated dataset benchmark runner
│   └── desktop_app.py               # Phase 8: Windows / cross-platform Tkinter Studio GUI
├── tests/
│   ├── test_phase1.py               # Phase 1 tests
│   └── test_pipeline.py             # Phases 2–8 integration & unit tests
├── requirements.txt
└── README.md
```

## Quick Start (Windows / Linux)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

**OCR Prerequisite:** Install Tesseract OCR:
- **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
- **Windows:** Download installer from UB-Mannheim Tesseract releases and add to `PATH`

## Run Each Mode

| Task | Command |
| :--- | :--- |
| One-click Windows Desktop Studio | `scripts\run_windows.bat` or `scripts\run_windows.ps1` |
| Desktop Studio (any OS with GUI) | `python src/desktop_app.py` |
| Probe webcam indices | `python scripts/list_cameras.py` |
| Phase 1 live capture prototype | `python src/phase1_camera_capture.py --mirror` |
| End-to-end pipeline on an image | `python src/pipeline.py --image path/to/eye.png --save-stages` |
| End-to-end pipeline on live webcam | `python src/pipeline.py --camera 0 --mirror --save-stages` |
| Generate benchmark dataset | `python scripts/generate_test_dataset.py` |
| Run full accuracy benchmark | `python -m src.benchmark` |
| Run all automated tests | `python -m unittest discover -s tests -v` |

## Android App (Phase 9)
Open `android/` in Android Studio (`compileSdk 35`, `minSdk 24`, Java 17 target), let Gradle sync, and run on a physical Android phone with CameraX + on-device ML Kit Text Recognition.
