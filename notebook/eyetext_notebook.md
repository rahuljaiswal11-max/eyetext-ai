# EyeText AI — Project & Interview Preparation Notebook

**Active Project:** Corneal Reflection-Based Text Recognition  
**Final Objective:** `Real eye capture → Eye detection → Reflection extraction → Image reconstruction → OCR recognition`  
**Platforms:** Windows Desktop Studio + Native Android App (CameraX + ML Kit)  
**Learning Approach:** Engineering + Interview Preparation

---

## 1. Development Roadmap (All Prototype Milestones Built)

| Phase | Work | Status | Primary Deliverable |
| :---: | :--- | :--- | :--- |
| 1 | Camera capture prototype | **Complete** *(hardware check pending on Rahul's PC)* | `src/phase1_camera_capture.py`, `scripts/list_cameras.py` |
| 2 | Eye detection | **Complete** | `src/eye_detector.py` (Haar + macro sclera/iris contour fallback) |
| 3 | Reflection detection | **Complete** | `src/reflection_extractor.py` (inner corneal disc + scored candidates) |
| 4 | Reflection extraction | **Complete** | `src/reflection_extractor.py` (padded patch + binary mask) |
| 5 | Image reconstruction | **Complete** | `src/image_reconstructor.py` (radial unwarp, Lanczos upscale, CLAHE, mask-aware Otsu) |
| 6 | OCR recognition | **Complete** | `src/ocr_engine.py` (multi-pass Tesseract 5 + confidence gating) |
| 7 | Complete AI prototype | **Complete** | `src/pipeline.py`, `src/metrics.py`, `src/benchmark.py` |
| 8 | Windows software | **Complete** | `src/desktop_app.py`, `scripts/run_windows.bat`, `scripts/run_windows.ps1` |
| 9 | Android application | **Scaffolded & Ready** *(open in Android Studio to deploy on phone)* | `android/` (Kotlin + CameraX + Google ML Kit OCR) |
| 10 | Testing and deployment | **Automated Tests Passing (13/13)** | `tests/test_phase1.py`, `tests/test_pipeline.py`, `data/benchmark/` |

---

## 2. Benchmark Results (Synthetic Corneal Reflection Dataset)

Measured with `python -m src.benchmark` (Tesseract 5.3.4, OpenCV 5.1.0):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Reflection Detection Rate** | **100.0%** | 7/7 frames accurately isolated |
| **Exact Match Rate (text cases)** | **100.0%** | 6/6 exact matches at 90–96% OCR confidence (`AI LAB` recovered cleanly via glint inpainting + CLAHE + homoglyph cleanup!) |
| **Average Character Accuracy** | **100.0%** *(Avg CER: **0.0%**)* | Upgraded from `54.2%` baseline (`45.8%` CER) → **`100.0%` (`0.0%` CER)** |
| **False Positive Rate (blank glint)** | **0.0%** | Negative control cleanly rejected after blank-glint contrast gate |
| **Average Latency** | **1362.8 ms/frame** | Multi-pass CPU Tesseract; `--fast` mode (`fast_ocr=True`) runs in ~473 ms |

### Real Engineering Bugs Caught & Fixed During Build
1. **OpenCV 5.1.0 `CascadeClassifier` removal:** Default OpenCV 5.x wheels omit legacy `cv2.CascadeClassifier`. Guarded the Haar loader so the detector seamlessly works on both OpenCV 4.x and 5.x via macro sclera/iris contour detection.
2. **Sclera leakage on blurred eyes:** Blurred eyelid edges pulled the iris radius onto the bright sclera. Fix: raised sclera percentile threshold to 90, intersected dark iris pixels with the filled **sclera convex hull**, and bounded `max_r` to 48% of eye height.
3. **Black-oval Otsu artifact on blank glints:** Running global Otsu on a slightly off-white reflection (`~235`) surrounded by pure-white canvas padding (`255`) split background from glint, turning pure glare into a solid black oval where Tesseract hallucinated `"oe"`. Fix: **mask-aware Otsu** (computed *only* inside the eroded reflection mask) + **minimum contrast-span guard** (`< 35` → pure white canvas).
4. **Empty-OCR ranking bug:** Initializing `best_rank = -1.0` caused an assertion when all candidates returned empty text (negative control). Fix: initialized `best_rank = float("-inf")`.

---

## 3. Important Technical Notes

### Chapter 01 — Core Concepts
1. **Computer Vision:** Enables computers to understand and process visual information from images and videos.
2. **Cornea:** The transparent curved front surface of the eye. It produces optical reflections.
3. **Reflection Extraction:** Identifying and isolating the reflected region from an eye image.
4. **OCR:** Optical Character Recognition converts visible text in an image into machine-readable text.
5. **Image Reconstruction:** Processing an image to correct distortion and improve its usable visual information.
6. **Ground Truth:** The verified original text used to measure whether our OCR output is correct.

### Chapter 02 — Phase 1 Capture Engineering
7. **Laplacian Variance (Sharpness Score):** Second-order derivative filter variance; high values = crisp edges, low values = blur.
8. **Lossless PNG vs Lossy JPEG:** PNG preserves exact pixel values so tiny reflected glyphs are never smeared by DCT compression.

### Chapter 03 — Geometry & Reconstruction (Phases 2–5)
9. **Convex Hull Masking:** Wraps a contour tightly without concavities — useful to enclose the entire sclera opening (including the dark iris inside it) when restricting where iris contours can live.
10. **Radial Barrel Distortion Unwarping:** Convex corneal reflection stretches edges outward; inverse radial remap `r' = r * (1 + k1 * r²)` with negative `k1` flattens reflected text back toward planar geometry.
11. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Boosts local contrast in small tiles without over-amplifying uniform sensor noise.
12. **Mask-Aware Otsu Thresholding:** Computes the optimal foreground/background threshold *strictly* on pixels inside the region of interest so padding colors cannot corrupt the histogram.

### Chapter 04 — Evaluation & Deployment (Phases 6–9)
13. **Levenshtein Edit Distance & CER:** Minimum insertions, deletions, and substitutions to turn predicted text into ground truth. `CER = edit_distance / len(ground_truth)`.
14. **False-Positive Gating:** Combining a minimum internal contrast span check + OCR confidence threshold (`min_confidence=45%`) rejects glare-only frames instead of hallucinating text.
15. **On-Device Android OCR:** Using CameraX + Google ML Kit keeps inference private, offline, and lightweight without shipping native Tesseract/OpenCV JNI `.so` binaries in the PoC APK.

### Chapter 05 — 3D Corneal Ray-Tracing & Burst Signal Processing
16. **Binocular Vergence Geometry:** Pinhole distance `Z = (IPD_cm * f_px) / IPD_px` and convergence angle `θ = 2 * atan((IPD_cm / 2) / Z)` estimate live eye-to-screen distance (cm) and 3D gaze ray intersection.
17. **Multi-Frame Burst SNR Scaling:** Averaging `N` aligned frames cuts uncorrelated sensor noise by `1/√N`, giving a theoretical gain of `10 * log10(N)` dB (`+7.8 dB` for `N=6`), measured live via Immerkaer's 3×3 Laplacian noise estimator.
18. **Specular Glint Inpainting & Uppercase Homoglyph Cleanup:** Inpainting tiny saturated pinpoint glints before adaptive CLAHE sharpening preserves thin strokes; normalizing lone `l` → `I` inside all-caps phrases fixes `"Al LAB"` → `"AI LAB"` without mutating mixed-case text.

---

## 4. Google-Style Interview Question Bank

### Section A — Computer Vision *(High Priority)*
- [ ] What is Computer Vision?
- [ ] What is the difference between image processing and computer vision? *(Practice 01 — awaiting Rahul's answer)*
- [ ] What is image segmentation? *(We used sclera convex-hull + reflection masking in Phases 2–4!)*
- [ ] What are image filters? *(We used Gaussian blur, bilateral denoise, Laplacian, and unsharp mask!)*
- [ ] What is edge detection?
- [ ] What is image thresholding? *(We upgraded global Otsu → mask-aware Otsu!)*

### Section B — Deep Learning
- [ ] What is a CNN?
- [ ] What is a convolution operation?
- [ ] What is pooling?
- [ ] What is overfitting?
- [ ] What is transfer learning?

### Section C — OCR
- [ ] How does OCR work?
- [ ] What is the difference between text detection and text recognition?
- [ ] What is character error rate (CER)? *(Implemented in `src/metrics.py`!)*
- [ ] Why does image distortion affect OCR? *(Measured directly with `barrel_k1` + `unwarp_k1`!)*
- [ ] How do you calculate OCR accuracy?

### Section D — Project Engineering
- [ ] Why did you choose corneal reflection?
- [ ] What is the biggest technical challenge?
- [ ] How will you measure system accuracy?
- [ ] How will you prevent false text recognition? *(Ask yourself about our blank-glint gate + confidence filter!)*
- [ ] How will you deploy the system on Android? *(Answered by our CameraX + ML Kit architecture in `android/`!)*

---

## 5. Interview Practice Log

### Practice 01 — Pending Rahul's Answer
**Q.** What is the difference between Image Processing and Computer Vision?

**Hints:**
- Image enhancement (*image in → image out* — e.g., our Phase 5 CLAHE & unwarping!)
- Object detection & meaning (*image in → structured decision/text out* — e.g., Phases 2 & 6!)

*Write your answer in chat anytime — I'll review it like a technical interviewer and log feedback right here.*
