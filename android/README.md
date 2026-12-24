# EyeText AI — Android App (Phase 9)

Native Kotlin + **CameraX** + **Google ML Kit Text Recognition** prototype that runs completely on-device without a backend server.

## Included Modules
- `MainActivity.kt` — CameraX preview, runtime `CAMERA` permission handling, high-quality eye capture, ROI alignment guide overlay, mirror toggle, patch preview, and on-device ML Kit OCR readout.
- `CornealImageProcessor.kt` — Kotlin port of the Phase 4–5 preprocessing pipeline:
  1. Center ROI crop matching the overlay box
  2. Optional horizontal mirror flip
  3. Radial spherical distortion unwarp (`unwarpK1`)
  4. Luminance grayscale contrast stretching
  5. Discrete Laplacian variance sharpness indicator

## Build & Run in Android Studio
1. Open the `eyetext-ai/android/` folder in Android Studio.
2. Let Gradle sync (`compileSdk 35`, `minSdk 24`, Java 17 target).
3. Connect an Android phone with USB Debugging enabled (or use an emulator with camera).
4. Click **Run**. Grant camera permission, align the eye inside the green box, and tap **Capture & Read**.

> Tip: For macro corneal reflections, use a phone camera with macro/telephoto focus or 2–3× zoom and steady lighting.
