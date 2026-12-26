# EyeText AI — Production Gaze-Control & AAC Studio Architecture

> **Privacy Invariant:** 100% local on-device processing. Zero raw video frames stored or transmitted, zero identity tracking, and zero unauthorized screen-text recovery claims.

## (a) Architecture & Data-Flow Diagram

```mermaid
flowchart TD
    Cam["Local Webcam (WebRTC getUserMedia 1280x720)"] --> MP["tracker.js (MediaPipe 478-pt FaceLandmarker)"]
    MP --> Diag["Diagnostic Telemetry (per-eye lock, IPD, dist, drops, lighting)"]
    MP --> GazeTick["Ephemeral GazeTickPacket (in-memory only)"]
    GazeTick --> Worker["gaze_worker.js (Off-Main-Thread ES Module Worker)"]
    Worker --> Hybrid["Roll-Compensated Hybrid Fusion (auto-hybrid if face far)"]
    Hybrid --> Cal["GazeCalibrator (6/9/13-pt TPS / Poly-2 / Bilinear + MAD + Drift)"]
    Cal --> Filter["OneEuroFilter2D + GazeStateClassifier (FIXATION/SACCADE/BLINK)"]
    Filter --> Gate{"Accuracy Gate (err <= 14%?)"}
    Gate -- Yes --> Dwell["Anti-Midas-Touch Dwell (1.6x destructive) + ScrollInertia"]
    Gate -- No --> Banner["RECALIBRATION REQUIRED Banner (explicit override only)"]
    Dwell --> AAC["aac_module.js (Phrase Banks, Next-Word Predictor, Undo/Redo, Web Speech)"]
    Cal --> Profile["Anonymized Numeric Calibration Profile (localStorage / JSON Export)"]
    Worker --> UI["eye_control_ui.js (Auto-Zoom Preview, Residual Heatmap, Telemetry HUD)"]
```

## (b) Concrete File / Module Upgrades

| File | Role & Upgrade |
| --- | --- |
| `web/public/gaze_control.js` | One-Euro 2D filter, `GazeStateClassifier`, roll-compensated auto-hybrid fusion, `rejectVectorOutliers` (MAD), 6/9/13-pt TPS / Poly-2 / Bilinear `GazeCalibrator`, weighted drift compensation, accuracy gate (`14%`), anonymized profile export/import, anti-Midas-touch `DwellController` |
| `web/public/gaze_worker.js` | Dedicated ES-module Web Worker executing fusion, filtering, state classification, MAD outlier rejection, and TPS fitting off the UI thread |
| `web/public/aac_module.js` | Customizable phrase banks (`Daily`, `Care / Help`, `Study / Work`, `Custom`), local bigram/prefix next-word prediction, `MessageHistory` (Undo/Redo), `ScrollInertia`, `DEFAULT_FEATURE_FLAGS` |
| `web/public/tracker.js` | Emits `perEyeLock`, `ipdPx`, `distanceCm`, `faceWidthPct`, `rollDeg`, `brightness`, `sharpness`, `frameDropCount` |
| `web/public/eye_control_ui.js` | Worker orchestration with transparent fallback, residual heatmap overlay, diagnostic strip, accuracy gate UI, profile save/export/import, voice/rate/pitch Web Speech controls |
| `web/tsconfig.json` & `web/types/studio.d.ts` | Strict TypeScript contracts for zero-build ESM compatibility |

## (c) Calibration Math & Smoothing Implementation

1. **Z-Score Feature Standardization:** Centers/scales webcam gaze spans (`±0.06`) before fitting so narrow iris ranges are never crushed back to center.
2. **Thin-Plate-Spline (TPS) Mapping (`6 / 9 / 13` points):**
   - Kernel: `U(r) = 0.5 * r^2 * ln(r^2)` with affine basis `[1, zx, zy]` and smoothing penalty (`λ = 0.14` for 6–9 pts, `0.08` for 12+ pts).
   - Reduces nonlinear perspective & eye-curvature error compared to linear/bilinear fits (targeting well below the `14%` accuracy gate on steady webcam calibration).
3. **One-Euro Adaptive Temporal Filter:**
   - Cutoff scales with instantaneous speed: `fc = minCutoff + beta * |dx/dt|`.
   - Suppresses jitter during fixations while preserving rapid saccade responsiveness.
4. **Drift Compensation (`Quick Center`):**
   - Computes residual `(target - raw)` at center and updates `(driftX, driftY)` with weighted EMA (`w = 0.65`) — preserves the full 6/9/13-pt TPS map instead of forcing a full recalibration.
5. **Anti-Midas-Touch Dwell:**
   - Dwell pauses automatically during `SACCADE` and `BLINK` states.
   - Destructive actions (`clear-text`, `key-CLEAR`, `reset-cal`) require `1.6×` dwell duration + confirmation modal.

## (d) WebRTC / Webcam Benchmark & Regression Test Checklist

- **Automated Suites (CI):**
  - Python: `python -m unittest discover -s tests -v` (`33/33` checks)
  - Node: `node --test web/tests/*.test.mjs` (TPS/Poly accuracy, One-Euro, MAD outliers, drift correction, accuracy gate, AAC prediction, undo/redo, scroll inertia, accessibility)
- **Live Webcam Verification Checklist (target device):**
  1. Target `>= 24 FPS` steady / `<= 35 ms` detector latency / `< 3 ms` worker latency.
  2. Verify `Eyes: L:OK / R:OK` and `IPD/Dist` live telemetry update smoothly.
  3. Trigger `Face far` (>60 cm) in `Iris Only` mode → confirm `AUTO-HYBRID` smooth transition engages with zero jump spike.
  4. Run **9-point TPS calibration** → verify mean residual `< 14%` (`<= 8%` ideal in good frontal lighting) and residual heatmap circles turn green/amber.
  5. Test **Quick Center** drift fix → verify pointer re-centers without wiping the saved TPS profile.
  6. Test **Export JSON → Reset → Import JSON** → verify anonymized calibration restores accurately.
  7. Test **AAC Quick-Phrase Banks**, custom phrase creation, **Next-Word Prediction**, **Undo/Redo**, **Web Speech voice/rate/pitch**, **`Escape`** emergency pause, and **`Space`** resume.

## (e) Safe Rollback & Staging Feature Flags

- **Runtime Feature Flags** (`localStorage` key `eyetext_feature_flags_v1`):
  - `useWorker`: toggle off-main-thread Web Worker vs. main-thread fallback
  - `enableTpsMapping`: toggle TPS default vs. Polynomial deg-2
  - `accuracyGateStrict`: enforce accuracy gate block above `14%` mean residual
  - `enableEdgeLock`: enforce anti-Midas-touch cooldown lockouts
  - `enableAutoHybrid`: auto-blend head pose when face is far
- **Staging Isolation:** Deployed solely to **`eyetext-ai-staging`** — production **`eyetext-ai`** (`https://rahul27.cloud.run`, rev `eyetext-ai-00005-zbf`) remains untouched until explicit merge/deploy approval.
- **Instant Production Rollback (if ever needed after a future deploy):**
  ```bash
  gcloud run services update-traffic eyetext-ai \
    --project=second-artwork-2tpdm \
    --region=asia-east1 \
    --to-revisions=eyetext-ai-00005-zbf=100 \
    --quiet
  ```
