// Dedicated Off-Main-Thread ES-Module Web Worker for EyeText Gaze Pipeline
// Runs Hybrid Gaze Fusion, One-Euro Temporal Filtering, Blink/Saccade/Fixation
// Classification, MAD Outlier Rejection, TPS/Polynomial Calibration, and Drift
// Compensation off the UI thread so charts and DOM rendering never block tracking.

import {
  GazeCalibrator,
  GazeStateClassifier,
  MIN_TRACK_CONFIDENCE,
  OneEuroFilter2D,
  clampCursorJump,
  fuseGazeFeatures,
  rejectVectorOutliers,
  trimmedMedian,
} from "./gaze_control.js?v=10";

const calibrator = new GazeCalibrator();
const filter = new OneEuroFilter2D({ minCutoff: 1.15, beta: 2.8, deadZone: 0.004 });
const classifier = new GazeStateClassifier({ blinkThreshold: 0.38, saccadeVelThreshold: 2.8 });

const BASELINE_WARMUP = 8;
let baselineSamples = [];
let baseline = { x: 0.5, y: 0.5, set: false };
let lastFrameMs = 0;

self.onmessage = (event) => {
  const msg = event.data || {};
  const t0 = performance.now();

  try {
    switch (msg.type) {
      case "process": {
        const { sample, mode, sens, smooth, nowMs } = msg;
        const dt = lastFrameMs > 0 ? Math.max(0.008, Math.min(0.15, (nowMs - lastFrameMs) / 1000)) : 1 / 30;
        lastFrameMs = nowMs;

        if (!sample?.facePresent) {
          self.postMessage({
            type: "processed",
            facePresent: false,
            lowConfidence: true,
            workerMs: Number((performance.now() - t0).toFixed(2)),
          });
          return;
        }

        const fused = fuseGazeFeatures(sample, mode);
        const bothEyesLost = sample.perEyeLock && !sample.perEyeLock.left && !sample.perEyeLock.right;
        const confLow = Number.isFinite(sample.confidence) && sample.confidence < MIN_TRACK_CONFIDENCE;
        const isBlink = (sample.avgBlink || 0) >= 0.38;

        if (bothEyesLost || confLow) {
          const frozen = filter._last || { x: 0.5, y: 0.5 };
          self.postMessage({
            type: "processed",
            facePresent: true,
            lowConfidence: true,
            fused,
            rawPred: frozen,
            smoothed: frozen,
            gazeState: isBlink ? "BLINK" : "FIXATION",
            velocity: 0,
            calibrated: calibrator.isCalibrated(),
            workerMs: Number((performance.now() - t0).toFixed(2)),
          });
          return;
        }

        if (!baseline.set && !isBlink) {
          baselineSamples.push({ x: fused.x, y: fused.y });
          if (baselineSamples.length >= BASELINE_WARMUP) {
            const sumX = baselineSamples.reduce((a, p) => a + p.x, 0);
            const sumY = baselineSamples.reduce((a, p) => a + p.y, 0);
            baseline = { x: sumX / baselineSamples.length, y: sumY / baselineSamples.length, set: true };
          } else {
            // Smooth rolling center while warming up so initial glance never locks cursor off-screen
            const sumX = baselineSamples.reduce((a, p) => a + p.x, 0);
            const sumY = baselineSamples.reduce((a, p) => a + p.y, 0);
            baseline = { x: sumX / baselineSamples.length, y: sumY / baselineSamples.length, set: false };
          }
        }

        const gain = mode === "iris" ? 3.6 : 2.4;
        const rawPred = calibrator.predict(fused.x, fused.y, sens, {
          baselineX: baseline.x,
          baselineY: baseline.y,
          uncalibratedGain: gain,
        });

        // Prevent single-frame landmark glitches from teleporting the cursor
        const guardedPred = isBlink
          ? (filter._last || rawPred)
          : clampCursorJump(filter._last, rawPred, 0.22);

        // Smooth BEFORE velocity classification so normal 24fps webcam noise
        // does not falsely classify steady fixation as SACCADE and block dwell clicks.
        const smoothed = isBlink ? (filter._last || guardedPred) : filter.update(guardedPred.x, guardedPred.y, dt, smooth);
        const stateInfo = classifier.classify(smoothed.x, smoothed.y, sample.avgBlink || 0, nowMs);

        self.postMessage({
          type: "processed",
          facePresent: true,
          lowConfidence: false,
          fused,
          rawPred: guardedPred,
          smoothed,
          gazeState: stateInfo.state,
          velocity: stateInfo.velocity,
          calibrated: calibrator.isCalibrated(),
          workerMs: Number((performance.now() - t0).toFixed(2)),
        });
        return;
      }

      case "resetBaseline": {
        if (msg.sample?.facePresent) {
          const fused = fuseGazeFeatures(msg.sample, msg.mode || "hybrid");
          baselineSamples = [{ x: fused.x, y: fused.y }];
          baseline = { x: fused.x, y: fused.y, set: true };
          let drift = null;
          if (calibrator.isCalibrated()) {
            drift = calibrator.applyDriftCorrection(fused.x, fused.y, 0.5, 0.5, 0.65);
          }
          filter.reset();
          self.postMessage({ type: "baselineUpdated", baseline, drift });
        }
        return;
      }

      case "resetFilter": {
        filter.reset();
        classifier.reset();
        return;
      }

      case "resetCalibration": {
        calibrator.reset();
        baselineSamples = [];
        baseline.set = false;
        filter.reset();
        self.postMessage({ type: "calibrationReset" });
        return;
      }

      case "fitCalibration": {
        const { targetSamples, mappingType } = msg;
        calibrator.reset();
        let totalRejected = 0;
        for (const item of targetSamples || []) {
          const cleaned = rejectVectorOutliers(item.xs, item.ys);
          totalRejected += cleaned.rejected;
          calibrator.addSample(
            trimmedMedian(cleaned.xs),
            trimmedMedian(cleaned.ys),
            item.targetX,
            item.targetY,
          );
        }
        const report = calibrator.fit({ mappingType });
        report.outliersRejected = totalRejected;
        self.postMessage({
          type: "calibrationFit",
          report,
          profile: calibrator.exportProfile(),
          workerMs: Number((performance.now() - t0).toFixed(2)),
        });
        return;
      }

      case "importProfile": {
        const profile = calibrator.importProfile(msg.profile);
        self.postMessage({ type: "profileImported", profile });
        return;
      }

      default:
        return;
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err?.message || "Gaze worker error",
    });
  }
};
