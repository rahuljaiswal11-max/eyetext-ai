// Dedicated Off-Main-Thread ES-Module Web Worker for Pure Eye-Controlled Website Cursor
// Runs Hybrid Gaze Fusion, Low-Confidence Freeze, Jump Clamping, Non-Linear Acceleration,
// One-Euro Adaptive Filtering + Light EMA Smoothing, Fixation/Saccade/Blink Classification,
// MAD Outlier Rejection, and 9-Point Thin-Plate-Spline (TPS) Calibration.

import {
  AdaptiveGazeSmoother,
  GazeCalibrator,
  GazeStateClassifier,
  MIN_TRACK_CONFIDENCE,
  OneEuroFilter2D,
  applyGazeAcceleration,
  clampCursorJump,
  fuseGazeFeatures,
  rejectVectorOutliers,
  trimmedMedian,
} from "./gaze_control.js?v=11";

const calibrator = new GazeCalibrator();
const oneEuro = new OneEuroFilter2D({ minCutoff: 1.15, beta: 2.8, deadZone: 0.004 });
const emaPolish = new AdaptiveGazeSmoother({ minAlpha: 0.34, maxAlpha: 0.88, speedScale: 7.5, deadZone: 0.003 });
const classifier = new GazeStateClassifier({ blinkThreshold: 0.38, saccadeVelThreshold: 2.8 });

const BASELINE_WARMUP = 8;
let baselineSamples = [];
let baseline = { x: 0.5, y: 0.5, set: false };
let lastFrameMs = 0;
let lastOutput = null;

self.onmessage = (event) => {
  const msg = event.data || {};
  const t0 = performance.now();

  try {
    switch (msg.type) {
      case "process": {
        const { sample, mode, sens, smooth, accel, nowMs } = msg;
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
          const frozen = lastOutput || { x: 0.5, y: 0.5 };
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

        // 4-stage ultra-smooth pipeline:
        // 1) Clamp sudden single-frame jumps
        // 2) Apply non-linear acceleration (precise center, effortless corners)
        // 3) Velocity-adaptive One-Euro filter with micro-tremor dead-zone
        // 4) Light adaptive EMA polish (smooth without sluggish lag)
        let smoothed = lastOutput || rawPred;
        let guardedPred = smoothed;
        if (!isBlink) {
          const accelFactor = Number.isFinite(accel) ? accel : 1.15;
          const curved = {
            x: applyGazeAcceleration(rawPred.x, 0.5, accelFactor),
            y: applyGazeAcceleration(rawPred.y, 0.5, accelFactor),
          };
          guardedPred = clampCursorJump(lastOutput, curved, 0.22);
          const euro = oneEuro.update(guardedPred.x, guardedPred.y, dt, smooth);
          smoothed = emaPolish.update(euro.x, euro.y, smooth * 0.55);
          lastOutput = smoothed;
        }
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
          oneEuro.reset();
          emaPolish.reset();
          lastOutput = null;
          self.postMessage({ type: "baselineUpdated", baseline, drift });
        }
        return;
      }

      case "resetFilter": {
        oneEuro.reset();
        emaPolish.reset();
        classifier.reset();
        lastOutput = null;
        return;
      }

      case "resetCalibration": {
        calibrator.reset();
        baselineSamples = [];
        baseline = { x: 0.5, y: 0.5, set: false };
        oneEuro.reset();
        emaPolish.reset();
        lastOutput = null;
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
        const report = calibrator.fit({ mappingType: mappingType || "tps" });
        report.outliersRejected = totalRejected;
        oneEuro.reset();
        emaPolish.reset();
        lastOutput = null;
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
        oneEuro.reset();
        emaPolish.reset();
        lastOutput = null;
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
