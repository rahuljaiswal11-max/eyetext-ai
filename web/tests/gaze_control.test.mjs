import assert from "node:assert/strict";
import test from "node:test";
import {
  AdaptiveGazeSmoother,
  BlinkClickGuard,
  DwellController,
  GazeCalibrator,
  clampPointer,
  detectScrollZone,
  fuseGazeFeatures,
  getCalibrationTargets,
  trimmedMedian,
} from "../public/gaze_control.js";

test("getCalibrationTargets supports both 5-point and 9-point layouts", () => {
  const t5 = getCalibrationTargets(5);
  const t9 = getCalibrationTargets(9);
  assert.equal(t5.length, 5);
  assert.equal(t9.length, 9);
  for (const t of [...t5, ...t9]) {
    assert.ok(t.x >= 0 && t.x <= 1);
    assert.ok(t.y >= 0 && t.y <= 1);
  }
});

test("GazeCalibrator accurately fits 5-point and 9-point gaze mappings", () => {
  const cal = new GazeCalibrator();
  for (const t of getCalibrationTargets(9)) {
    const gx = 0.2 + 0.6 * t.x + 0.04 * (t.y - 0.5);
    const gy = 0.18 + 0.62 * t.y - 0.02 * (t.x - 0.5);
    cal.addSample(gx, gy, t.x, t.y);
  }
  const fit = cal.fit();
  assert.ok(cal.isCalibrated());
  assert.ok(fit.meanErrorNorm < 0.02, `Expected low calibration error, got ${fit.meanErrorNorm}`);
  assert.equal(fit.qualityLabel, "Excellent");
  assert.equal(fit.pointDiagnostics.length, 9);

  const pred = cal.predict(0.5, 0.49);
  assert.ok(Math.abs(pred.x - 0.5) < 0.05);
  assert.ok(Math.abs(pred.y - 0.5) < 0.05);
});

test("GazeCalibrator handles narrow real-webcam iris spans without shrinking to center", () => {
  const cal = new GazeCalibrator();
  for (const t of getCalibrationTargets(5)) {
    // Realistic webcam iris sweep is only ~0.12 wide ([0.44..0.56])
    const gx = 0.44 + 0.12 * t.x;
    const gy = 0.45 + 0.10 * t.y;
    cal.addSample(gx, gy, t.x, t.y);
  }
  const fit = cal.fit();
  assert.equal(fit.spreadWarning, false);
  assert.ok(fit.meanErrorNorm < 0.05, `Narrow span error should be tiny with Z-score scaling, got ${fit.meanErrorNorm}`);
  const rightCorner = cal.predict(0.56, 0.45);
  assert.ok(rightCorner.x > 0.85, `Expected pointer to reach right edge, got ${rightCorner.x}`);
  assert.ok(rightCorner.y < 0.18, `Expected pointer to reach top edge, got ${rightCorner.y}`);
});

test("fuseGazeFeatures combines iris, blendshape, and head pose in hybrid mode", () => {
  const irisOnly = fuseGazeFeatures({ gazeX: 0.3, gazeY: 0.4, yawDeg: 10, pitchDeg: -5 }, "iris");
  assert.equal(irisOnly.x, 0.3);
  assert.equal(irisOnly.y, 0.4);

  const hybridRight = fuseGazeFeatures({ gazeX: 0.6, gazeY: 0.5, blendGazeX: 0.65, yawDeg: 10, pitchDeg: 0, mirrored: false }, "hybrid");
  assert.ok(hybridRight.x > 0.65, `Expected head+eye fusion to steer right, got ${hybridRight.x}`);

  const hybridMirror = fuseGazeFeatures({ gazeX: 0.4, gazeY: 0.5, blendGazeX: 0.35, yawDeg: 10, pitchDeg: 0, mirrored: true }, "hybrid");
  assert.ok(hybridMirror.x < 0.35, `Expected mirrored yaw to steer left, got ${hybridMirror.x}`);
});

test("trimmedMedian rejects blink/saccade outliers", () => {
  const m = trimmedMedian([0.49, 0.50, 0.51, 0.50, 0.50, 0.99, 0.01, 0.50]);
  assert.ok(Math.abs(m - 0.50) < 0.01, `Expected outlier-resistant median near 0.50, got ${m}`);
});

test("GazeCalibrator.predict centers around baseline when uncalibrated", () => {
  const cal = new GazeCalibrator();
  const centered = cal.predict(0.46, 0.54, 1.0, { baselineX: 0.46, baselineY: 0.54, uncalibratedGain: 4.0 });
  assert.equal(centered.x, 0.5);
  assert.equal(centered.y, 0.5);
  const shiftedRight = cal.predict(0.56, 0.54, 1.0, { baselineX: 0.46, baselineY: 0.54, uncalibratedGain: 4.0 });
  assert.ok(shiftedRight.x > 0.85, `Expected strong rightward sweep, got ${shiftedRight.x}`);
});

test("AdaptiveGazeSmoother dampens jitter while tracking large jumps", () => {
  const s = new AdaptiveGazeSmoother();
  const p0 = s.update(0.5, 0.5, 0.6);
  assert.equal(p0.x, 0.5);
  const smallJitter = s.update(0.52, 0.5, 0.6);
  assert.ok(smallJitter.x > 0.5 && smallJitter.x < 0.51, "Small jitter should be strongly smoothed");
  const jump = s.update(0.9, 0.5, 0.6);
  assert.ok(jump.x > 0.65, "Large saccade should move quickly");
});

test("DwellController progresses smoothly, triggers once, and applies cooldown", () => {
  const d = new DwellController({ dwellMs: 1000, cooldownMs: 800 });
  assert.equal(d.update("btn-a", 0).triggered, false);
  const mid = d.update("btn-a", 500);
  assert.ok(Math.abs(mid.progress - 0.5) < 1e-6);
  const hit = d.update("btn-a", 1050);
  assert.equal(hit.triggered, true);
  const cool = d.update("btn-a", 1300);
  assert.equal(cool.triggered, false);
  assert.equal(cool.progress, 0);
});

test("BlinkClickGuard rejects natural short blinks and accepts deliberate blinks", () => {
  const g = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1000, threshold: 0.6 });
  g.update(0.8, 100);
  assert.equal(g.update(0.1, 220).triggered, false);
  g.update(0.85, 500);
  assert.equal(g.update(0.1, 950).triggered, true);
  g.update(0.85, 2500);
  assert.equal(g.update(0.1, 4000).triggered, false);
});

test("detectScrollZone and clampPointer respect boundaries", () => {
  assert.equal(detectScrollZone(0.05), "up");
  assert.equal(detectScrollZone(0.95), "down");
  assert.equal(detectScrollZone(0.5), "none");
  const clamped = clampPointer(-20, 9999, 1280, 720);
  assert.deepEqual(clamped, { x: 0, y: 719 });
});
