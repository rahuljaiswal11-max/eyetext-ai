import assert from "node:assert/strict";
import test from "node:test";
import {
  AdaptiveGazeSmoother,
  BlinkClickGuard,
  DwellController,
  GazeCalibrator,
  clampPointer,
  detectScrollZone,
  getCalibrationTargets,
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
    // Simulated slightly skewed/offset camera gaze coordinates
    const gx = 0.2 + 0.6 * t.x + 0.04 * (t.y - 0.5);
    const gy = 0.18 + 0.62 * t.y - 0.02 * (t.x - 0.5);
    cal.addSample(gx, gy, t.x, t.y);
  }
  const fit = cal.fit();
  assert.ok(cal.isCalibrated());
  assert.ok(fit.meanErrorNorm < 0.02, `Expected low calibration error, got ${fit.meanErrorNorm}`);
  assert.equal(fit.qualityLabel, "Excellent");

  const pred = cal.predict(0.5, 0.49);
  assert.ok(Math.abs(pred.x - 0.5) < 0.05);
  assert.ok(Math.abs(pred.y - 0.5) < 0.05);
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
  // Cooldown prevents immediate accidental repeat click
  const cool = d.update("btn-a", 1300);
  assert.equal(cool.triggered, false);
  assert.equal(cool.progress, 0);
});

test("BlinkClickGuard rejects natural short blinks and accepts deliberate blinks", () => {
  const g = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1000, threshold: 0.6 });
  // Natural quick blink (120 ms) -> ignored
  g.update(0.8, 100);
  assert.equal(g.update(0.1, 220).triggered, false);
  // Deliberate blink (450 ms) -> triggered
  g.update(0.85, 500);
  assert.equal(g.update(0.1, 950).triggered, true);
  // Prolonged closure (1500 ms) -> ignored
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
