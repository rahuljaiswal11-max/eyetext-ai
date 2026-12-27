import assert from "node:assert/strict";
import test from "node:test";
import {
  ACCURACY_GATE_THRESHOLD_NORM,
  AdaptiveGazeSmoother,
  BlinkClickGuard,
  DwellController,
  GazeCalibrator,
  GazeStateClassifier,
  MIN_TRACK_CONFIDENCE,
  OneEuroFilter2D,
  applyGazeAcceleration,
  clampCursorJump,
  clampPointer,
  detectScrollZone,
  findMagneticTarget,
  fuseGazeFeatures,
  getCalibrationTargets,
  rejectVectorOutliers,
  trimmedMedian,
} from "../public/gaze_control.js";
import {
  MessageHistory,
  ScrollInertia,
  predictNextWords,
} from "../public/aac_module.js";

test("getCalibrationTargets supports 5, 6, 9, and 13-point layouts", () => {
  for (const n of [5, 6, 9, 13]) {
    const t = getCalibrationTargets(n);
    assert.equal(t.length, n);
    for (const p of t) assert.ok(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1);
  }
});

test("GazeCalibrator TPS and Polynomial models handle nonlinear distortion accurately", () => {
  for (const [points, model] of [[6, "poly"], [9, "tps"], [13, "tps"]]) {
    const cal = new GazeCalibrator();
    for (const t of getCalibrationTargets(points)) {
      const cx = t.x - 0.5, cy = t.y - 0.5;
      const r2 = cx * cx + cy * cy;
      // Nonlinear barrel-warped narrow webcam iris coordinates
      const gx = 0.5 + 0.14 * cx * (1 + 0.35 * r2) + 0.015 * cy;
      const gy = 0.5 + 0.12 * cy * (1 + 0.25 * r2) - 0.012 * cx;
      cal.addSample(gx, gy, t.x, t.y);
    }
    const fit = cal.fit({ mappingType: model });
    assert.equal(fit.mappingType, model);
    assert.equal(fit.gatePassed, true);
    assert.ok(fit.meanErrorNorm < 0.06, `${points}-pt ${model} error too high: ${fit.meanErrorNorm}`);
    assert.equal(fit.pointDiagnostics.length, points);
  }
});

test("Drift compensation re-anchors center without wiping TPS calibration", () => {
  const cal = new GazeCalibrator();
  for (const t of getCalibrationTargets(9)) {
    cal.addSample(0.44 + 0.12 * t.x, 0.45 + 0.10 * t.y, t.x, t.y);
  }
  cal.fit({ mappingType: "tps" });
  const drift = cal.applyDriftCorrection(0.515, 0.51, 0.5, 0.5, 1.0);
  assert.ok(Math.abs(drift.driftX) > 0.05);
  const corrected = cal.predict(0.515, 0.51);
  assert.ok(Math.abs(corrected.x - 0.5) < 0.03);
  assert.ok(Math.abs(corrected.y - 0.5) < 0.03);
});

test("Anonymized calibration profile export/import roundtrips cleanly", () => {
  const cal = new GazeCalibrator();
  for (const t of getCalibrationTargets(6)) {
    cal.addSample(0.42 + 0.16 * t.x, 0.43 + 0.14 * t.y, t.x, t.y);
  }
  cal.fit({ mappingType: "tps" });
  const prof = cal.exportProfile();
  assert.equal(prof.anonymized, true);
  assert.equal(prof.samples, undefined);

  const restored = new GazeCalibrator();
  restored.importProfile(prof);
  assert.equal(restored.isCalibrated(), true);
  const a = cal.predict(0.52, 0.48);
  const b = restored.predict(0.52, 0.48);
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1e-6);
});

test("Accuracy gate blocks poor calibration (> 14% mean error)", () => {
  const cal = new GazeCalibrator();
  // Conflicting/noisy samples that force large residual error
  const targets = getCalibrationTargets(6);
  targets.forEach((t, i) => cal.addSample(0.5 + (i % 2) * 0.01, 0.5 + (i % 3) * 0.01, t.x, t.y));
  const fit = cal.fit({ mappingType: "bilinear" });
  assert.ok(fit.meanErrorNorm > ACCURACY_GATE_THRESHOLD_NORM);
  assert.equal(fit.gatePassed, false);
});

test("rejectVectorOutliers drops extreme MAD blink/saccade spikes", () => {
  const xs = [0.50, 0.51, 0.49, 0.50, 0.50, 0.98, 0.02, 0.50];
  const ys = [0.50, 0.49, 0.51, 0.50, 0.50, 0.95, 0.04, 0.50];
  const res = rejectVectorOutliers(xs, ys);
  assert.equal(res.rejected, 2);
  assert.ok(Math.abs(trimmedMedian(res.xs) - 0.5) < 0.01);
});

test("OneEuroFilter2D dampens jitter and tracks rapid saccades", () => {
  const f = new OneEuroFilter2D();
  const p0 = f.update(0.5, 0.5, 1 / 30, 0.7);
  assert.equal(p0.x, 0.5);
  const jit = f.update(0.525, 0.5, 1 / 30, 0.7);
  assert.ok(jit.x > 0.5 && jit.x < 0.52);
  const jump = f.update(0.95, 0.5, 1 / 30, 0.7);
  assert.ok(jump.x > 0.68);
});

test("GazeStateClassifier detects BLINK, SACCADE, and FIXATION", () => {
  const c = new GazeStateClassifier({ blinkThreshold: 0.38, saccadeVelThreshold: 1.4 });
  assert.equal(c.classify(0.5, 0.5, 0.0, 0).state, "FIXATION");
  assert.equal(c.classify(0.505, 0.502, 0.0, 33).state, "FIXATION");
  assert.equal(c.classify(0.9, 0.5, 0.0, 66).state, "SACCADE");
  assert.equal(c.classify(0.9, 0.5, 0.72, 100).state, "BLINK");
});

test("fuseGazeFeatures auto-transitions to head-stabilized hybrid when face is far", () => {
  const closeIris = fuseGazeFeatures({ gazeX: 0.3, gazeY: 0.4, yawDeg: 12, faceWidthPct: 26 }, "iris");
  assert.equal(closeIris.autoTransitioned, false);
  assert.equal(closeIris.headWeightUsed, 0);

  const farIris = fuseGazeFeatures({ gazeX: 0.5, gazeY: 0.5, yawDeg: 12, faceWidthPct: 12 }, "iris");
  assert.equal(farIris.autoTransitioned, true);
  assert.ok(farIris.headWeightUsed > 0.3);
  assert.ok(farIris.x > 0.6);
});

test("DwellController enforces 1.6x anti-Midas-touch multiplier on destructive targets", () => {
  const d = new DwellController({ dwellMs: 1000, cooldownMs: 800, destructiveMultiplier: 1.6, graceMs: 240 });
  d.update("clear-text", 0);
  assert.equal(d.update("clear-text", 1100).triggered, false);
  assert.equal(d.update("clear-text", 1650).triggered, true);
  assert.equal(d.update("clear-text", 1900).triggered, false); // cooldown
});

test("DwellController grace window preserves progress across brief border jitter", () => {
  const d = new DwellController({ dwellMs: 1000, cooldownMs: 500, graceMs: 240 });
  d.update("btn-water", 0);
  const mid = d.update("btn-water", 600);
  assert.ok(mid.progress >= 0.59);
  // Brief 120ms slip off the edge should NOT reset progress
  const slip = d.update(null, 720);
  assert.ok(slip.progress >= 0.59);
  // Returning within grace period finishes dwell cleanly
  assert.equal(d.update("btn-water", 1050).triggered, true);
});

test("AAC prediction, undo/redo history, and scroll inertia work reliably", () => {
  const next = predictNextWords("I need ", [{ text: "water please" }], 4);
  assert.ok(next.includes("water"));
  const comp = predictNextWords("HEL", [], 3);
  assert.ok(comp.includes("HELLO"));

  const hist = new MessageHistory("");
  hist.push("Hello");
  hist.push("Hello world");
  assert.equal(hist.undo(), "Hello");
  assert.equal(hist.undo(), "");
  assert.equal(hist.redo(), "Hello");

  const sc = new ScrollInertia();
  assert.ok(sc.step("down") > 0);
  assert.ok(sc.step("down") > 0);
  assert.ok(sc.step("none") >= 0);
});

test("BlinkClickGuard and legacy helpers remain intact", () => {
  const s = new AdaptiveGazeSmoother();
  s.update(0.5, 0.5, 0.6);
  assert.ok(s.update(0.52, 0.5, 0.6).x < 0.51);
  const g = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1000, threshold: 0.6 });
  g.update(0.8, 100);
  assert.equal(g.update(0.1, 220).triggered, false);
  g.update(0.85, 500);
  assert.equal(g.update(0.1, 950).triggered, true);
  assert.equal(detectScrollZone(0.05), "up");
  assert.deepEqual(clampPointer(-10, 9999, 1280, 720), { x: 0, y: 719 });
});

test("findMagneticTarget prefers direct hits, snaps nearby gaze, and ignores far misses", () => {
  const rects = [
    { id: "key-H", left: 100, top: 100, right: 150, bottom: 150 },
    { id: "key-J", left: 170, top: 100, right: 220, bottom: 150 },
  ];
  const direct = findMagneticTarget(120, 120, rects, 26);
  assert.equal(direct.id, "key-H");
  assert.equal(direct.snapped, false);
  assert.equal(direct.dist, 0);

  const snapped = findMagneticTarget(162, 125, rects, 26);
  assert.equal(snapped.id, "key-J");
  assert.equal(snapped.snapped, true);
  assert.equal(snapped.dist, 8);

  const miss = findMagneticTarget(400, 400, rects, 26);
  assert.equal(miss, null);
});

test("fuseGazeFeatures maps left, right, up, down, and diagonal gaze + head pose consistently", () => {
  const left = fuseGazeFeatures({ gazeX: 0.25, gazeY: 0.5, blendGazeX: 0.25, blendGazeY: 0.5, yawDeg: 6, pitchDeg: 0, mirrored: true }, "hybrid");
  assert.ok(left.x < 0.42, `expected left x < 0.42, got ${left.x}`);

  const right = fuseGazeFeatures({ gazeX: 0.75, gazeY: 0.5, blendGazeX: 0.75, blendGazeY: 0.5, yawDeg: -6, pitchDeg: 0, mirrored: true }, "hybrid");
  assert.ok(right.x > 0.58, `expected right x > 0.58, got ${right.x}`);

  // In MediaPipe right-handed canonical face space, tilting head UP gives negative pitchDeg
  const up = fuseGazeFeatures({ gazeX: 0.5, gazeY: 0.30, blendGazeX: 0.5, blendGazeY: 0.30, yawDeg: 0, pitchDeg: -6, mirrored: true }, "hybrid");
  assert.ok(up.y < 0.40, `expected up y < 0.40, got ${up.y}`);

  const down = fuseGazeFeatures({ gazeX: 0.5, gazeY: 0.70, blendGazeX: 0.5, blendGazeY: 0.70, yawDeg: 0, pitchDeg: 6, mirrored: true }, "hybrid");
  assert.ok(down.y > 0.60, `expected down y > 0.60, got ${down.y}`);

  const diagUpRight = fuseGazeFeatures({ gazeX: 0.75, gazeY: 0.30, blendGazeX: 0.75, blendGazeY: 0.30, yawDeg: -5, pitchDeg: -5, mirrored: true }, "hybrid");
  assert.ok(diagUpRight.x > 0.58 && diagUpRight.y < 0.40, `expected diag up-right, got (${diagUpRight.x}, ${diagUpRight.y})`);
});

test("clampCursorJump prevents sudden single-frame teleport jumps and preserves smooth moves", () => {
  assert.equal(MIN_TRACK_CONFIDENCE, 0.45);
  const smooth = clampCursorJump({ x: 0.5, y: 0.5 }, { x: 0.55, y: 0.52 }, 0.22);
  assert.equal(smooth.x, 0.55);
  assert.equal(smooth.y, 0.52);

  const clamped = clampCursorJump({ x: 0.2, y: 0.2 }, { x: 0.9, y: 0.9 }, 0.22);
  const stepDist = Math.hypot(clamped.x - 0.2, clamped.y - 0.2);
  assert.ok(Math.abs(stepDist - 0.22) < 1e-6, `expected clamped step 0.22, got ${stepDist}`);
});

test("applyGazeAcceleration steadies center, preserves corners, and 4-stage smoothing holds fixed point", () => {
  assert.equal(applyGazeAcceleration(0.5, 0.5, 1.25), 0.5);
  assert.equal(applyGazeAcceleration(0, 0.5, 1.25), 0);
  assert.equal(applyGazeAcceleration(1, 0.5, 1.25), 1);
  // Subtle damping near center when accel > 1
  const linear = applyGazeAcceleration(0.6, 0.5, 1.0);
  const damped = applyGazeAcceleration(0.6, 0.5, 1.25);
  assert.ok(Math.abs(damped - 0.5) < Math.abs(linear - 0.5));

  // Fixed-point stability under micro-jitter
  const f = new OneEuroFilter2D({ minCutoff: 1.15, beta: 2.8, deadZone: 0.004 });
  let last = f.update(0.5, 0.5, 1 / 30, 0.5);
  for (let i = 0; i < 20; i++) {
    const jitter = (i % 2 === 0 ? 1 : -1) * 0.003;
    last = f.update(0.5 + jitter, 0.5 - jitter, 1 / 30, 0.5);
  }
  assert.ok(Math.hypot(last.x - 0.5, last.y - 0.5) < 0.005, `expected steady center, got (${last.x}, ${last.y})`);
});
