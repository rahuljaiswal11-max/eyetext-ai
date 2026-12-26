import assert from "node:assert/strict";
import test from "node:test";
import {
  MESH_THEMES,
  computeBurstSnrGain,
  enhanceAdaptiveContrast,
  estimateBinocularVergence,
  estimateCornealNormal,
  inpaintSpecularHotspots,
  stackBurstFrames,
} from "../public/cv_math.js";

test("MESH_THEMES includes Red Lock, Cyber Cyan, and Emerald specs", () => {
  assert.equal(MESH_THEMES.red.mesh, "rgba(239, 68, 68, 0.32)");
  assert.equal(MESH_THEMES.red.meshWidth, 0.7);
  assert.equal(MESH_THEMES.red.contour, "#FF2A2A");
  assert.equal(MESH_THEMES.red.contourGlow, 6);
  assert.equal(MESH_THEMES.red.reticle, "#FF1744");
  assert.ok(MESH_THEMES.cyan);
  assert.ok(MESH_THEMES.emerald);
});

test("estimateCornealNormal produces normalized forward-pointing unit vector", () => {
  const n = estimateCornealNormal(0.25, -0.15, 8, -4);
  const mag = Math.hypot(n[0], n[1], n[2]);
  assert.ok(Math.abs(mag - 1.0) < 1e-6);
  assert.ok(n[2] > 0);
});

test("estimateBinocularVergence scales distance inversely with IPD and computes vergence angle", () => {
  const near = estimateBinocularVergence(180, 1280);
  const far = estimateBinocularVergence(90, 1280);
  assert.ok(Math.abs(near.distanceCm * 2 - far.distanceCm) <= 0.5);
  assert.ok(near.vergenceAngleDeg > far.vergenceAngleDeg);
  assert.equal(near.intersectionCm.length, 3);
});

test("inpaintSpecularHotspots suppresses isolated saturated glint pixels", () => {
  const w = 32, h = 32;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 100; rgba[i + 1] = 100; rgba[i + 2] = 100; rgba[i + 3] = 255;
  }
  const idx = (16 * w + 16) * 4;
  rgba[idx] = 255; rgba[idx + 1] = 255; rgba[idx + 2] = 255;
  const cleaned = inpaintSpecularHotspots(rgba, w, h, 250);
  assert.ok(cleaned[idx] < 140);
});

test("stackBurstFrames improves SNR (+dB) over single noisy frame", () => {
  const w = 64, h = 48;
  const base = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const val = x > 16 && x < 48 && y > 10 && y < 38 ? 220 : 80;
      const p = (y * w + x) * 4;
      base[p] = val; base[p + 1] = val; base[p + 2] = val; base[p + 3] = 255;
    }
  }
  // Deterministic pseudo-random noise
  let seed = 1337;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const frames = Array.from({ length: 6 }, () => {
    const f = new Uint8ClampedArray(base.length);
    for (let i = 0; i < base.length; i += 4) {
      const n = rand() * 34;
      const v = Math.max(0, Math.min(255, Math.round(base[i] + n)));
      f[i] = v; f[i + 1] = v; f[i + 2] = v; f[i + 3] = 255;
    }
    return f;
  });

  const stacked = stackBurstFrames(frames, w, h, { inpaint: false, sharpenAmount: 0 });
  assert.ok(stacked.snrGainDb > 4.0, `Expected >4 dB gain, got ${stacked.snrGainDb}`);
  const check = computeBurstSnrGain(frames[0], stacked.stacked, w, h);
  assert.equal(check.snrGainDb, stacked.snrGainDb);

  const enh = enhanceAdaptiveContrast(stacked.stacked, w, h, 1.0);
  assert.equal(enh.length, base.length);
});

import { assessCameraQuality } from "../public/cv_math.js";

test("assessCameraQuality rejects missing face, blur, low light, and distant eye", () => {
  assert.equal(assessCameraQuality({ facePresent: false }).status, "reject");
  assert.equal(
    assessCameraQuality({ width: 1280, height: 720, sharpness: 25, brightness: 120, ipdPx: 140, facePresent: true }).status,
    "reject",
  );
  assert.equal(
    assessCameraQuality({ width: 1280, height: 720, sharpness: 250, brightness: 20, ipdPx: 140, facePresent: true }).status,
    "reject",
  );
  assert.equal(
    assessCameraQuality({ width: 1280, height: 720, sharpness: 250, brightness: 125, ipdPx: 30, facePresent: true }).status,
    "reject",
  );
  const ok = assessCameraQuality({ width: 1280, height: 720, sharpness: 260, brightness: 125, ipdPx: 150, facePresent: true });
  assert.equal(ok.status, "good");
  assert.equal(ok.ocrSafe, true);
});
