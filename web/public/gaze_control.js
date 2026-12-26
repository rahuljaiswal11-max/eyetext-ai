// Pure ESM Reusable Gaze Calibration, Smoothing, Dwell & Blink-Click Safety Module
// Shared by the browser Eye Control tab and automated Node.js regression tests.

/** Normalized calibration target layouts (x, y in [0..1] viewport space). */
export function getCalibrationTargets(count = 5) {
  if (count === 9) {
    return [
      { id: "tl", x: 0.12, y: 0.14 },
      { id: "tc", x: 0.50, y: 0.14 },
      { id: "tr", x: 0.88, y: 0.14 },
      { id: "ml", x: 0.12, y: 0.50 },
      { id: "mc", x: 0.50, y: 0.50 },
      { id: "mr", x: 0.88, y: 0.50 },
      { id: "bl", x: 0.12, y: 0.86 },
      { id: "bc", x: 0.50, y: 0.86 },
      { id: "br", x: 0.88, y: 0.86 },
    ];
  }
  return [
    { id: "mc", x: 0.50, y: 0.50 },
    { id: "tl", x: 0.14, y: 0.16 },
    { id: "tr", x: 0.86, y: 0.16 },
    { id: "bl", x: 0.14, y: 0.84 },
    { id: "br", x: 0.86, y: 0.84 },
  ];
}

export function clampPointer(x, y, width, height) {
  return {
    x: Math.max(0, Math.min(Math.max(1, width) - 1, x)),
    y: Math.max(0, Math.min(Math.max(1, height) - 1, y)),
  };
}

/** Determine hands-free vertical scroll zone from normalized Y in [0..1]. */
export function detectScrollZone(yNorm, zoneRatio = 0.11) {
  if (yNorm <= zoneRatio) return "up";
  if (yNorm >= 1 - zoneRatio) return "down";
  return "none";
}

/** Velocity-adaptive exponential moving average smoother for gaze stability. */
export class AdaptiveGazeSmoother {
  constructor({ minAlpha = 0.10, maxAlpha = 0.58, speedScale = 6.5 } = {}) {
    this.minAlpha = minAlpha;
    this.maxAlpha = maxAlpha;
    this.speedScale = speedScale;
    this.x = null;
    this.y = null;
  }

  reset() {
    this.x = null;
    this.y = null;
  }

  update(rawX, rawY, smoothingStrength = 0.5) {
    if (this.x === null || this.y === null) {
      this.x = rawX;
      this.y = rawY;
      return { x: rawX, y: rawY };
    }
    const speed = Math.hypot(rawX - this.x, rawY - this.y);
    const adaptive = Math.min(1, speed * this.speedScale);
    const baseMin = Math.max(0.04, this.minAlpha * (1.25 - smoothingStrength * 0.7));
    const alpha = baseMin + (this.maxAlpha - baseMin) * adaptive;
    this.x = this.x + alpha * (rawX - this.x);
    this.y = this.y + alpha * (rawY - this.y);
    return { x: this.x, y: this.y };
  }
}

/** Solve small linear system A * x = b via Gaussian elimination with partial pivoting. */
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) continue;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function fitRidgeRegression(features, targets, lambda = 1e-3) {
  const d = features[0].length;
  const XTX = Array.from({ length: d }, () => Array(d).fill(0));
  const XTy = Array(d).fill(0);
  for (let i = 0; i < features.length; i++) {
    const x = features[i];
    const y = targets[i];
    for (let r = 0; r < d; r++) {
      XTy[r] += x[r] * y;
      for (let c = 0; c < d; c++) XTX[r][c] += x[r] * x[c];
    }
  }
  // Regularize non-intercept weights for stability on 5-point calibration.
  for (let r = 1; r < d; r++) XTX[r][r] += lambda;
  return solveLinearSystem(XTX, XTy);
}

/**
 * 5- or 9-point gaze calibrator mapping normalized gaze features [gx, gy]
 * to normalized viewport coordinates [sx, sy] using bilinear ridge regression.
 */
export class GazeCalibrator {
  constructor() {
    this.samples = [];
    this.wx = null;
    this.wy = null;
    this.meanErrorNorm = null;
    this.qualityLabel = "Uncalibrated";
  }

  reset() {
    this.samples = [];
    this.wx = null;
    this.wy = null;
    this.meanErrorNorm = null;
    this.qualityLabel = "Uncalibrated";
  }

  isCalibrated() {
    return Array.isArray(this.wx) && Array.isArray(this.wy);
  }

  addSample(gx, gy, targetX, targetY) {
    this.samples.push({ gx, gy, targetX, targetY });
  }

  _basis(gx, gy) {
    return [1, gx, gy, gx * gy];
  }

  fit() {
    if (this.samples.length < 4) {
      throw new Error("Need at least 4 calibration samples to fit gaze mapping.");
    }
    const X = this.samples.map((s) => this._basis(s.gx, s.gy));
    const tx = this.samples.map((s) => s.targetX);
    const ty = this.samples.map((s) => s.targetY);
    this.wx = fitRidgeRegression(X, tx, 2e-3);
    this.wy = fitRidgeRegression(X, ty, 2e-3);

    let errSum = 0;
    for (const s of this.samples) {
      const p = this.predict(s.gx, s.gy);
      errSum += Math.hypot(p.x - s.targetX, p.y - s.targetY);
    }
    this.meanErrorNorm = errSum / this.samples.length;
    if (this.meanErrorNorm <= 0.06) this.qualityLabel = "Excellent";
    else if (this.meanErrorNorm <= 0.11) this.qualityLabel = "Good";
    else if (this.meanErrorNorm <= 0.18) this.qualityLabel = "Fair";
    else this.qualityLabel = "Needs Recalibration";

    return {
      sampleCount: this.samples.length,
      meanErrorNorm: Number(this.meanErrorNorm.toFixed(4)),
      qualityLabel: this.qualityLabel,
    };
  }

  predict(gx, gy, sensitivity = 1.0) {
    if (!this.isCalibrated()) {
      const cx = 0.5 + (gx - 0.5) * 1.4 * sensitivity;
      const cy = 0.5 + (gy - 0.5) * 1.4 * sensitivity;
      return { x: Math.max(0, Math.min(1, cx)), y: Math.max(0, Math.min(1, cy)) };
    }
    const f = this._basis(gx, gy);
    let px = 0, py = 0;
    for (let i = 0; i < f.length; i++) {
      px += this.wx[i] * f[i];
      py += this.wy[i] * f[i];
    }
    const sx = 0.5 + (px - 0.5) * sensitivity;
    const sy = 0.5 + (py - 0.5) * sensitivity;
    return { x: Math.max(0, Math.min(1, sx)), y: Math.max(0, Math.min(1, sy)) };
  }
}

/** Dwell-to-click state machine with cooldown to prevent repeated accidental clicks. */
export class DwellController {
  constructor({ dwellMs = 1100, cooldownMs = 850 } = {}) {
    this.dwellMs = dwellMs;
    this.cooldownMs = cooldownMs;
    this.activeTargetId = null;
    this.enteredAt = 0;
    this.cooldownUntil = 0;
  }

  reset() {
    this.activeTargetId = null;
    this.enteredAt = 0;
  }

  update(targetId, nowMs) {
    if (!targetId) {
      this.activeTargetId = null;
      this.enteredAt = 0;
      return { progress: 0, triggered: false, targetId: null };
    }
    if (nowMs < this.cooldownUntil) {
      return { progress: 0, triggered: false, targetId };
    }
    if (targetId !== this.activeTargetId) {
      this.activeTargetId = targetId;
      this.enteredAt = nowMs;
      return { progress: 0, triggered: false, targetId };
    }
    const elapsed = nowMs - this.enteredAt;
    const progress = Math.max(0, Math.min(1, elapsed / Math.max(250, this.dwellMs)));
    if (elapsed >= this.dwellMs) {
      this.cooldownUntil = nowMs + this.cooldownMs;
      this.activeTargetId = null;
      this.enteredAt = 0;
      return { progress: 1, triggered: true, targetId };
    }
    return { progress, triggered: false, targetId };
  }
}

/**
 * Accidental-click guard for optional blink-to-click.
 * Accepts deliberate sustained blinks in [minMs, maxMs] and ignores fast natural
 * blinks (< minMs) or prolonged eye closures (> maxMs), with cooldown gating.
 */
export class BlinkClickGuard {
  constructor({ minMs = 260, maxMs = 950, cooldownMs = 1100, threshold = 0.62 } = {}) {
    this.minMs = minMs;
    this.maxMs = maxMs;
    this.cooldownMs = cooldownMs;
    this.threshold = threshold;
    this.closedAt = null;
    this.cooldownUntil = 0;
  }

  reset() {
    this.closedAt = null;
  }

  update(blinkScore, nowMs) {
    if (blinkScore >= this.threshold) {
      if (this.closedAt === null) this.closedAt = nowMs;
      return { triggered: false, holding: true, durationMs: nowMs - this.closedAt };
    }
    if (this.closedAt !== null) {
      const durationMs = nowMs - this.closedAt;
      this.closedAt = null;
      const valid = durationMs >= this.minMs && durationMs <= this.maxMs && nowMs >= this.cooldownUntil;
      if (valid) {
        this.cooldownUntil = nowMs + this.cooldownMs;
        return { triggered: true, holding: false, durationMs };
      }
      return { triggered: false, holding: false, durationMs };
    }
    return { triggered: false, holding: false, durationMs: 0 };
  }
}
