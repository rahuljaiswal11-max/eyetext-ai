// Pure ESM Gaze Engine: Hybrid Fusion, One-Euro Filter, Blink/Saccade/Fixation
// Classifier, 5/6/9/13-pt Polynomial & Thin-Plate-Spline (TPS) Calibration,
// MAD Outlier Rejection, Drift Compensation, Accuracy Gate & Anti-Midas-Touch Dwell.
// Shared identically across Browser, Web Worker, and Node.js automated tests.

export const ACCURACY_GATE_THRESHOLD_NORM = 0.14; // 14% screen mean residual
export const MIN_TRACK_CONFIDENCE = 0.45; // Freeze cursor below this tracking confidence

/** Normalized calibration target layouts (x, y in [0..1] viewport space). */
export function getCalibrationTargets(count = 6) {
  if (count === 13) {
    return [
      { id: "tl", x: 0.08, y: 0.10 }, { id: "tc", x: 0.50, y: 0.10 }, { id: "tr", x: 0.92, y: 0.10 },
      { id: "ul", x: 0.28, y: 0.30 }, { id: "ur", x: 0.72, y: 0.30 },
      { id: "ml", x: 0.08, y: 0.50 }, { id: "mc", x: 0.50, y: 0.50 }, { id: "mr", x: 0.92, y: 0.50 },
      { id: "ll", x: 0.28, y: 0.70 }, { id: "lr", x: 0.72, y: 0.70 },
      { id: "bl", x: 0.08, y: 0.88 }, { id: "bc", x: 0.50, y: 0.88 }, { id: "br", x: 0.92, y: 0.88 },
    ];
  }
  if (count === 9) {
    return [
      { id: "tl", x: 0.10, y: 0.12 }, { id: "tc", x: 0.50, y: 0.12 }, { id: "tr", x: 0.90, y: 0.12 },
      { id: "ml", x: 0.10, y: 0.50 }, { id: "mc", x: 0.50, y: 0.50 }, { id: "mr", x: 0.90, y: 0.50 },
      { id: "bl", x: 0.10, y: 0.86 }, { id: "bc", x: 0.50, y: 0.86 }, { id: "br", x: 0.90, y: 0.86 },
    ];
  }
  if (count === 6) {
    return [
      { id: "tl", x: 0.12, y: 0.14 }, { id: "tc", x: 0.50, y: 0.14 }, { id: "tr", x: 0.88, y: 0.14 },
      { id: "bl", x: 0.12, y: 0.84 }, { id: "mc", x: 0.50, y: 0.50 }, { id: "br", x: 0.88, y: 0.84 },
    ];
  }
  return [
    { id: "tl", x: 0.14, y: 0.16 },
    { id: "tr", x: 0.86, y: 0.16 },
    { id: "mc", x: 0.50, y: 0.50 },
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
export function detectScrollZone(yNorm, zoneRatio = 0.09) {
  if (yNorm <= zoneRatio) return "up";
  if (yNorm >= 1 - zoneRatio) return "down";
  return "none";
}

/** Robust median of numeric array. */
function median(values) {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Compute robust trimmed median of a numeric array (resists outlier gaze jumps). */
export function trimmedMedian(values) {
  if (!values || !values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const trim = sorted.length >= 6 ? Math.floor(sorted.length * 0.2) : 0;
  const sliced = sorted.slice(trim, sorted.length - trim);
  return median(sliced);
}

/**
 * Reject 2D gaze vector outliers using Median Absolute Deviation (MAD)
 * before averaging calibration fixation samples.
 */
export function rejectVectorOutliers(xs, ys, zThreshold = 2.6) {
  if (!xs.length || xs.length !== ys.length) return { xs: [], ys: [], rejected: 0 };
  if (xs.length < 5) return { xs: [...xs], ys: [...ys], rejected: 0 };

  const mx = median(xs), my = median(ys);
  const dists = xs.map((x, i) => Math.hypot(x - mx, ys[i] - my));
  const medDist = median(dists);
  const mad = median(dists.map((d) => Math.abs(d - medDist)));
  const scale = Math.max(mad * 1.4826, 0.008);

  const outX = [], outY = [];
  let rejected = 0;
  for (let i = 0; i < xs.length; i++) {
    if ((dists[i] - medDist) / scale <= zThreshold) {
      outX.push(xs[i]);
      outY.push(ys[i]);
    } else {
      rejected++;
    }
  }
  if (outX.length < 3) return { xs: [...xs], ys: [...ys], rejected: 0 };
  return { xs: outX, ys: outY, rejected };
}

/**
 * True Hybrid Gaze Fusion combining:
 * - Roll-compensated binocular iris ratios
 * - MediaPipe 3D eye-look blendshapes
 * - Head pose (yaw/pitch)
 * - Smooth automatic transition toward head-stabilized hybrid tracking when
 *   face distance is far (`faceWidthPct < 19%`), preventing Iris-Only jitter spikes.
 */
export function fuseGazeFeatures(sample = {}, mode = "hybrid") {
  const irisX = Number.isFinite(sample.gazeX) ? sample.gazeX : 0.5;
  const irisY = Number.isFinite(sample.gazeY) ? sample.gazeY : 0.5;
  const faceWidthPct = Number.isFinite(sample.faceWidthPct) ? sample.faceWidthPct : 22;
  const rollRad = ((Number.isFinite(sample.rollDeg) ? sample.rollDeg : 0) * Math.PI) / 180;

  // Compensate subtle head roll on iris offset vector
  const dx = irisX - 0.5;
  const dy = irisY - 0.5;
  const rIrisX = 0.5 + dx * Math.cos(-rollRad) - dy * Math.sin(-rollRad);
  const rIrisY = 0.5 + dx * Math.sin(-rollRad) + dy * Math.cos(-rollRad);

  // Smooth auto-blend factor when user requests "iris" but sits far away
  const farBlend = mode === "iris"
    ? (faceWidthPct < 19 ? Math.min(0.85, Math.max(0, (19 - faceWidthPct) / 8) * 0.85) : 0)
    : 1;

  if (mode === "iris" && farBlend === 0) {
    return {
      x: Math.max(0, Math.min(1, rIrisX)),
      y: Math.max(0, Math.min(1, rIrisY)),
      headWeightUsed: 0,
      autoTransitioned: false,
    };
  }

  const yawDeg = Number.isFinite(sample.yawDeg) ? sample.yawDeg : 0;
  const pitchDeg = Number.isFinite(sample.pitchDeg) ? sample.pitchDeg : 0;
  const yawSigned = sample.mirrored ? -yawDeg : yawDeg;

  const headX = 0.5 + yawSigned / 24;
  // In MediaPipe right-handed canonical face space (+Y up, +Z toward camera),
  // tilting head UP yields negative pitchDeg -> smaller screen Y (< 0.5).
  const headY = 0.5 + pitchDeg / 18;

  const blendX = Number.isFinite(sample.blendGazeX) ? sample.blendGazeX : null;
  const blendY = Number.isFinite(sample.blendGazeY) ? sample.blendGazeY : null;

  const eyeX = blendX !== null ? rIrisX * 0.42 + blendX * 0.58 : rIrisX;
  const eyeY = blendY !== null ? rIrisY * 0.30 + blendY * 0.70 : rIrisY;

  // Smoothly boost head-pose stability when user sits far away (low iris px span)
  const farBoost = faceWidthPct < 19 ? Math.min(0.18, ((19 - faceWidthPct) / 12) * 0.18) : 0;
  const wHeadX = Math.min(0.75, (0.50 + farBoost) * farBlend);
  const wHeadY = Math.min(0.78, (0.54 + farBoost) * farBlend);

  const fusedX = eyeX * (1 - wHeadX) + headX * wHeadX;
  const fusedY = eyeY * (1 - wHeadY) + headY * wHeadY;
  return {
    x: Math.max(0, Math.min(1, fusedX)),
    y: Math.max(0, Math.min(1, fusedY)),
    headWeightUsed: Number(((wHeadX + wHeadY) / 2).toFixed(2)),
    autoTransitioned: mode === "iris" && farBlend > 0.05,
  };
}

/** One-Euro 1D adaptive low-pass filter (minimal jitter at rest, low lag on saccades). */
export class OneEuroFilter1D {
  constructor({ minCutoff = 1.15, beta = 2.8, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._xPrev = null;
    this._dxPrev = 0;
  }

  reset() {
    this._xPrev = null;
    this._dxPrev = 0;
  }

  _alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * Math.max(0.05, cutoff));
    return 1 / (1 + tau / Math.max(1e-3, dt));
  }

  filter(x, dt = 1 / 30) {
    if (this._xPrev === null) {
      this._xPrev = x;
      return x;
    }
    const dx = (x - this._xPrev) / Math.max(1e-3, dt);
    const aD = this._alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this._dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this._alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this._xPrev;
    this._xPrev = xHat;
    this._dxPrev = dxHat;
    return xHat;
  }
}

/** One-Euro 2D adaptive gaze filter with optional micro-tremor dead-zone. */
export class OneEuroFilter2D {
  constructor({ minCutoff = 1.15, beta = 2.8, dCutoff = 1.0, deadZone = 0.003 } = {}) {
    this.fx = new OneEuroFilter1D({ minCutoff, beta, dCutoff });
    this.fy = new OneEuroFilter1D({ minCutoff, beta, dCutoff });
    this.deadZone = deadZone;
    this._last = null;
  }

  reset() {
    this.fx.reset();
    this.fy.reset();
    this._last = null;
  }

  setParams(smoothingStrength = 0.55) {
    // Higher smoothing -> lower minCutoff & softer beta
    this.fx.minCutoff = this.fy.minCutoff = Math.max(0.35, 2.2 - smoothingStrength * 1.75);
    this.fx.beta = this.fy.beta = Math.max(0.9, 4.6 - smoothingStrength * 3.1);
  }

  update(rawX, rawY, dt = 1 / 30, smoothingStrength = 0.55) {
    this.setParams(smoothingStrength);
    const nx = this.fx.filter(rawX, dt);
    const ny = this.fy.filter(rawY, dt);
    if (this._last && Math.hypot(nx - this._last.x, ny - this._last.y) < this.deadZone) {
      return this._last;
    }
    this._last = { x: Math.max(0, Math.min(1, nx)), y: Math.max(0, Math.min(1, ny)) };
    return this._last;
  }
}

/** Velocity-adaptive EMA smoother (kept for backwards compatibility & fallback). */
export class AdaptiveGazeSmoother {
  constructor({ minAlpha = 0.10, maxAlpha = 0.62, speedScale = 6.5, deadZone = 0.004 } = {}) {
    this.minAlpha = minAlpha;
    this.maxAlpha = maxAlpha;
    this.speedScale = speedScale;
    this.deadZone = deadZone;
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
    if (speed < this.deadZone) return { x: this.x, y: this.y };
    const adaptive = Math.min(1, speed * this.speedScale);
    const baseMin = Math.max(0.04, this.minAlpha * (1.25 - smoothingStrength * 0.7));
    const alpha = baseMin + (this.maxAlpha - baseMin) * adaptive;
    this.x = this.x + alpha * (rawX - this.x);
    this.y = this.y + alpha * (rawY - this.y);
    return { x: this.x, y: this.y };
  }
}

/** Classifies live gaze frames into FIXATION, SACCADE, or BLINK. */
export class GazeStateClassifier {
  constructor({ blinkThreshold = 0.38, saccadeVelThreshold = 1.45 } = {}) {
    this.blinkThreshold = blinkThreshold;
    this.saccadeVelThreshold = saccadeVelThreshold;
    this._prev = null;
    this._prevMs = null;
    this.state = "FIXATION";
  }

  reset() {
    this._prev = null;
    this._prevMs = null;
    this.state = "FIXATION";
  }

  classify(xNorm, yNorm, avgBlink = 0, nowMs = 0) {
    if (avgBlink >= this.blinkThreshold) {
      this.state = "BLINK";
      return { state: "BLINK", velocity: 0 };
    }
    let velocity = 0;
    if (this._prev && this._prevMs !== null && nowMs > this._prevMs) {
      const dtS = Math.max(0.008, (nowMs - this._prevMs) / 1000);
      velocity = Math.hypot(xNorm - this._prev.x, yNorm - this._prev.y) / dtS;
    }
    this._prev = { x: xNorm, y: yNorm };
    this._prevMs = nowMs;
    this.state = velocity >= this.saccadeVelThreshold ? "SACCADE" : "FIXATION";
    return { state: this.state, velocity: Number(velocity.toFixed(2)) };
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
    if (Math.abs(M[pivot][col]) < 1e-11) continue;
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

function fitRidgeRegression(features, targets, lambda = 1e-2) {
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
  for (let r = 1; r < d; r++) XTX[r][r] += lambda;
  return solveLinearSystem(XTX, XTy);
}

/** Thin-Plate-Spline radial basis kernel U(r) = r^2 * ln(r) */
function tpsKernel(dx, dy) {
  const r2 = dx * dx + dy * dy;
  return r2 < 1e-12 ? 0 : 0.5 * r2 * Math.log(r2);
}

/**
 * Multi-model gaze calibrator supporting:
 * - "bilinear": [1, zx, zy, zx*zy] (5+ points)
 * - "poly":     [1, zx, zy, zx*zy, zx^2, zy^2] (6+ points, handles lens curve)
 * - "tps":      Thin-Plate-Spline RBF + affine terms (6/9/13 points, lowest residual error)
 * Includes drift compensation, accuracy gate, and anonymized profile export/import.
 */
export class GazeCalibrator {
  constructor() {
    this.samples = [];
    this.mappingType = "tps";
    this.wx = null;
    this.wy = null;
    this.tpsCenters = null;
    this.meanGx = 0.5;
    this.meanGy = 0.5;
    this.stdGx = 1;
    this.stdGy = 1;
    this.driftX = 0;
    this.driftY = 0;
    this.meanErrorNorm = null;
    this.qualityLabel = "Uncalibrated";
    this.pointDiagnostics = [];
    this.gatePassed = false;
  }

  reset() {
    this.samples = [];
    this.wx = null;
    this.wy = null;
    this.tpsCenters = null;
    this.meanGx = 0.5;
    this.meanGy = 0.5;
    this.stdGx = 1;
    this.stdGy = 1;
    this.driftX = 0;
    this.driftY = 0;
    this.meanErrorNorm = null;
    this.qualityLabel = "Uncalibrated";
    this.pointDiagnostics = [];
    this.gatePassed = false;
  }

  isCalibrated() {
    return Array.isArray(this.wx) && Array.isArray(this.wy);
  }

  addSample(gx, gy, targetX, targetY) {
    this.samples.push({ gx, gy, targetX, targetY });
  }

  _z(gx, gy) {
    return {
      zx: (gx - this.meanGx) / this.stdGx,
      zy: (gy - this.meanGy) / this.stdGy,
    };
  }

  _basisPoly(gx, gy, degree = 1) {
    const { zx, zy } = this._z(gx, gy);
    if (degree >= 2) return [1, zx, zy, zx * zy, zx * zx, zy * zy];
    return [1, zx, zy, zx * zy];
  }

  fit(opts = {}) {
    if (this.samples.length < 4) {
      throw new Error("Need at least 4 calibration samples to fit gaze mapping.");
    }
    const requestedType = opts.mappingType || (this.samples.length >= 6 ? "tps" : "bilinear");
    const n = this.samples.length;
    this.driftX = 0;
    this.driftY = 0;

    this.meanGx = this.samples.reduce((s, p) => s + p.gx, 0) / n;
    this.meanGy = this.samples.reduce((s, p) => s + p.gy, 0) / n;
    const varX = this.samples.reduce((s, p) => s + (p.gx - this.meanGx) ** 2, 0) / n;
    const varY = this.samples.reduce((s, p) => s + (p.gy - this.meanGy) ** 2, 0) / n;
    this.stdGx = Math.max(Math.sqrt(varX), 0.008);
    this.stdGy = Math.max(Math.sqrt(varY), 0.008);

    const tx = this.samples.map((s) => s.targetX);
    const ty = this.samples.map((s) => s.targetY);

    if (requestedType === "tps" && n >= 6) {
      this.mappingType = "tps";
      const centers = this.samples.map((s) => this._z(s.gx, s.gy));
      this.tpsCenters = centers;
      const smooth = n >= 12 ? 0.08 : 0.14;
      const m = n + 3;
      const A = Array.from({ length: m }, () => Array(m).fill(0));
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          A[i][j] = tpsKernel(centers[i].zx - centers[j].zx, centers[i].zy - centers[j].zy);
        }
        A[i][i] += smooth;
        A[i][n] = 1;
        A[i][n + 1] = centers[i].zx;
        A[i][n + 2] = centers[i].zy;
        A[n][i] = 1;
        A[n + 1][i] = centers[i].zx;
        A[n + 2][i] = centers[i].zy;
      }
      const bx = [...tx, 0, 0, 0];
      const by = [...ty, 0, 0, 0];
      this.wx = solveLinearSystem(A, bx);
      this.wy = solveLinearSystem(A, by);
    } else if (requestedType === "poly" && n >= 6) {
      this.mappingType = "poly";
      this.tpsCenters = null;
      const X = this.samples.map((s) => this._basisPoly(s.gx, s.gy, 2));
      const lam = n <= 6 ? 0.08 : 0.04;
      this.wx = fitRidgeRegression(X, tx, lam);
      this.wy = fitRidgeRegression(X, ty, lam);
    } else {
      this.mappingType = "bilinear";
      this.tpsCenters = null;
      const X = this.samples.map((s) => this._basisPoly(s.gx, s.gy, 1));
      const lam = n <= 5 ? 0.035 : 0.015;
      this.wx = fitRidgeRegression(X, tx, lam);
      this.wy = fitRidgeRegression(X, ty, lam);
    }

    let errSum = 0;
    this.pointDiagnostics = this.samples.map((s) => {
      const p = this.predict(s.gx, s.gy);
      const rx = p.x - s.targetX;
      const ry = p.y - s.targetY;
      const err = Math.hypot(rx, ry);
      errSum += err;
      return {
        targetX: s.targetX,
        targetY: s.targetY,
        predX: Number(p.x.toFixed(4)),
        predY: Number(p.y.toFixed(4)),
        residualX: Number(rx.toFixed(4)),
        residualY: Number(ry.toFixed(4)),
        errorNorm: Number(err.toFixed(4)),
      };
    });

    this.meanErrorNorm = errSum / n;
    this.gatePassed = this.meanErrorNorm <= ACCURACY_GATE_THRESHOLD_NORM;
    if (this.meanErrorNorm <= 0.065) this.qualityLabel = "Excellent";
    else if (this.meanErrorNorm <= 0.115) this.qualityLabel = "Good";
    else if (this.meanErrorNorm <= 0.175) this.qualityLabel = "Fair";
    else this.qualityLabel = "Needs Recalibration";

    const spreadWarning = Math.sqrt(varX) < 0.012 || Math.sqrt(varY) < 0.012;
    return {
      sampleCount: n,
      mappingType: this.mappingType,
      meanErrorNorm: Number(this.meanErrorNorm.toFixed(4)),
      qualityLabel: this.qualityLabel,
      gatePassed: this.gatePassed,
      spreadWarning,
      gazeSpanX: Number((Math.sqrt(varX) * 2).toFixed(4)),
      gazeSpanY: Number((Math.sqrt(varY) * 2).toFixed(4)),
      pointDiagnostics: this.pointDiagnostics,
    };
  }

  /**
   * Weighted residual drift compensation ("Quick Center"):
   * Shifts predicted center gently without wiping a 6/9/13-pt calibration fit.
   */
  applyDriftCorrection(gx, gy, targetX = 0.5, targetY = 0.5, weight = 0.65) {
    if (!this.isCalibrated()) return { driftX: 0, driftY: 0 };
    const raw = this._predictRaw(gx, gy);
    const resX = targetX - raw.x;
    const resY = targetY - raw.y;
    this.driftX = Math.max(-0.25, Math.min(0.25, this.driftX * (1 - weight) + resX * weight));
    this.driftY = Math.max(-0.25, Math.min(0.25, this.driftY * (1 - weight) + resY * weight));
    return { driftX: Number(this.driftX.toFixed(4)), driftY: Number(this.driftY.toFixed(4)) };
  }

  _predictRaw(gx, gy) {
    if (this.mappingType === "tps" && Array.isArray(this.tpsCenters)) {
      const { zx, zy } = this._z(gx, gy);
      const n = this.tpsCenters.length;
      let px = this.wx[n] + this.wx[n + 1] * zx + this.wx[n + 2] * zy;
      let py = this.wy[n] + this.wy[n + 1] * zx + this.wy[n + 2] * zy;
      for (let i = 0; i < n; i++) {
        const k = tpsKernel(zx - this.tpsCenters[i].zx, zy - this.tpsCenters[i].zy);
        px += this.wx[i] * k;
        py += this.wy[i] * k;
      }
      return { x: px, y: py };
    }
    const deg = this.mappingType === "poly" ? 2 : 1;
    const f = this._basisPoly(gx, gy, deg);
    let px = 0, py = 0;
    for (let i = 0; i < f.length; i++) {
      px += this.wx[i] * f[i];
      py += this.wy[i] * f[i];
    }
    return { x: px, y: py };
  }

  predict(gx, gy, sensitivity = 1.0, opts = {}) {
    if (!this.isCalibrated()) {
      const bx = Number.isFinite(opts?.baselineX) ? opts.baselineX : 0.5;
      const by = Number.isFinite(opts?.baselineY) ? opts.baselineY : 0.5;
      const gain = Number.isFinite(opts?.uncalibratedGain) ? opts.uncalibratedGain : 3.4;
      const cx = 0.5 + (gx - bx) * gain * sensitivity;
      const cy = 0.5 + (gy - by) * gain * sensitivity;
      return { x: Math.max(0, Math.min(1, cx)), y: Math.max(0, Math.min(1, cy)) };
    }
    const raw = this._predictRaw(gx, gy);
    const sx = 0.5 + (raw.x + this.driftX - 0.5) * sensitivity;
    const sy = 0.5 + (raw.y + this.driftY - 0.5) * sensitivity;
    return { x: Math.max(0, Math.min(1, sx)), y: Math.max(0, Math.min(1, sy)) };
  }

  /** Export anonymized numeric calibration weights only (zero images/identity). */
  exportProfile() {
    if (!this.isCalibrated()) throw new Error("No active calibration to export.");
    return {
      version: 2,
      anonymized: true,
      savedAt: new Date().toISOString(),
      mappingType: this.mappingType,
      sampleCount: this.samples.length,
      meanGx: this.meanGx,
      meanGy: this.meanGy,
      stdGx: this.stdGx,
      stdGy: this.stdGy,
      wx: this.wx,
      wy: this.wy,
      tpsCenters: this.tpsCenters,
      driftX: this.driftX,
      driftY: this.driftY,
      meanErrorNorm: this.meanErrorNorm,
      qualityLabel: this.qualityLabel,
      gatePassed: this.gatePassed,
      pointDiagnostics: this.pointDiagnostics,
    };
  }

  /** Restore a validated anonymized calibration profile. */
  importProfile(profile) {
    if (!profile || !Array.isArray(profile.wx) || !Array.isArray(profile.wy)) {
      throw new Error("Invalid calibration profile format.");
    }
    this.mappingType = profile.mappingType || "bilinear";
    this.meanGx = Number(profile.meanGx) || 0.5;
    this.meanGy = Number(profile.meanGy) || 0.5;
    this.stdGx = Math.max(0.008, Number(profile.stdGx) || 1);
    this.stdGy = Math.max(0.008, Number(profile.stdGy) || 1);
    this.wx = profile.wx.map(Number);
    this.wy = profile.wy.map(Number);
    this.tpsCenters = Array.isArray(profile.tpsCenters) ? profile.tpsCenters : null;
    this.driftX = Number(profile.driftX) || 0;
    this.driftY = Number(profile.driftY) || 0;
    this.meanErrorNorm = Number(profile.meanErrorNorm ?? 0);
    this.qualityLabel = profile.qualityLabel || "Imported";
    this.gatePassed = this.meanErrorNorm <= ACCURACY_GATE_THRESHOLD_NORM;
    this.pointDiagnostics = Array.isArray(profile.pointDiagnostics) ? profile.pointDiagnostics : [];
    return this.exportProfile();
  }
}

/**
 * Dwell-to-click controller with Anti-Midas-Touch guardrails:
 * - Elevates required dwell duration on destructive actions (`clear-text`, `key-CLEAR`).
 * - Applies cooldown lockouts after firing to prevent double triggers.
 */
export class DwellController {
  constructor({ dwellMs = 1000, cooldownMs = 850, destructiveMultiplier = 1.6, graceMs = 240 } = {}) {
    this.dwellMs = dwellMs;
    this.cooldownMs = cooldownMs;
    this.destructiveMultiplier = destructiveMultiplier;
    this.graceMs = graceMs;
    this.activeTargetId = null;
    this.enteredAt = 0;
    this.missedAt = null;
    this.cooldownUntil = 0;
  }

  reset() {
    this.activeTargetId = null;
    this.enteredAt = 0;
    this.missedAt = null;
  }

  update(targetId, nowMs, opts = {}) {
    if (nowMs < this.cooldownUntil) {
      return { progress: 0, triggered: false, targetId, requiredMs: this.dwellMs };
    }
    if (!targetId) {
      if (this.activeTargetId) {
        if (this.missedAt === null) this.missedAt = nowMs;
        if (nowMs - this.missedAt <= this.graceMs) {
          // Hold current progress gently through brief 1-2 frame jitter off button edge
          const held = Math.max(0, Math.min(1, (this.missedAt - this.enteredAt) / Math.max(250, this.dwellMs)));
          return { progress: held, triggered: false, targetId: this.activeTargetId, requiredMs: this.dwellMs };
        }
      }
      this.activeTargetId = null;
      this.enteredAt = 0;
      this.missedAt = null;
      return { progress: 0, triggered: false, targetId: null, requiredMs: this.dwellMs };
    }
    const isDestructive = Boolean(opts?.destructive) || ["clear-text", "key-CLEAR", "reset-cal"].includes(targetId);
    const requiredMs = Math.max(250, this.dwellMs * (isDestructive ? this.destructiveMultiplier : 1));
    if (targetId !== this.activeTargetId) {
      this.activeTargetId = targetId;
      this.enteredAt = nowMs;
      this.missedAt = null;
      return { progress: 0, triggered: false, targetId, requiredMs };
    }
    this.missedAt = null;
    const elapsed = nowMs - this.enteredAt;
    const progress = Math.max(0, Math.min(1, elapsed / requiredMs));
    if (elapsed >= requiredMs) {
      this.cooldownUntil = nowMs + this.cooldownMs;
      this.activeTargetId = null;
      this.enteredAt = 0;
      this.missedAt = null;
      return { progress: 1, triggered: true, targetId, requiredMs };
    }
    return { progress, triggered: false, targetId, requiredMs };
  }
}

/** Accidental-click guard for optional sustained blink-to-click. */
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

/**
 * Find the best clickable target for a gaze point (px, py) with magnetic snap radius.
 * Direct hits win immediately; otherwise selects the nearest target within maxRadiusPx.
 * @param {number} px
 * @param {number} py
 * @param {Array<{id:string, left:number, top:number, right:number, bottom:number}>} rects
 * @param {number} [maxRadiusPx=26]
 * @returns {{index:number, id:string, snapped:boolean, dist:number, centerX:number, centerY:number}|null}
 */
export function findMagneticTarget(px, py, rects = [], maxRadiusPx = 26) {
  let best = null;
  for (let i = 0; i < rects.length; i++) {
    const r = rects[i];
    if (!r || r.right <= r.left || r.bottom <= r.top) continue;
    const dx = px < r.left ? r.left - px : (px > r.right ? px - r.right : 0);
    const dy = py < r.top ? r.top - py : (py > r.bottom ? py - r.bottom : 0);
    const dist = Math.hypot(dx, dy);
    if (dist > maxRadiusPx) continue;
    const direct = dist === 0;
    const centerX = (r.left + r.right) / 2;
    const centerY = (r.top + r.bottom) / 2;
    const centerDist = Math.hypot(px - centerX, py - centerY);
    if (
      !best ||
      (direct && !best.direct) ||
      (direct === best.direct && (direct ? centerDist < best.centerDist : dist < best.dist))
    ) {
      best = { index: i, id: r.id, snapped: !direct, dist, centerX, centerY, direct, centerDist };
    }
  }
  if (!best) return null;
  return {
    index: best.index,
    id: best.id,
    snapped: best.snapped,
    dist: Number(best.dist.toFixed(2)),
    centerX: best.centerX,
    centerY: best.centerY,
  };
}

/**
 * Clamp single-frame normalized cursor jumps so a noisy landmark glitch never
 * teleports the gaze pointer across the screen while preserving fast saccades.
 * @param {{x:number, y:number}|null} prev
 * @param {{x:number, y:number}} next
 * @param {number} [maxStepNorm=0.22]
 * @returns {{x:number, y:number}}
 */
export function clampCursorJump(prev, next, maxStepNorm = 0.22) {
  const nx = Math.max(0, Math.min(1, Number.isFinite(next?.x) ? next.x : 0.5));
  const ny = Math.max(0, Math.min(1, Number.isFinite(next?.y) ? next.y : 0.5));
  if (!prev || !Number.isFinite(prev.x) || !Number.isFinite(prev.y)) {
    return { x: nx, y: ny };
  }
  const dx = nx - prev.x;
  const dy = ny - prev.y;
  const dist = Math.hypot(dx, dy);
  if (dist <= maxStepNorm || dist < 1e-6) {
    return { x: nx, y: ny };
  }
  const scale = maxStepNorm / dist;
  return {
    x: Math.max(0, Math.min(1, prev.x + dx * scale)),
    y: Math.max(0, Math.min(1, prev.y + dy * scale)),
  };
}

/**
 * Apply subtle non-linear gaze acceleration around screen center (0.5).
 * accel = 1.0 -> linear; accel > 1.0 -> steadier near center, faster toward corners.
 * Always maps [0..1] -> [0..1] while preserving exact corners (0 and 1).
 * @param {number} val
 * @param {number} [center=0.5]
 * @param {number} [accel=1.15]
 * @returns {number}
 */
export function applyGazeAcceleration(val, center = 0.5, accel = 1.15) {
  const v = Math.max(0, Math.min(1, Number.isFinite(val) ? val : center));
  const exp = Math.max(0.65, Math.min(1.85, Number.isFinite(accel) ? accel : 1.0));
  const d = (v - center) * 2; // [-1..1]
  const mag = Math.min(1, Math.abs(d));
  const curved = Math.sign(d) * Math.pow(mag, exp);
  return Math.max(0, Math.min(1, center + curved * 0.5));
}
