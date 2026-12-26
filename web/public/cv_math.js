// Pure ESM Computer Vision & Corneal Optics Math Module
// Shared between the browser studio (tracker.js, app.js) and automated Node.js tests.

export const MESH_THEMES = {
  red: {
    id: "red",
    label: "Red Lock",
    mesh: "rgba(239, 68, 68, 0.32)",
    meshWidth: 0.7,
    contour: "#FF2A2A",
    brow: "#FF2A2A",
    lips: "#FF2A2A",
    eye: "#FF2A2A",
    contourWidth: 1.4,
    contourGlow: 6,
    glowColor: "rgba(255, 42, 42, 0.75)",
    reticle: "#FF1744",
    boxStroke: "#FF1744",
    boxFill: "rgba(255, 23, 68, 0.28)",
    iris: "#FF1744",
    gazeRay: "#FF1744",
    accentCss: "#ef4444",
  },
  cyan: {
    id: "cyan",
    label: "Cyber Cyan",
    mesh: "rgba(56, 189, 248, 0.30)",
    meshWidth: 0.7,
    contour: "#00E5FF",
    brow: "#38BDF8",
    lips: "#22D3EE",
    eye: "#00E5FF",
    contourWidth: 1.4,
    contourGlow: 6,
    glowColor: "rgba(0, 229, 255, 0.7)",
    reticle: "#00B8D4",
    boxStroke: "#00E5FF",
    boxFill: "rgba(0, 229, 255, 0.24)",
    iris: "#38BDF8",
    gazeRay: "#00E5FF",
    accentCss: "#0284c7",
  },
  emerald: {
    id: "emerald",
    label: "Emerald",
    mesh: "rgba(16, 185, 129, 0.30)",
    meshWidth: 0.7,
    contour: "#10B981",
    brow: "#34D399",
    lips: "#059669",
    eye: "#34D399",
    contourWidth: 1.4,
    contourGlow: 6,
    glowColor: "rgba(16, 185, 129, 0.7)",
    reticle: "#00E676",
    boxStroke: "#10B981",
    boxFill: "rgba(16, 185, 129, 0.24)",
    iris: "#34D399",
    gazeRay: "#00E676",
    accentCss: "#059669",
  },
};

function normalizeVec3(x, y, z) {
  const m = Math.hypot(x, y, z);
  if (m < 1e-9) return [0, 0, 1];
  return [x / m, y / m, z / m];
}

/**
 * Estimate a unit 3D corneal surface normal from normalized iris displacement
 * relative to the eye socket ([-1, 1]) and head Euler angles (degrees).
 */
export function estimateCornealNormal(gazeOffsetX, gazeOffsetY, yawDeg = 0, pitchDeg = 0) {
  const deg = Math.PI / 180;
  const yaw = yawDeg * deg + gazeOffsetX * 28 * deg;
  const pitch = pitchDeg * deg + gazeOffsetY * 22 * deg;
  return normalizeVec3(
    Math.sin(yaw) * Math.cos(pitch),
    Math.sin(pitch),
    Math.cos(yaw) * Math.cos(pitch),
  );
}

/**
 * Compute live eye-to-screen distance (cm), binocular vergence angle (deg),
 * and left/right 3D corneal surface normals using pinhole camera geometry.
 */
export function estimateBinocularVergence(ipdPx, frameWidthPx, opts = {}) {
  if (!(ipdPx > 1e-3) || !(frameWidthPx > 1e-3)) {
    throw new Error("ipdPx and frameWidthPx must be positive numbers.");
  }
  const {
    horizontalFovDeg = 60,
    physicalIpdCm = 6.3,
    leftGazeOffsetX = 0,
    rightGazeOffsetX = 0,
    gazeOffsetY = 0,
    yawDeg = 0,
    pitchDeg = 0,
  } = opts;

  const deg = Math.PI / 180;
  const focalPx = (frameWidthPx / 2) / Math.tan((horizontalFovDeg / 2) * deg);
  const distanceCm = Math.max(8, Math.min(250, (physicalIpdCm * focalPx) / ipdPx));

  const geomVergenceDeg = (2 * Math.atan((physicalIpdCm / 2) / distanceCm)) / deg;
  const gazeConvDeg = Math.max(0, (leftGazeOffsetX - rightGazeOffsetX) * 14);
  const vergenceAngleDeg = Math.max(0.5, geomVergenceDeg + gazeConvDeg);

  const halfV = Math.sin((vergenceAngleDeg / 2) * deg) * 0.35;
  const leftNormal = estimateCornealNormal(leftGazeOffsetX + halfV, gazeOffsetY, yawDeg, pitchDeg);
  const rightNormal = estimateCornealNormal(rightGazeOffsetX - halfV, gazeOffsetY, yawDeg, pitchDeg);

  const avgX = (leftNormal[0] + rightNormal[0]) * 0.5;
  const avgY = (leftNormal[1] + rightNormal[1]) * 0.5;

  return {
    distanceCm: Number(distanceCm.toFixed(1)),
    vergenceAngleDeg: Number(vergenceAngleDeg.toFixed(2)),
    leftNormal,
    rightNormal,
    intersectionCm: [
      Number((avgX * distanceCm).toFixed(2)),
      Number((avgY * distanceCm).toFixed(2)),
      Number(distanceCm.toFixed(2)),
    ],
  };
}

/** Extract Rec.601 luminance array (Float32Array) from RGBA pixel buffer. */
export function rgbaToLuma(rgba) {
  const n = Math.floor(rgba.length / 4);
  const out = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return out;
}

/** Robust sensor noise std estimate via Immerkaer's 3x3 Laplacian operator. */
export function estimateNoiseStd(luma, width, height) {
  if (width < 3 || height < 3) return 1;
  let absSum = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const resp =
        luma[i - width - 1] - 2 * luma[i - width] + luma[i - width + 1] -
        2 * luma[i - 1] + 4 * luma[i] - 2 * luma[i + 1] +
        luma[i + width - 1] - 2 * luma[i + width] + luma[i + width + 1];
      absSum += Math.abs(resp);
      count++;
    }
  }
  const sigma = (absSum / Math.max(count, 1)) * Math.sqrt(Math.PI / 2) / 6;
  return Math.max(sigma, 1e-3);
}

/** Compute image Signal-to-Noise Ratio in decibels (dB). */
export function computeSnrDb(luma, width, height) {
  let mean = 0;
  for (let i = 0; i < luma.length; i++) mean += luma[i];
  mean /= Math.max(luma.length, 1);

  let varSum = 0;
  for (let i = 0; i < luma.length; i++) {
    const d = luma[i] - mean;
    varSum += d * d;
  }
  const sigStd = Math.max(Math.sqrt(varSum / Math.max(luma.length, 1)), 1e-3);
  const noiseStd = estimateNoiseStd(luma, width, height);
  return 20 * Math.log10(sigStd / noiseStd);
}

/** Compare SNR of Frame #1 vs stacked output frame (+dB gain). */
export function computeBurstSnrGain(singleRgba, stackedRgba, width, height) {
  const s1 = computeSnrDb(rgbaToLuma(singleRgba), width, height);
  const sN = computeSnrDb(rgbaToLuma(stackedRgba), width, height);
  return {
    singleSnrDb: Number(s1.toFixed(2)),
    stackedSnrDb: Number(sN.toFixed(2)),
    snrGainDb: Number((sN - s1).toFixed(2)),
  };
}

/** Mask and locally inpaint tiny saturated specular pinpoints in RGBA buffer. */
export function inpaintSpecularHotspots(rgba, width, height, satThreshold = 250) {
  const out = new Uint8ClampedArray(rgba);
  const luma = rgbaToLuma(rgba);
  const hot = new Uint8Array(width * height);
  for (let i = 0; i < luma.length; i++) {
    if (luma[i] >= satThreshold) hot[i] = 1;
  }

  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const idx = y * width + x;
      if (!hot[idx]) continue;
      // Only treat as pinpoint glare if surrounded mostly by non-saturated pixels
      let rSum = 0, gSum = 0, bSum = 0, n = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const ni = (y + dy) * width + (x + dx);
          if (!hot[ni]) {
            const p = ni * 4;
            rSum += rgba[p]; gSum += rgba[p + 1]; bSum += rgba[p + 2]; n++;
          }
        }
      }
      if (n >= 6) {
        const p = idx * 4;
        out[p] = Math.round(rSum / n);
        out[p + 1] = Math.round(gSum / n);
        out[p + 2] = Math.round(bSum / n);
      }
    }
  }
  return out;
}

/** Local adaptive contrast normalization + unsharp mask (CLAHE-style) for thin strokes. */
export function enhanceAdaptiveContrast(rgba, width, height, sharpenAmount = 1.25) {
  const luma = rgbaToLuma(rgba);
  const tile = 24;
  const outLuma = new Float32Array(luma.length);

  // Tile-wise contrast stretch blended cleanly with global range
  let gMin = 255, gMax = 0;
  for (let i = 0; i < luma.length; i++) {
    if (luma[i] < gMin) gMin = luma[i];
    if (luma[i] > gMax) gMax = luma[i];
  }
  const gSpan = Math.max(1, gMax - gMin);

  for (let ty = 0; ty < height; ty += tile) {
    const yEnd = Math.min(height, ty + tile);
    for (let tx = 0; tx < width; tx += tile) {
      const xEnd = Math.min(width, tx + tile);
      let tMin = 255, tMax = 0;
      for (let y = ty; y < yEnd; y++) {
        for (let x = tx; x < xEnd; x++) {
          const v = luma[y * width + x];
          if (v < tMin) tMin = v;
          if (v > tMax) tMax = v;
        }
      }
      const tSpan = Math.max(24, tMax - tMin);
      for (let y = ty; y < yEnd; y++) {
        for (let x = tx; x < xEnd; x++) {
          const i = y * width + x;
          const localNorm = ((luma[i] - tMin) / tSpan) * 255;
          const globalNorm = ((luma[i] - gMin) / gSpan) * 255;
          outLuma[i] = localNorm * 0.45 + globalNorm * 0.55;
        }
      }
    }
  }

  // Unsharp mask for thin characters (e.g. "I", "L", "1")
  const out = new Uint8ClampedArray(rgba.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      let v = outLuma[i];
      if (sharpenAmount > 0 && x > 0 && y > 0 && x < width - 1 && y < height - 1) {
        const blur = (
          outLuma[i - width] + outLuma[i + width] +
          outLuma[i - 1] + outLuma[i + 1] + outLuma[i] * 2
        ) / 6;
        v = outLuma[i] + sharpenAmount * (outLuma[i] - blur);
      }
      const c = Math.max(0, Math.min(255, Math.round(v)));
      const p = i * 4;
      out[p] = c; out[p + 1] = c; out[p + 2] = c; out[p + 3] = 255;
    }
  }
  return out;
}

/** Stack N RGBA frames (same dimensions), inpaint pinpoints, enhance, and return SNR gain. */
export function stackBurstFrames(frames, width, height, opts = {}) {
  if (!frames || !frames.length) throw new Error("frames must be non-empty.");
  const { inpaint = true, sharpenAmount = 1.25 } = opts;
  const len = frames[0].length;
  const acc = new Float32Array(len);
  for (const f of frames) {
    for (let i = 0; i < len; i++) acc[i] += f[i];
  }
  const stacked = new Uint8ClampedArray(len);
  for (let i = 0; i < len; i++) stacked[i] = Math.round(acc[i] / frames.length);

  const snr = computeBurstSnrGain(frames[0], stacked, width, height);
  const cleaned = inpaint ? inpaintSpecularHotspots(stacked, width, height) : stacked;
  const enhanced = enhanceAdaptiveContrast(cleaned, width, height, sharpenAmount);
  return { stacked, enhanced, ...snr, frameCount: frames.length };
}

/**
 * Assess live camera frame quality for reliable OCR / tracking.
 * Returns structured pass/warn/reject checks with actionable feedback so
 * unreliable frames are rejected instead of guessing.
 */
export function assessCameraQuality({
  width = 0,
  height = 0,
  sharpness = 0,
  brightness = 0,
  ipdPx = 0,
  facePresent = false,
} = {}) {
  const checks = [];
  let status = "good";
  const escalate = (level) => {
    if (level === "reject") status = "reject";
    else if (level === "warn" && status === "good") status = "warn";
  };

  if (!facePresent) {
    return {
      status: "reject",
      ocrSafe: false,
      summary: "No face locked — align your face inside the camera view.",
      checks: [{ key: "face", level: "reject", value: "Missing", message: "No face detected." }],
    };
  }

  // Resolution check
  if (width < 480 || height < 320) {
    escalate("reject");
    checks.push({ key: "resolution", level: "reject", value: `${width}×${height}`, message: "Resolution too low for OCR (need ≥ 640×480)." });
  } else if (width < 960) {
    escalate("warn");
    checks.push({ key: "resolution", level: "warn", value: `${width}×${height}`, message: "Moderate resolution; 1280×720+ recommended." });
  } else {
    checks.push({ key: "resolution", level: "good", value: `${width}×${height}`, message: "HD resolution OK." });
  }

  // Blur / focus check (Laplacian variance)
  if (sharpness < 70) {
    escalate("reject");
    checks.push({ key: "focus", level: "reject", value: `${sharpness.toFixed(0)}`, message: "Frame too blurry — hold steady and wait for focus." });
  } else if (sharpness < 140) {
    escalate("warn");
    checks.push({ key: "focus", level: "warn", value: `${sharpness.toFixed(0)}`, message: "Slightly soft focus — steady camera for clearer results." });
  } else {
    checks.push({ key: "focus", level: "good", value: `${sharpness.toFixed(0)}`, message: "Sharp focus." });
  }

  // Lighting check
  if (brightness < 38) {
    escalate("reject");
    checks.push({ key: "lighting", level: "reject", value: `${brightness.toFixed(0)}`, message: "Too dark — increase ambient lighting." });
  } else if (brightness > 225) {
    escalate("reject");
    checks.push({ key: "lighting", level: "reject", value: `${brightness.toFixed(0)}`, message: "Overexposed / harsh glare — reduce direct light." });
  } else if (brightness < 65 || brightness > 200) {
    escalate("warn");
    checks.push({ key: "lighting", level: "warn", value: `${brightness.toFixed(0)}`, message: "Suboptimal lighting; avoid strong backlight." });
  } else {
    checks.push({ key: "lighting", level: "good", value: `${brightness.toFixed(0)}`, message: "Balanced lighting." });
  }

  // Distance / iris pixel width check (via IPD)
  if (ipdPx < 55) {
    escalate("reject");
    checks.push({ key: "distance", level: "reject", value: `${ipdPx.toFixed(0)} px IPD`, message: "Too far away for corneal detail — move closer." });
  } else if (ipdPx < 115) {
    escalate("warn");
    checks.push({ key: "distance", level: "warn", value: `${ipdPx.toFixed(0)} px IPD`, message: "Good for Eye Control; move closer for reflection OCR." });
  } else {
    checks.push({ key: "distance", level: "good", value: `${ipdPx.toFixed(0)} px IPD`, message: "Close range suitable for eye analysis." });
  }

  const primary = checks.find((c) => c.level === "reject") || checks.find((c) => c.level === "warn");
  return {
    status,
    ocrSafe: status !== "reject",
    summary: primary ? primary.message : "Camera quality good for local tracking and analysis.",
    checks,
  };
}

