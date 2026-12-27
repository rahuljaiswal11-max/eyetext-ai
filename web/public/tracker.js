// Face & Corneal Vision Studio — Wide Red-Lock 478-Point Tracker,
// 3D Binocular Vergence Distance, Corneal Gaze Rays & Multi-Frame Burst SNR.

import {
  DrawingUtils,
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
import {
  MESH_THEMES,
  assessCameraQuality,
  estimateBinocularVergence,
  stackBurstFrames,
} from "./cv_math.js?v=11";
import {
  ensureECharts,
  renderBioRadarChart,
  renderTelemetryChart,
} from "./charts.js?v=11";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// DOM
const liveVideo = document.getElementById("liveVideo");
const staticPreview = document.getElementById("staticPreview");
const overlay = document.getElementById("trackOverlay");
const overlayCtx = overlay.getContext("2d");
const cockpitGrid = document.getElementById("cockpitGrid");
const viewportFrame = document.getElementById("viewportFrame");
const viewportStage = document.getElementById("viewportStage");
const viewportEmpty = document.getElementById("viewportEmpty");
const statusPill = document.getElementById("trackerStatus");
const hudFaceTag = document.getElementById("hudFaceTag");
const hudCoachTag = document.getElementById("hudCoachTag");
const hudExprTag = document.getElementById("hudExprTag");

const leftLoupe = document.getElementById("leftEyeLoupe"), leftLoupeCtx = leftLoupe.getContext("2d");
const rightLoupe = document.getElementById("rightEyeLoupe"), rightLoupeCtx = rightLoupe.getContext("2d");
const timelineCanvas = document.getElementById("timelineCanvas"), tCtx = timelineCanvas ? timelineCanvas.getContext("2d") : null;
const snapStrip = document.getElementById("snapStrip");
const liveOcrValue = document.getElementById("liveOcrValue");
const liveOcrMeta = document.getElementById("liveOcrMeta");
const liveOcrPill = document.getElementById("liveOcrPill");

const btnStart = document.getElementById("btnStartLive");
const btnStartHero = document.getElementById("btnStartHero");
const btnSwitch = document.getElementById("btnSwitchCam");
const btnExpand = document.getElementById("btnExpand");
const btnStop = document.getElementById("btnStopLive");
const btnAutoOcr = document.getElementById("btnAutoOcr");
const btnBurstStack = document.getElementById("btnBurstStack");
const btnSendL = document.getElementById("btnSendEyeLeft");
const btnSendR = document.getElementById("btnSendEyeRight");
const btnSnapRecord = document.getElementById("btnSnapRecord");
const btnPrintReport = document.getElementById("btnPrintReport");
const btnClearSnaps = document.getElementById("btnClearSnaps");
const btnExport = document.getElementById("btnExportJson");
const btnClearLog = document.getElementById("btnClearLog");
const uploadInput = document.getElementById("trackerUpload");

const opts = {
  mesh: document.getElementById("optMesh"),
  contours: document.getElementById("optContours"),
  bbox: document.getElementById("optBbox"),
  iris: document.getElementById("optIris"),
  poseAxes: document.getElementById("optPoseAxes"),
  roi: document.getElementById("optRoi"),
  mirror: document.getElementById("optMirror"),
  autoCap: document.getElementById("optAutoCap"),
};

// Offscreen canvases
const sampleCanvas = document.createElement("canvas");
const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
const cropCanvas = document.createElement("canvas");
const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });

// State
let activeTheme = MESH_THEMES.red;
let landmarker = null;
let drawingUtils = null;
let currentStream = null;
let facingMode = "user";
let rafId = null;
let runningMode = "VIDEO";
let lastVideoTime = -1;
let lastFrameTs = 0;
let fpsSmooth = 0;
let facePresent = false;
let lastExpr = "Neutral";
let blinkArmed = false;
let blinkTimestamps = [];
let lastAutoCapTs = 0;
let lastResult = null;
let lastSourceEl = null;
let isTheater = false;
let ocrBusy = false;
let lastBiometrics = {
  symmetry: 0, earL: 0, earR: 0, mar: 0, ipd: 0,
  distanceCm: 0, vergenceAngleDeg: 0,
  sharpness: 0, brightness: 0, expr: "Neutral",
};

const history = [];
const MAX_HISTORY = 100;

// Mesh Theme Switcher (Red Lock default / Cyber Cyan / Emerald)
document.querySelectorAll(".mesh-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.mesh;
    if (!MESH_THEMES[key]) return;
    activeTheme = MESH_THEMES[key];
    document.querySelectorAll(".mesh-btn").forEach((b) => b.classList.toggle("active", b === btn));
    logEvent("THEME", `Biometric mesh switched → ${activeTheme.label}.`);
    if (lastResult && lastSourceEl && runningMode === "IMAGE") {
      processResult(lastSourceEl, lastSourceEl.naturalWidth, lastSourceEl.naturalHeight, lastResult, 0);
    }
  });
});

function logEvent(tag, msg) {
  const log = document.getElementById("eventLog");
  if (!log) return;
  const ts = new Date().toTimeString().slice(0, 8);
  const row = document.createElement("div");
  row.className = "event-row";
  row.innerHTML = `<span>[${ts} ${tag}]</span>${msg}`;
  log.prepend(row);
  while (log.children.length > 40) log.removeChild(log.lastChild);
}

function setStatus(state, label) {
  statusPill.className = "status-pill" + (state ? " " + state : "");
  statusPill.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
  window.EyeTextGazeStream?.onStatus?.(state, label);
}

function setLiveOcrPill(state, label) {
  liveOcrPill.className = "status-pill" + (state ? " " + state : "");
  liveOcrPill.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
}

function updateLiveSnr(singleSnr, stackedSnr, gainDb) {
  document.getElementById("liveSnrVal").textContent = `${gainDb >= 0 ? "+" : ""}${gainDb.toFixed(2)} dB`;
  document.getElementById("liveSnrSingle").textContent = `Frame #1 SNR: ${singleSnr.toFixed(2)} dB`;
  document.getElementById("liveSnrStacked").textContent = `6× Stack SNR: ${stackedSnr.toFixed(2)} dB`;
  document.getElementById("liveSnrFill").style.width = `${Math.max(0, Math.min(100, (gainDb / 10) * 100))}%`;
}

function setActionButtons(enabled) {
  [btnAutoOcr, btnBurstStack, btnSendL, btnSendR, btnSnapRecord, btnExport].forEach((b) => { b.disabled = !enabled; });
}

async function ensureLandmarker(targetMode) {
  if (landmarker) {
    if (runningMode !== targetMode) {
      await landmarker.setOptions({ runningMode: targetMode });
      runningMode = targetMode;
    }
    return landmarker;
  }
  setStatus("busy", "LOADING ENGINE...");
  logEvent("ENGINE", "Initializing 478-landmark tracking model...");
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
  const common = {
    baseOptions: { modelAssetPath: MODEL_URL },
    runningMode: targetMode,
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    landmarker = await FaceLandmarker.createFromOptions(vision, { ...common, baseOptions: { ...common.baseOptions, delegate: "GPU" } });
    logEvent("ENGINE", "Red-Lock tracker ready (GPU).");
  } catch {
    landmarker = await FaceLandmarker.createFromOptions(vision, { ...common, baseOptions: { ...common.baseOptions, delegate: "CPU" } });
    logEvent("ENGINE", "Red-Lock tracker ready (CPU).");
  }
  runningMode = targetMode;
  drawingUtils = new DrawingUtils(overlayCtx);
  return landmarker;
}

function dist2d(a, b, w = 1, h = 1) { return Math.hypot((a.x - b.x) * w, (a.y - b.y) * h); }

function computeEAR(lm, idx, w, h) {
  const v1 = dist2d(lm[idx[1]], lm[idx[5]], w, h);
  const v2 = dist2d(lm[idx[2]], lm[idx[4]], w, h);
  const hz = dist2d(lm[idx[0]], lm[idx[3]], w, h);
  return hz > 1e-4 ? (v1 + v2) / (2 * hz) : 0;
}

function computeMAR(lm, w, h) {
  const hz = dist2d(lm[78], lm[308], w, h);
  return hz > 1e-4 ? dist2d(lm[13], lm[14], w, h) / hz : 0;
}

function computeSymmetry(lm) {
  const midX = (lm[1].x + lm[168].x + lm[152].x) / 3;
  const pairs = [[33, 263], [133, 362], [70, 300], [105, 334], [61, 291], [234, 454], [172, 397]];
  const faceWidth = Math.max(Math.abs(lm[454].x - lm[234].x), 1e-4);
  let err = 0;
  for (const [l, r] of pairs) {
    err += (Math.abs(Math.abs(midX - lm[l].x) - Math.abs(lm[r].x - midX)) + Math.abs(lm[l].y - lm[r].y) * 0.6) / faceWidth;
  }
  return Math.max(0, Math.min(100, (1 - (err / pairs.length) * 2.4) * 100));
}

function computeFrameQuality(sourceEl, w, h) {
  const sw = 160;
  const sh = Math.max(90, Math.round((sw * h) / Math.max(w, 1)));
  if (sampleCanvas.width !== sw || sampleCanvas.height !== sh) { sampleCanvas.width = sw; sampleCanvas.height = sh; }
  sampleCtx.drawImage(sourceEl, 0, 0, sw, sh);
  const { data } = sampleCtx.getImageData(0, 0, sw, sh);
  const lum = new Float32Array(sw * sh);
  let sum = 0;
  for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
    const v = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    lum[i] = v; sum += v;
  }
  let lapSum = 0, lapSq = 0, count = 0;
  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const i = y * sw + x;
      const lap = -4 * lum[i] + lum[i - 1] + lum[i + 1] + lum[i - sw] + lum[i + sw];
      lapSum += lap; lapSq += lap * lap; count++;
    }
  }
  const m = count ? lapSum / count : 0;
  return { sharpness: count ? Math.max(0, lapSq / count - m * m) : 0, brightness: sum / lum.length };
}

function matrixToEulerDeg(m) {
  if (!m || m.length < 16) return { yaw: 0, pitch: 0, roll: 0 };
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const sy = Math.hypot(r00, r10), deg = 180 / Math.PI;
  if (sy > 1e-6) return { yaw: Math.atan2(-r20, sy) * deg, pitch: Math.atan2(r21, r22) * deg, roll: Math.atan2(r10, r00) * deg };
  return { yaw: Math.atan2(-r20, sy) * deg, pitch: Math.atan2(-m[9], m[5]) * deg, roll: 0 };
}

function getBounds(landmarks, indices, w, h, padRatio = 0.52) {
  let minX = w, minY = h, maxX = 0, maxY = 0;
  for (const idx of indices) {
    const lm = landmarks[idx]; if (!lm) continue;
    const x = lm.x * w, y = lm.y * h;
    if (x < minX) minX = x; if (y < minY) minY = y;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y;
  }
  const bw = Math.max(12, maxX - minX), bh = Math.max(8, maxY - minY);
  const px = bw * padRatio, py = Math.max(bh * padRatio, bw * 0.25);
  const x1 = Math.max(0, minX - px), y1 = Math.max(0, minY - py);
  const x2 = Math.min(w, maxX + px), y2 = Math.min(h, maxY + py);
  return { x: x1, y: y1, w: Math.max(12, x2 - x1), h: Math.max(12, y2 - y1) };
}

function getFaceBox(lm, w, h) {
  let minX = w, minY = h, maxX = 0, maxY = 0;
  for (let i = 0; i < Math.min(468, lm.length); i++) {
    const x = lm[i].x * w, y = lm[i].y * h;
    if (x < minX) minX = x; if (y < minY) minY = y;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y;
  }
  const px = (maxX - minX) * 0.12, py = (maxY - minY) * 0.12;
  const x1 = Math.max(0, minX - px), y1 = Math.max(0, minY - py);
  return { x: x1, y: y1, w: Math.min(w, maxX + px) - x1, h: Math.min(h, maxY + py) - y1 };
}

function drawTargetBox(ctx, box, theme) {
  const { x, y, w, h } = box;
  const c = Math.max(18, Math.min(w, h) * 0.16);
  ctx.save();
  ctx.strokeStyle = theme.boxFill;
  ctx.lineWidth = 1.2;
  ctx.strokeRect(x, y, w, h);

  ctx.shadowColor = theme.glowColor;
  ctx.shadowBlur = theme.contourGlow;
  ctx.strokeStyle = theme.boxStroke;
  ctx.lineWidth = 3.0;
  ctx.beginPath();
  ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
  ctx.moveTo(x + w - c, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + c);
  ctx.moveTo(x, y + h - c); ctx.lineTo(x, y + h); ctx.lineTo(x + c, y + h);
  ctx.moveTo(x + w - c, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - c);
  ctx.stroke();
  ctx.restore();
}

function drawGazeRay(ctx, irisLm, normal, w, h, theme) {
  const ix = irisLm.x * w, iy = irisLm.y * h;
  const rayLen = Math.min(w, h) * 0.16;
  const ex = ix + normal[0] * rayLen;
  const ey = iy + normal[1] * rayLen;
  ctx.save();
  ctx.strokeStyle = theme.gazeRay;
  ctx.shadowColor = theme.glowColor;
  ctx.shadowBlur = 6;
  ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(ix, iy); ctx.lineTo(ex, ey); ctx.stroke();
  ctx.fillStyle = theme.gazeRay;
  ctx.beginPath(); ctx.arc(ex, ey, 3.0, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

function drawHeadPoseAxes(ctx, noseLm, pose, w, h, theme) {
  const nx = noseLm.x * w, ny = noseLm.y * h;
  const len = Math.min(w, h) * 0.13;
  const yr = (pose.yaw * Math.PI) / 180, pr = (pose.pitch * Math.PI) / 180;
  const vec = (dx, dy, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(nx, ny); ctx.lineTo(nx + dx, ny + dy); ctx.stroke();
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(nx + dx, ny + dy, 3.2, 0, Math.PI * 2); ctx.fill();
  };
  vec(Math.cos(yr) * len, Math.sin(pr) * len * 0.35, theme.reticle);
  vec(-Math.sin(yr) * len * 0.25, -Math.cos(pr) * len, "#ffffff");
  vec(-Math.sin(yr) * len, Math.sin(pr) * len, "#38c6f4");
}

function computeGazeOffsets(lm) {
  if (!lm || lm.length < 478) return { lx: 0, rx: 0, vy: 0, hxRatio: 0.5, vyRatio: 0.5 };
  const lIris = lm[468], lOuter = lm[33], lInner = lm[133];
  const rIris = lm[473], rInner = lm[362], rOuter = lm[263];
  const lTop = lm[159], lBot = lm[145];
  const rTop = lm[386], rBot = lm[374];
  const lxRatio = (lIris.x - Math.min(lOuter.x, lInner.x)) / Math.max(Math.abs(lInner.x - lOuter.x), 1e-4);
  const rxRatio = (rIris.x - Math.min(rInner.x, rOuter.x)) / Math.max(Math.abs(rOuter.x - rInner.x), 1e-4);
  const lVyRatio = (lIris.y - Math.min(lTop.y, lBot.y)) / Math.max(Math.abs(lBot.y - lTop.y), 1e-4);
  const rVyRatio = (rIris.y - Math.min(rTop.y, rBot.y)) / Math.max(Math.abs(rBot.y - rTop.y), 1e-4);
  const hxRatio = Math.max(0, Math.min(1, (lxRatio + rxRatio) / 2));
  const vyRatio = Math.max(0, Math.min(1, (lVyRatio + rVyRatio) / 2));
  return {
    lx: (lxRatio - 0.5) * 2,
    rx: (rxRatio - 0.5) * 2,
    vy: (vyRatio - 0.5) * 2,
    hxRatio,
    vyRatio,
  };
}

function drawEyeLoupe(sourceEl, srcW, srcH, box, dstCanvas, dstCtx, irisLm, theme) {
  const dw = dstCanvas.width, dh = dstCanvas.height;
  dstCtx.fillStyle = "#0a0e15"; dstCtx.fillRect(0, 0, dw, dh);
  const sc = Math.min(dw / box.w, dh / box.h);
  const rw = box.w * sc, rh = box.h * sc;
  const ox = (dw - rw) / 2, oy = (dh - rh) / 2;
  dstCtx.drawImage(sourceEl, box.x, box.y, box.w, box.h, ox, oy, rw, rh);
  if (irisLm) {
    const ix = ox + (irisLm.x * srcW - box.x) * sc;
    const iy = oy + (irisLm.y * srcH - box.y) * sc;
    dstCtx.save();
    dstCtx.strokeStyle = theme.reticle;
    dstCtx.shadowColor = theme.glowColor;
    dstCtx.shadowBlur = 5;
    dstCtx.lineWidth = 1.8;
    dstCtx.beginPath(); dstCtx.arc(ix, iy, Math.min(rw, rh) * 0.23, 0, Math.PI * 2); dstCtx.stroke();
    dstCtx.beginPath();
    dstCtx.moveTo(ix - 12, iy); dstCtx.lineTo(ix + 12, iy);
    dstCtx.moveTo(ix, iy - 12); dstCtx.lineTo(ix, iy + 12);
    dstCtx.stroke();
    dstCtx.restore();
  }
}

function drawTimeline() {
  const teleEl = document.getElementById("telemetryEchart");
  if (teleEl) {
    renderTelemetryChart(teleEl, history);
  } else if (timelineCanvas) {
    const w = timelineCanvas.width, h = timelineCanvas.height;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    tCtx.fillStyle = isDark ? "#0a0f16" : "#f8fafc"; tCtx.fillRect(0, 0, w, h);
    tCtx.strokeStyle = isDark ? "rgba(148,163,184,0.14)" : "rgba(100,116,139,0.16)"; tCtx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) { const gy = (h * i) / 4; tCtx.beginPath(); tCtx.moveTo(0, gy); tCtx.lineTo(w, gy); tCtx.stroke(); }
    if (history.length < 2) return;
    const drawS = (k, c) => {
      tCtx.strokeStyle = c; tCtx.lineWidth = 2.1; tCtx.beginPath();
      history.forEach((pt, idx) => {
        const x = (idx / (MAX_HISTORY - 1)) * w;
        const y = h - 7 - Math.max(0, Math.min(1, pt[k])) * (h - 14);
        if (idx === 0) tCtx.moveTo(x, y); else tCtx.lineTo(x, y);
      });
      tCtx.stroke();
    };
    drawS("sharp", "#7c3aed"); drawS("jaw", "#d97706"); drawS("blink", "#0284c7"); drawS("smile", "#dc2626");
  }
}

function setMeter(key, val) {
  const pct = Math.round(Math.max(0, Math.min(1, val)) * 100);
  const bar = document.querySelector(`[data-bar="${key}"]`);
  const txt = document.querySelector(`[data-pct="${key}"]`);
  if (bar) bar.style.width = pct + "%";
  if (txt) txt.textContent = pct + "%";
}

function classifyExpression(b) {
  const smile = ((b.mouthSmileLeft || 0) + (b.mouthSmileRight || 0)) / 2;
  const browUp = ((b.browInnerUp || 0) + (b.browOuterUpLeft || 0) + (b.browOuterUpRight || 0)) / 3;
  const browDown = ((b.browDownLeft || 0) + (b.browDownRight || 0)) / 2;
  const jaw = b.jawOpen || 0, bL = b.eyeBlinkLeft || 0, bR = b.eyeBlinkRight || 0;
  const frown = ((b.mouthFrownLeft || 0) + (b.mouthFrownRight || 0)) / 2;
  if (bL > 0.6 && bR > 0.6) return "Blink";
  if ((bL > 0.6 && bR < 0.25) || (bR > 0.6 && bL < 0.25)) return "Winking";
  if (jaw > 0.45 && browUp > 0.35) return "Surprised";
  if (jaw > 0.38) return "Speaking / Open";
  if (smile > 0.42) return "Smiling";
  if (browDown > 0.42) return "Focused / Serious";
  if (frown > 0.38) return "Frowning";
  if (browUp > 0.42) return "Raised Brows";
  return "Neutral";
}

function updateCoach(distanceCm, sharpness, brightness) {
  if (brightness < 45) { hudCoachTag.className = "hud-tag coach"; hudCoachTag.textContent = "COACH: DIM LIGHTING"; }
  else if (sharpness < 120) { hudCoachTag.className = "hud-tag coach"; hudCoachTag.textContent = "COACH: HOLD STEADY"; }
  else if (distanceCm > 38) { hudCoachTag.className = "hud-tag coach"; hudCoachTag.textContent = `COACH: MOVE CLOSER (${distanceCm.toFixed(0)}cm)`; }
  else { hudCoachTag.className = "hud-tag coach ok"; hudCoachTag.textContent = `COACH: READY FOR OCR (${distanceCm.toFixed(0)}cm)`; }
}

function saveSnapshotCard(dataUrl, label) {
  const empty = snapStrip.querySelector(".snap-empty"); if (empty) empty.remove();
  const card = document.createElement("div"); card.className = "snap-card";
  const ts = new Date().toTimeString().slice(0, 8);
  card.innerHTML = `<img src="${dataUrl}" alt="${label}" /><div class="snap-meta"><strong>${label}</strong> · ${ts}<br/>${lastBiometrics.distanceCm.toFixed(0)}cm · Sharp ${lastBiometrics.sharpness.toFixed(0)}</div>`;
  card.onclick = () => window.EyeTextBridge?.inspectEyeDataUrl(dataUrl, label);
  snapStrip.prepend(card);
  while (snapStrip.children.length > 6) snapStrip.removeChild(snapStrip.lastChild);
}

function processResult(sourceEl, srcW, srcH, result, latencyMs) {
  lastResult = result; lastSourceEl = sourceEl;
  viewportStage.classList.toggle("mirrored", opts.mirror.checked && runningMode === "VIDEO");
  if (overlay.width !== srcW || overlay.height !== srcH) { overlay.width = srcW; overlay.height = srcH; }
  overlayCtx.clearRect(0, 0, srcW, srcH);

  const qual = computeFrameQuality(sourceEl, srcW, srcH);
  document.getElementById("mLatency").textContent = `${latencyMs.toFixed(0)} ms`;
  document.getElementById("mSharp").textContent = qual.sharpness.toFixed(0);
  document.getElementById("mBright").textContent = qual.brightness.toFixed(0);
  document.getElementById("fltSharp").textContent = `SHARP: ${qual.sharpness.toFixed(0)}`;

  const faces = result.faceLandmarks || [];
  document.getElementById("faceCountBadge").textContent = `${faces.length} ${faces.length === 1 ? "Face" : "Faces"}`;
  if (!faces.length) {
    if (facePresent) { logEvent("TRACK", "Target lost."); facePresent = false; }
    hudFaceTag.textContent = "TARGET: NOT DETECTED";
    hudExprTag.textContent = "EXPRESSION: —";
    document.getElementById("mLandmarks").textContent = "0";
    document.getElementById("loupeInfo").textContent = "NO IRIS LOCKED";
    const lostQual = assessCameraQuality({ width: srcW, height: srcH, facePresent: false });
    lastBiometrics.quality = lostQual;
    renderQualityDiagnostics(lostQual);
    window.EyeTextGazeStream?.onTick({
      facePresent: false, gazeX: 0.5, gazeY: 0.5, avgBlink: 0,
      confidence: 0, fps: fpsSmooth, latencyMs,
    });
    setActionButtons(false);
    return;
  }

  const lm = faces[0];
  const theme = activeTheme;
  if (!facePresent) { logEvent("LOCK", `${theme.label} acquired (${lm.length} pts).`); facePresent = true; }
  hudFaceTag.textContent = `${theme.label.toUpperCase()}: ${lm.length} PTS`;
  document.getElementById("mLandmarks").textContent = String(lm.length);
  setActionButtons(true);

  // TACTICAL BIOMETRIC MESH & CONTOURS
  if (opts.mesh.checked) {
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, {
      color: theme.mesh,
      lineWidth: theme.meshWidth,
    });
  }
  if (opts.contours.checked) {
    overlayCtx.save();
    overlayCtx.shadowColor = theme.glowColor;
    overlayCtx.shadowBlur = theme.contourGlow;
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, { color: theme.contour, lineWidth: theme.contourWidth });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, { color: theme.brow, lineWidth: theme.contourWidth });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, { color: theme.brow, lineWidth: theme.contourWidth });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: theme.lips, lineWidth: theme.contourWidth });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: theme.eye, lineWidth: theme.contourWidth + 0.2 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: theme.eye, lineWidth: theme.contourWidth + 0.2 });
    overlayCtx.restore();
  }
  if (opts.bbox.checked) drawTargetBox(overlayCtx, getFaceBox(lm, srcW, srcH), theme);

  const leftEyeIdx = [33, 133, 159, 145, 160, 144, 158, 153];
  const rightEyeIdx = [362, 263, 386, 374, 385, 380, 387, 373];
  const leftBox = getBounds(lm, leftEyeIdx, srcW, srcH, 0.55);
  const rightBox = getBounds(lm, rightEyeIdx, srcW, srcH, 0.55);
  if (opts.roi.checked) {
    overlayCtx.save();
    overlayCtx.strokeStyle = theme.boxStroke;
    overlayCtx.lineWidth = 1.8;
    overlayCtx.strokeRect(leftBox.x, leftBox.y, leftBox.w, leftBox.h);
    overlayCtx.strokeRect(rightBox.x, rightBox.y, rightBox.w, rightBox.h);
    overlayCtx.restore();
  }

  // Head pose + 3D Binocular Vergence & Corneal Normals
  const pose = matrixToEulerDeg(result.facialTransformationMatrixes?.[0]?.data);
  document.getElementById("poseYaw").textContent = `${pose.yaw.toFixed(1)}°`;
  document.getElementById("posePitch").textContent = `${pose.pitch.toFixed(1)}°`;
  document.getElementById("poseRoll").textContent = `${pose.roll.toFixed(1)}°`;

  const gazeOff = computeGazeOffsets(lm);
  const ipd = lm.length >= 474 ? dist2d(lm[468], lm[473], srcW, srcH) : 1;
  const verg = estimateBinocularVergence(ipd, srcW, {
    leftGazeOffsetX: gazeOff.lx,
    rightGazeOffsetX: gazeOff.rx,
    gazeOffsetY: gazeOff.vy,
    yawDeg: pose.yaw,
    pitchDeg: pose.pitch,
  });

  if (opts.iris.checked) {
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, { color: theme.iris, lineWidth: 1.8 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS, { color: theme.iris, lineWidth: 1.8 });
    if (lm[468] && lm[473]) {
      drawGazeRay(overlayCtx, lm[468], verg.leftNormal, srcW, srcH, theme);
      drawGazeRay(overlayCtx, lm[473], verg.rightNormal, srcW, srcH, theme);
    }
  }
  if (opts.poseAxes.checked && lm[1]) drawHeadPoseAxes(overlayCtx, lm[1], pose, srcW, srcH, theme);

  // Biometrics
  const earL = computeEAR(lm, [33, 160, 158, 133, 153, 144], srcW, srcH);
  const earR = computeEAR(lm, [362, 385, 387, 263, 373, 380], srcW, srcH);
  const mar = computeMAR(lm, srcW, srcH);
  const symmetry = computeSymmetry(lm);

  document.getElementById("mDistance").textContent = `${verg.distanceCm.toFixed(1)} cm`;
  document.getElementById("mVergence").textContent = `${verg.vergenceAngleDeg.toFixed(2)}°`;
  document.getElementById("mSymmetry").textContent = `${symmetry.toFixed(1)}%`;
  document.getElementById("mEar").textContent = `${earL.toFixed(2)}/${earR.toFixed(2)}`;
  document.getElementById("mMar").textContent = mar.toFixed(2);
  document.getElementById("mIpd").textContent = `${ipd.toFixed(0)}`;
  document.getElementById("fltDist").textContent = `DIST: ${verg.distanceCm.toFixed(0)} cm`;
  document.getElementById("fltVerg").textContent = `VERG: ${verg.vergenceAngleDeg.toFixed(1)}°`;
  document.getElementById("fltSym").textContent = `SYM: ${symmetry.toFixed(0)}%`;

  updateCoach(verg.distanceCm, qual.sharpness, qual.brightness);

  drawEyeLoupe(sourceEl, srcW, srcH, leftBox, leftLoupe, leftLoupeCtx, lm[468], theme);
  drawEyeLoupe(sourceEl, srcW, srcH, rightBox, rightLoupe, rightLoupeCtx, lm[473], theme);
  document.getElementById("loupeInfo").textContent = `${verg.distanceCm.toFixed(0)}cm · VERG ${verg.vergenceAngleDeg.toFixed(1)}° · SHARP ${qual.sharpness.toFixed(0)}`;

  // Gaze text
  const mirror = opts.mirror.checked && runningMode === "VIDEO";
  let gazeLabel = "CENTER";
  if (gazeOff.hxRatio < 0.37) gazeLabel = mirror ? "RIGHT" : "LEFT";
  else if (gazeOff.hxRatio > 0.63) gazeLabel = mirror ? "LEFT" : "RIGHT";
  else if (gazeOff.vyRatio < 0.33) gazeLabel = "UP";
  else if (gazeOff.vyRatio > 0.67) gazeLabel = "DOWN";
  document.getElementById("mGaze").textContent = gazeLabel;
  document.getElementById("fltGaze").textContent = `GAZE: ${gazeLabel}`;

  // 52 Blendshapes
  const cats = result.faceBlendshapes?.[0]?.categories || [];
  const b = {}; for (const c of cats) b[c.categoryName] = c.score;
  const smile = ((b.mouthSmileLeft || 0) + (b.mouthSmileRight || 0)) / 2;
  const browUp = ((b.browInnerUp || 0) + (b.browOuterUpLeft || 0) + (b.browOuterUpRight || 0)) / 3;
  const browDown = ((b.browDownLeft || 0) + (b.browDownRight || 0)) / 2;
  const blinkL = b.eyeBlinkLeft || 0, blinkR = b.eyeBlinkRight || 0;
  const squint = ((b.eyeSquintLeft || 0) + (b.eyeSquintRight || 0)) / 2;
  const jawOpen = b.jawOpen || 0, pucker = b.mouthPucker || 0, cheekPuff = b.cheekPuff || 0;
  const frown = ((b.mouthFrownLeft || 0) + (b.mouthFrownRight || 0)) / 2;

  setMeter("smile", smile); setMeter("browUp", browUp); setMeter("browDown", browDown);
  setMeter("blinkL", blinkL); setMeter("blinkR", blinkR); setMeter("squint", squint);
  setMeter("jawOpen", jawOpen); setMeter("pucker", pucker); setMeter("cheekPuff", cheekPuff); setMeter("frown", frown);
  document.getElementById("leftOpenLbl").textContent = `Open: ${Math.round((1 - blinkL) * 100)}%`;
  document.getElementById("rightOpenLbl").textContent = `Open: ${Math.round((1 - blinkR) * 100)}%`;

  const avgBlink = (blinkL + blinkR) / 2;
  const now = performance.now();
  if (avgBlink > 0.58 && !blinkArmed) { blinkArmed = true; blinkTimestamps.push(now); }
  else if (avgBlink < 0.35 && blinkArmed) blinkArmed = false;
  blinkTimestamps = blinkTimestamps.filter((t) => now - t <= 60000);
  document.getElementById("mBlinks").textContent = `${blinkTimestamps.length} / min`;

  const expr = classifyExpression(b);
  hudExprTag.textContent = `EXPRESSION: ${expr.toUpperCase()}`;
  document.getElementById("mMood").textContent = expr;
  if (expr !== lastExpr) {
    if (expr !== "Neutral" && expr !== "Blink") logEvent("PATTERN", `${expr} (${verg.distanceCm.toFixed(0)}cm, Sym ${symmetry.toFixed(0)}%)`);
    lastExpr = expr;
  }

  lastBiometrics = {
    symmetry, earL, earR, mar, ipd,
    distanceCm: verg.distanceCm,
    vergenceAngleDeg: verg.vergenceAngleDeg,
    sharpness: qual.sharpness,
    brightness: qual.brightness,
    expr,
  };

  // Structured Camera Quality Diagnostics (resolution, focus, lighting, distance)
  const camQual = assessCameraQuality({
    width: srcW,
    height: srcH,
    sharpness: qual.sharpness,
    brightness: qual.brightness,
    ipdPx: ipd,
    facePresent: true,
  });
  lastBiometrics.quality = camQual;
  renderQualityDiagnostics(camQual);

  // Publish safe, ephemeral in-memory gaze/blink tick for the opt-in Eye Control tab
  const lookLeftL = b.eyeLookOutLeft || 0, lookRightL = b.eyeLookInLeft || 0;
  const lookLeftR = b.eyeLookInRight || 0, lookRightR = b.eyeLookOutRight || 0;
  const lookUp = ((b.eyeLookUpLeft || 0) + (b.eyeLookUpRight || 0)) / 2;
  const lookDown = ((b.eyeLookDownLeft || 0) + (b.eyeLookDownRight || 0)) / 2;
  // Blendshape horizontal look in unmirrored camera frame
  const rawBlendX = 0.5 + (((lookRightL + lookRightR) - (lookLeftL + lookLeftR)) / 4) * 1.15;
  const rawBlendY = 0.5 + ((lookDown - lookUp) * 0.65);

  // MediaPipe *Left/*Right blendshapes are in the subject's anatomical frame.
  // When facing a mirrored front webcam, subject's LEFT IS screen-LEFT (do NOT invert).
  // When unmirrored (rear camera), flip so coordinate matches raw image X.
  const gxNorm = mirror ? (1 - gazeOff.hxRatio) : gazeOff.hxRatio;
  const bxNorm = mirror ? rawBlendX : (1 - rawBlendX);
  let fMinX = 1, fMaxX = 0;
  for (let i = 0; i < Math.min(468, lm.length); i++) {
    if (lm[i].x < fMinX) fMinX = lm[i].x;
    if (lm[i].x > fMaxX) fMaxX = lm[i].x;
  }
  const faceWidthPct = (fMaxX - fMinX) * 100;
  const perEyeLock = {
    left: Boolean(lm[468] && lm[33] && lm[133]) && earL > 0.14,
    right: Boolean(lm[473] && lm[362] && lm[263]) && earR > 0.14,
  };
  const eyeLockFactor = (perEyeLock.left && perEyeLock.right) ? 1.0 : ((perEyeLock.left || perEyeLock.right) ? 0.72 : 0.2);
  const qualityFactor = qual.brightness < 28 ? 0.35 : (qual.sharpness < 35 ? 0.5 : 1.0);
  const trackConfidence = Math.max(0, Math.min(1, (symmetry / 100) * eyeLockFactor * qualityFactor));
  window.EyeTextGazeStream?.onTick({
    facePresent: true,
    gazeX: Math.max(0, Math.min(1, gxNorm)),
    gazeY: Math.max(0, Math.min(1, gazeOff.vyRatio)),
    blendGazeX: Math.max(0, Math.min(1, bxNorm)),
    blendGazeY: Math.max(0, Math.min(1, rawBlendY)),
    yawDeg: pose.yaw,
    pitchDeg: pose.pitch,
    rollDeg: pose.roll,
    mirrored: mirror,
    avgBlink,
    earL,
    earR,
    ipdPx: ipd,
    distanceCm: verg.distanceCm,
    faceWidthPct,
    brightness: qual.brightness,
    sharpness: qual.sharpness,
    perEyeLock,
    frameDropCount: window.__eyetextDrops || 0,
    confidence: Number(trackConfidence.toFixed(3)),
    fps: fpsSmooth,
    latencyMs,
    sourceEl,
    srcW,
    srcH,
    landmarks: lm,
    theme: activeTheme,
  });

  const md = document.querySelector("details.matrix");
  if (md && md.open && cats.length) {
    document.getElementById("allBlendshapes").innerHTML = [...cats].sort((x, y) => y.score - x.score)
      .map((c) => `<div class="m-item"><span>${c.categoryName}</span><strong>${(c.score * 100).toFixed(0)}%</strong></div>`).join("");
  }

  history.push({ smile, blink: avgBlink, jaw: jawOpen, sharp: Math.min(1, Math.log10(1 + qual.sharpness) / Math.log10(6000)) });
  if (history.length > MAX_HISTORY) history.shift();
  drawTimeline();

  const radarEl = document.getElementById("bioRadarEchart");
  if (radarEl) {
    const lightScore = qual.brightness < 40 || qual.brightness > 225 ? 25 : Math.max(30, 100 - Math.abs(qual.brightness - 130) * 0.65);
    const posePenalty = Math.min(75, Math.abs(pose.yaw) * 1.4 + Math.abs(pose.pitch) * 1.6);
    const distScore = verg.distanceCm > 0 ? Math.max(15, Math.min(100, 100 - Math.abs(verg.distanceCm - 32) * 1.8)) : 0;
    renderBioRadarChart(radarEl, {
      symmetry,
      sharpNorm: Math.min(100, (qual.sharpness / 350) * 100),
      lightNorm: lightScore,
      poseScore: Math.max(15, 100 - posePenalty),
      eyeOpen: Math.max(0, Math.min(100, (1 - avgBlink) * 100)),
      distScore,
    });
  }

  if (opts.autoCap.checked && camQual.ocrSafe && qual.sharpness >= 300 && verg.distanceCm <= 40 && now - lastAutoCapTs > 4500) {
    lastAutoCapTs = now;
    const u = captureEyeCropDataUrl("left");
    if (u) { saveSnapshotCard(u, "AUTO EYE"); logEvent("AUTO", `Auto-captured sharp eye (${verg.distanceCm.toFixed(0)}cm).`); }
  }
}

function renderQualityDiagnostics(camQual) {
  const pill = document.getElementById("diagOverallPill");
  const summary = document.getElementById("diagSummary");
  const grid = document.getElementById("diagChecks");
  if (!pill || !summary || !grid) return;

  const cls = camQual.status === "good" ? "ready" : camQual.status === "warn" ? "busy" : "err";
  const label = camQual.status === "good" ? "GOOD" : camQual.status === "warn" ? "WARN" : "REJECT";
  pill.className = `status-pill ${cls}`;
  pill.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
  summary.textContent = camQual.summary;
  grid.innerHTML = camQual.checks
    .map(
      (c) =>
        `<div class="diag-chip ${c.level}"><strong>${c.key.toUpperCase()}</strong><span>${c.value}</span></div>`,
    )
    .join("");
}

function captureEyeCropCanvas(side) {
  if (!lastResult?.faceLandmarks?.length || !lastSourceEl) return null;
  const lm = lastResult.faceLandmarks[0];
  const srcW = lastSourceEl.videoWidth || lastSourceEl.naturalWidth;
  const srcH = lastSourceEl.videoHeight || lastSourceEl.naturalHeight;
  const indices = side === "left" ? [33, 133, 159, 145, 160, 144, 158, 153] : [362, 263, 386, 374, 385, 380, 387, 373];
  const box = getBounds(lm, indices, srcW, srcH, 0.55);
  const out = document.createElement("canvas"); out.width = 360; out.height = 200;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, out.width, out.height);
  const sc = Math.min(out.width / box.w, out.height / box.h);
  const dw = box.w * sc, dh = box.h * sc;
  ctx.drawImage(lastSourceEl, box.x, box.y, box.w, box.h, (out.width - dw) / 2, (out.height - dh) / 2, dw, dh);
  return out;
}
function captureEyeCropDataUrl(side) { const c = captureEyeCropCanvas(side); return c ? c.toDataURL("image/png") : null; }

function binarizeCanvas(srcCanvas, mirror) {
  const w = srcCanvas.width, h = srcCanvas.height;
  const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
  const ctx = tmp.getContext("2d");
  if (mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
  ctx.drawImage(srcCanvas, 0, 0);
  const img = ctx.getImageData(0, 0, w, h); const d = img.data;
  let minL = 255, maxL = 0;
  for (let i = 0; i < d.length; i += 4) { const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; if (l < minL) minL = l; if (l > maxL) maxL = l; }
  const cut = minL + Math.max(1, maxL - minL) * 0.55;
  for (let i = 0; i < d.length; i += 4) { const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; const v = l <= cut ? 0 : 255; d[i] = v; d[i + 1] = v; d[i + 2] = v; d[i + 3] = 255; }
  ctx.putImageData(img, 0, 0);
  return tmp;
}

async function runDualPassLiveOcr(eyeCanvas, label) {
  if (ocrBusy || !eyeCanvas) return;
  ocrBusy = true; btnAutoOcr.disabled = true; btnBurstStack.disabled = true;
  setLiveOcrPill("busy", "SCANNING...");
  liveOcrMeta.textContent = `Running normal + mirrored OCR on ${label}...`;
  const t0 = performance.now();
  try {
    await window.EyeTextBridge.loadOcrEngine();
    const norm = binarizeCanvas(eyeCanvas, false), mir = binarizeCanvas(eyeCanvas, true);
    const o = { tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ", tessedit_pageseg_mode: "7" };
    const [rN, rM] = await Promise.all([window.Tesseract.recognize(norm, "eng", o), window.Tesseract.recognize(mir, "eng", o)]);
    const clean = (r) => ({
      text: window.EyeTextBridge.normalizeAllCapsHomoglyphs((r.data.text || "").trim().replace(/\s+/g, " ")),
      conf: typeof r.data.confidence === "number" ? r.data.confidence : 0,
    });
    const a = clean(rN), b = clean(rM);
    const best = a.conf >= b.conf ? { ...a, mode: "normal" } : { ...b, mode: "mirrored" };
    const ms = Math.round(performance.now() - t0);
    if (best.text && best.conf >= 40) {
      liveOcrValue.textContent = best.text;
      setLiveOcrPill("ready", `${best.conf.toFixed(0)}% ${best.mode.toUpperCase()}`);
      liveOcrMeta.textContent = `${label} • ${ms} ms • ${best.conf.toFixed(1)}% (${best.mode})`;
      logEvent("OCR", `Read "${best.text}" (${best.conf.toFixed(0)}%, ${best.mode}).`);
    } else {
      liveOcrValue.textContent = "(no confident text)";
      setLiveOcrPill("", "REJECTED");
      liveOcrMeta.textContent = `${label} • ${ms} ms • Move closer or brighten screen text.`;
    }
  } catch (err) {
    setLiveOcrPill("err", "ERROR"); liveOcrMeta.textContent = err.message || "OCR failed.";
  } finally {
    ocrBusy = false; if (facePresent) { btnAutoOcr.disabled = false; btnBurstStack.disabled = false; }
  }
}

async function runBurstStackAndOcr() {
  if (!facePresent || ocrBusy) return;
  const frames = []; const N = 6;
  setLiveOcrPill("busy", `BURST 0/${N}`);
  for (let i = 0; i < N; i++) {
    const c = captureEyeCropCanvas("left");
    if (c) frames.push(c.getContext("2d").getImageData(0, 0, c.width, c.height).data);
    setLiveOcrPill("busy", `BURST ${i + 1}/${N}`);
    await new Promise((r) => setTimeout(r, 85));
  }
  if (!frames.length) return;
  const stackedRes = stackBurstFrames(frames, 360, 200, { inpaint: true, sharpenAmount: 1.35 });
  updateLiveSnr(stackedRes.singleSnrDb, stackedRes.stackedSnrDb, stackedRes.snrGainDb);
  const c = document.createElement("canvas"); c.width = 360; c.height = 200;
  c.getContext("2d").putImageData(new ImageData(stackedRes.enhanced, 360, 200), 0, 0);
  saveSnapshotCard(c.toDataURL("image/png"), `STACK +${stackedRes.snrGainDb.toFixed(1)}dB`);
  logEvent("BURST", `6× stack done: SNR ${stackedRes.singleSnrDb.toFixed(1)} → ${stackedRes.stackedSnrDb.toFixed(1)} dB (+${stackedRes.snrGainDb.toFixed(2)} dB).`);
  await runDualPassLiveOcr(c, `6× Glint-Masked Stack (+${stackedRes.snrGainDb.toFixed(2)} dB)`);
}

function stopLive() {
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  if (currentStream) { currentStream.getTracks().forEach((t) => t.stop()); currentStream = null; }
  liveVideo.srcObject = null; liveVideo.pause();
  btnStop.disabled = true; btnSwitch.disabled = true; btnStart.disabled = false;
  setStatus("", "IDLE");
}

function loopVideo() {
  if (!currentStream && liveVideo.paused) return;
  if (liveVideo.readyState >= 2 && liveVideo.currentTime !== lastVideoTime) {
    lastVideoTime = liveVideo.currentTime;
    const t0 = performance.now();
    const res = landmarker.detectForVideo(liveVideo, t0);
    const dt = performance.now() - t0;
    if (lastFrameTs > 0) {
      const gapMs = t0 - lastFrameTs;
      if (gapMs > 65) window.__eyetextDrops = (window.__eyetextDrops || 0) + 1;
      const inst = 1000 / Math.max(1, gapMs);
      fpsSmooth = fpsSmooth ? 0.85 * fpsSmooth + 0.15 * inst : inst;
      document.getElementById("mFps").textContent = fpsSmooth.toFixed(1);
      document.getElementById("fltFps").textContent = `FPS: ${fpsSmooth.toFixed(1)}`;
    }
    lastFrameTs = t0;
    processResult(liveVideo, liveVideo.videoWidth, liveVideo.videoHeight, res, dt);
  }
  rafId = requestAnimationFrame(loopVideo);
}

async function startLiveCamera() {
  stopLive();
  staticPreview.style.display = "none"; liveVideo.style.display = "block";
  viewportEmpty.classList.add("hidden");
  try {
    await ensureLandmarker("VIDEO");
    setStatus("busy", "OPENING CAMERA...");
    currentStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    liveVideo.srcObject = currentStream; await liveVideo.play();
    lastVideoTime = -1; lastFrameTs = 0;
    btnStop.disabled = false; btnSwitch.disabled = false; btnStart.disabled = true;
    setStatus("live", "LIVE RED LOCK");
    logEvent("CAM", `Camera active (${liveVideo.videoWidth}×${liveVideo.videoHeight}).`);
    rafId = requestAnimationFrame(loopVideo);
  } catch (err) {
    setStatus("err", "CAMERA ERROR"); viewportEmpty.classList.remove("hidden");
    logEvent("ERROR", err.message || "Could not access camera.");
  }
}

async function handleUploadedMedia(file) {
  stopLive(); viewportEmpty.classList.add("hidden");
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("video/")) {
    try {
      await ensureLandmarker("VIDEO");
      staticPreview.style.display = "none"; liveVideo.style.display = "block";
      liveVideo.src = url; liveVideo.loop = true; await liveVideo.play();
      btnStop.disabled = false; setStatus("live", "VIDEO LOCK LIVE");
      rafId = requestAnimationFrame(loopVideo);
    } catch (err) { setStatus("err", "VIDEO ERROR"); logEvent("ERROR", err.message); }
    return;
  }
  try {
    await ensureLandmarker("IMAGE");
    liveVideo.style.display = "none"; staticPreview.style.display = "block";
    staticPreview.onload = () => {
      const t0 = performance.now();
      const res = landmarker.detect(staticPreview);
      processResult(staticPreview, staticPreview.naturalWidth, staticPreview.naturalHeight, res, performance.now() - t0);
      setStatus("live", "IMAGE LOCKED");
    };
    staticPreview.src = url;
  } catch (err) { setStatus("err", "IMAGE ERROR"); logEvent("ERROR", err.message); }
}

function toggleTheater(force) {
  isTheater = typeof force === "boolean" ? force : !isTheater;
  cockpitGrid.classList.toggle("theater", isTheater);
  viewportFrame.classList.toggle("theater-mode", isTheater);
  btnExpand.textContent = isTheater ? "Exit Theater" : "Expand View";
}

btnStart.onclick = startLiveCamera;
btnStartHero.onclick = startLiveCamera;
btnStop.onclick = () => { stopLive(); logEvent("CAM", "Stopped."); };
btnSwitch.onclick = () => { facingMode = facingMode === "user" ? "environment" : "user"; opts.mirror.checked = facingMode === "user"; startLiveCamera(); };
btnExpand.onclick = () => toggleTheater();
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && isTheater) toggleTheater(false); });
btnAutoOcr.onclick = () => {
  const consentBox = document.getElementById("reflConsent");
  if (consentBox && !consentBox.checked) {
    setLiveOcrPill("busy", "CONSENT NEEDED");
    liveOcrMeta.textContent = "Confirm explicit reflection consent in Corneal Lab & OCR (own eye / consented material only).";
    logEvent("PRIVACY", "Blocked live reflection OCR pending explicit consent.");
    return;
  }
  const q = lastBiometrics.quality;
  if (q && q.status === "reject") {
    setLiveOcrPill("", "QUALITY REJECT");
    liveOcrValue.textContent = "(rejected — unreliable frame)";
    liveOcrMeta.textContent = q.summary;
    logEvent("QUALITY", `Rejected OCR: ${q.summary}`);
    return;
  }
  const c = captureEyeCropCanvas("left");
  if (c) { saveSnapshotCard(c.toDataURL("image/png"), "OCR CROP"); runDualPassLiveOcr(c, "Left Eye Crop"); }
};
btnBurstStack.onclick = () => {
  const consentBox = document.getElementById("reflConsent");
  if (consentBox && !consentBox.checked) {
    setLiveOcrPill("busy", "CONSENT NEEDED");
    liveOcrMeta.textContent = "Confirm explicit reflection consent in Corneal Lab & OCR (own eye / consented material only).";
    logEvent("PRIVACY", "Blocked live burst OCR pending explicit consent.");
    return;
  }
  const q = lastBiometrics.quality;
  if (q && q.status === "reject") {
    setLiveOcrPill("", "QUALITY REJECT");
    liveOcrValue.textContent = "(rejected — unreliable frame)";
    liveOcrMeta.textContent = q.summary;
    logEvent("QUALITY", `Rejected burst OCR: ${q.summary}`);
    return;
  }
  runBurstStackAndOcr();
};
btnSendL.onclick = () => { const u = captureEyeCropDataUrl("left"); if (u) { saveSnapshotCard(u, "LEFT EYE"); window.EyeTextBridge?.inspectEyeDataUrl(u, "LEFT EYE"); } };
btnSendR.onclick = () => { const u = captureEyeCropDataUrl("right"); if (u) { saveSnapshotCard(u, "RIGHT EYE"); window.EyeTextBridge?.inspectEyeDataUrl(u, "RIGHT EYE"); } };
btnSnapRecord.onclick = () => { const u = captureEyeCropDataUrl("left"); if (u) { saveSnapshotCard(u, "SNAPSHOT"); logEvent("SNAP", `Saved (${lastBiometrics.distanceCm.toFixed(0)}cm).`); } };
btnPrintReport.onclick = () => window.print();
btnClearSnaps.onclick = () => { snapStrip.innerHTML = `<div class="snap-empty">No snapshots yet.</div>`; };
btnClearLog.onclick = () => { document.getElementById("eventLog").innerHTML = ""; };
uploadInput.onchange = (e) => { if (e.target.files[0]) handleUploadedMedia(e.target.files[0]); };
btnExport.onclick = () => {
  if (!lastResult) return;
  const payload = {
    timestamp: new Date().toISOString(),
    biometrics: lastBiometrics,
    landmarks_count: lastResult.faceLandmarks?.[0]?.length || 0,
    face_landmarks: lastResult.faceLandmarks?.[0] || [],
    blendshapes: lastResult.faceBlendshapes?.[0]?.categories || [],
    transformation_matrix: Array.from(lastResult.facialTransformationMatrixes?.[0]?.data || []),
  };
  const a = document.createElement("a");
  a.download = `vision_studio_telemetry_${Date.now()}.json`;
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
  a.click();
};
opts.mirror.onchange = () => viewportStage.classList.toggle("mirrored", opts.mirror.checked && runningMode === "VIDEO");
drawTimeline();
const initRadar = document.getElementById("bioRadarEchart");
if (initRadar) renderBioRadarChart(initRadar, {});
window.EyeTextCharts = {
  refreshTrackerCharts() {
    drawTimeline();
    const r = document.getElementById("bioRadarEchart");
    if (r) {
      const q = lastBiometrics.quality;
      renderBioRadarChart(r, {
        symmetry: lastBiometrics.symmetry,
        sharpNorm: Math.min(100, (lastBiometrics.sharpness / 350) * 100),
        lightNorm: q ? (lastBiometrics.brightness < 40 || lastBiometrics.brightness > 225 ? 25 : Math.max(30, 100 - Math.abs(lastBiometrics.brightness - 130) * 0.65)) : 0,
        poseScore: lastResult ? 80 : 0,
        eyeOpen: lastResult ? 90 : 0,
        distScore: lastBiometrics.distanceCm ? Math.max(15, Math.min(100, 100 - Math.abs(lastBiometrics.distanceCm - 32) * 1.8)) : 0,
      });
    }
  },
};
ensureECharts().then(() => window.EyeTextCharts.refreshTrackerCharts());
