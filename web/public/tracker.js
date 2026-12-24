// Face & Corneal Vision Studio — Red-Lock 478-Point Tracker, Biometrics,
// Capture Readiness Coach, Multi-Frame Burst Stacking & 1-Click Dual-Pass OCR.

import {
  DrawingUtils,
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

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
const timelineCanvas = document.getElementById("timelineCanvas"), tCtx = timelineCanvas.getContext("2d");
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
let isExpanded = false;
let ocrBusy = false;
let lastBiometrics = { symmetry: 0, earL: 0, earR: 0, mar: 0, ipd: 0, sharpness: 0, brightness: 0, expr: "Neutral" };

const history = [];
const MAX_HISTORY = 100;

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
}

function setLiveOcrPill(state, label) {
  liveOcrPill.className = "status-pill" + (state ? " " + state : "");
  liveOcrPill.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
}

function setActionButtons(enabled) {
  btnAutoOcr.disabled = !enabled;
  btnBurstStack.disabled = !enabled;
  btnSendL.disabled = !enabled;
  btnSendR.disabled = !enabled;
  btnSnapRecord.disabled = !enabled;
  btnExport.disabled = !enabled;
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

function dist2d(a, b, w = 1, h = 1) {
  return Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);
}

function computeEAR(lm, idx, w, h) {
  const v1 = dist2d(lm[idx[1]], lm[idx[5]], w, h);
  const v2 = dist2d(lm[idx[2]], lm[idx[4]], w, h);
  const hz = dist2d(lm[idx[0]], lm[idx[3]], w, h);
  return hz > 1e-4 ? (v1 + v2) / (2 * hz) : 0;
}

function computeMAR(lm, w, h) {
  const v = dist2d(lm[13], lm[14], w, h);
  const hz = dist2d(lm[78], lm[308], w, h);
  return hz > 1e-4 ? v / hz : 0;
}

function computeSymmetry(lm) {
  const midX = (lm[1].x + lm[168].x + lm[152].x) / 3;
  const pairs = [[33, 263], [133, 362], [70, 300], [105, 334], [61, 291], [234, 454], [172, 397]];
  const faceWidth = Math.max(Math.abs(lm[454].x - lm[234].x), 1e-4);
  let totalErr = 0;
  for (const [lIdx, rIdx] of pairs) {
    totalErr += (Math.abs(Math.abs(midX - lm[lIdx].x) - Math.abs(lm[rIdx].x - midX)) + Math.abs(lm[lIdx].y - lm[rIdx].y) * 0.6) / faceWidth;
  }
  return Math.max(0, Math.min(100, (1 - (totalErr / pairs.length) * 2.4) * 100));
}

function computeFrameQuality(sourceEl, w, h) {
  const sw = 160;
  const sh = Math.max(90, Math.round((sw * h) / Math.max(w, 1)));
  if (sampleCanvas.width !== sw || sampleCanvas.height !== sh) { sampleCanvas.width = sw; sampleCanvas.height = sh; }
  sampleCtx.drawImage(sourceEl, 0, 0, sw, sh);
  const { data } = sampleCtx.getImageData(0, 0, sw, sh);
  const lum = new Float32Array(sw * sh);
  let sumLum = 0;
  for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
    const v = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    lum[i] = v;
    sumLum += v;
  }
  let lapSum = 0, lapSq = 0, count = 0;
  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const idx = y * sw + x;
      const lap = -4 * lum[idx] + lum[idx - 1] + lum[idx + 1] + lum[idx - sw] + lum[idx + sw];
      lapSum += lap;
      lapSq += lap * lap;
      count++;
    }
  }
  const meanLap = count ? lapSum / count : 0;
  const variance = count ? Math.max(0, lapSq / count - meanLap * meanLap) : 0;
  return { sharpness: variance, brightness: sumLum / lum.length };
}

function matrixToEulerDeg(m) {
  if (!m || m.length < 16) return { yaw: 0, pitch: 0, roll: 0 };
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const sy = Math.hypot(r00, r10);
  const deg = 180 / Math.PI;
  if (sy > 1e-6) {
    return { yaw: Math.atan2(-r20, sy) * deg, pitch: Math.atan2(r21, r22) * deg, roll: Math.atan2(r10, r00) * deg };
  }
  return { yaw: Math.atan2(-r20, sy) * deg, pitch: Math.atan2(-m[9], m[5]) * deg, roll: 0 };
}

function getBounds(landmarks, indices, w, h, padRatio = 0.52) {
  let minX = w, minY = h, maxX = 0, maxY = 0;
  for (const idx of indices) {
    const lm = landmarks[idx];
    if (!lm) continue;
    const x = lm.x * w, y = lm.y * h;
    if (x < minX) minX = x; if (y < minY) minY = y;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y;
  }
  const bw = Math.max(12, maxX - minX);
  const bh = Math.max(8, maxY - minY);
  const px = bw * padRatio;
  const py = Math.max(bh * padRatio, bw * 0.25);
  const x1 = Math.max(0, minX - px), y1 = Math.max(0, minY - py);
  const x2 = Math.min(w, maxX + px), y2 = Math.min(h, maxY + py);
  return { x: x1, y: y1, w: Math.max(12, x2 - x1), h: Math.max(12, y2 - y1) };
}

function getFaceBox(landmarks, w, h) {
  let minX = w, minY = h, maxX = 0, maxY = 0;
  for (let i = 0; i < Math.min(468, landmarks.length); i++) {
    const x = landmarks[i].x * w, y = landmarks[i].y * h;
    if (x < minX) minX = x; if (y < minY) minY = y;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y;
  }
  const padX = (maxX - minX) * 0.12, padY = (maxY - minY) * 0.12;
  return {
    x: Math.max(0, minX - padX),
    y: Math.max(0, minY - padY),
    w: Math.min(w, maxX + padX) - Math.max(0, minX - padX),
    h: Math.min(h, maxY + padY) - Math.max(0, minY - padY),
  };
}

// Tactical RED corner-bracket target lock box
function drawRedTargetBox(ctx, box) {
  const { x, y, w, h } = box;
  const corner = Math.max(16, Math.min(w, h) * 0.16);
  ctx.save();
  ctx.strokeStyle = "rgba(239, 68, 68, 0.35)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(x, y, w, h);

  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + corner); ctx.lineTo(x, y); ctx.lineTo(x + corner, y);
  // Top-right
  ctx.moveTo(x + w - corner, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + corner);
  // Bottom-left
  ctx.moveTo(x, y + h - corner); ctx.lineTo(x, y + h); ctx.lineTo(x + corner, y + h);
  // Bottom-right
  ctx.moveTo(x + w - corner, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - corner);
  ctx.stroke();
  ctx.restore();
}

function drawHeadPoseAxes(ctx, noseLm, pose, w, h) {
  const nx = noseLm.x * w, ny = noseLm.y * h;
  const len = Math.min(w, h) * 0.13;
  const yr = (pose.yaw * Math.PI) / 180;
  const pr = (pose.pitch * Math.PI) / 180;
  const drawVec = (dx, dy, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(nx, ny); ctx.lineTo(nx + dx, ny + dy); ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(nx + dx, ny + dy, 3.5, 0, Math.PI * 2); ctx.fill();
  };
  drawVec(Math.cos(yr) * len, Math.sin(pr) * len * 0.35, "#ef4444");
  drawVec(-Math.sin(yr) * len * 0.25, -Math.cos(pr) * len, "#ffffff");
  drawVec(-Math.sin(yr) * len, Math.sin(pr) * len, "#38c6f4");
}

function estimateGaze(landmarks) {
  if (!landmarks || landmarks.length < 478) return "—";
  const lIris = landmarks[468], lOuter = landmarks[33], lInner = landmarks[133];
  const rIris = landmarks[473], rInner = landmarks[362], rOuter = landmarks[263];
  const lTop = landmarks[159], lBot = landmarks[145];
  const lx = (lIris.x - Math.min(lOuter.x, lInner.x)) / Math.max(Math.abs(lInner.x - lOuter.x), 1e-4);
  const rx = (rIris.x - Math.min(rInner.x, rOuter.x)) / Math.max(Math.abs(rOuter.x - rInner.x), 1e-4);
  const hx = (lx + rx) / 2;
  const vy = (lIris.y - Math.min(lTop.y, lBot.y)) / Math.max(Math.abs(lBot.y - lTop.y), 1e-4);
  const mirror = opts.mirror.checked && runningMode === "VIDEO";
  if (hx < 0.37) return mirror ? "RIGHT" : "LEFT";
  if (hx > 0.63) return mirror ? "LEFT" : "RIGHT";
  if (vy < 0.33) return "UP";
  if (vy > 0.67) return "DOWN";
  return "CENTER";
}

function drawEyeLoupe(sourceEl, srcW, srcH, box, dstCanvas, dstCtx, irisLm) {
  const dw = dstCanvas.width, dh = dstCanvas.height;
  dstCtx.fillStyle = "#0a0e15";
  dstCtx.fillRect(0, 0, dw, dh);
  const scale = Math.min(dw / box.w, dh / box.h);
  const rw = box.w * scale, rh = box.h * scale;
  const ox = (dw - rw) / 2, oy = (dh - rh) / 2;
  dstCtx.drawImage(sourceEl, box.x, box.y, box.w, box.h, ox, oy, rw, rh);
  if (irisLm) {
    const ix = ox + (irisLm.x * srcW - box.x) * scale;
    const iy = oy + (irisLm.y * srcH - box.y) * scale;
    dstCtx.strokeStyle = "#ef4444";
    dstCtx.lineWidth = 1.8;
    dstCtx.beginPath();
    dstCtx.arc(ix, iy, Math.min(rw, rh) * 0.23, 0, Math.PI * 2);
    dstCtx.stroke();
    dstCtx.beginPath();
    dstCtx.moveTo(ix - 11, iy); dstCtx.lineTo(ix + 11, iy);
    dstCtx.moveTo(ix, iy - 11); dstCtx.lineTo(ix, iy + 11);
    dstCtx.stroke();
  }
}

function drawTimeline() {
  const w = timelineCanvas.width, h = timelineCanvas.height;
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  tCtx.fillStyle = isDark ? "#0a0f16" : "#f8fafc";
  tCtx.fillRect(0, 0, w, h);

  tCtx.strokeStyle = isDark ? "rgba(148,163,184,0.14)" : "rgba(100,116,139,0.16)";
  tCtx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const gy = (h * i) / 4;
    tCtx.beginPath(); tCtx.moveTo(0, gy); tCtx.lineTo(w, gy); tCtx.stroke();
  }
  if (history.length < 2) return;

  const drawSeries = (key, color) => {
    tCtx.strokeStyle = color;
    tCtx.lineWidth = 2.2;
    tCtx.beginPath();
    history.forEach((pt, idx) => {
      const x = (idx / (MAX_HISTORY - 1)) * w;
      const y = h - 8 - Math.max(0, Math.min(1, pt[key])) * (h - 16);
      if (idx === 0) tCtx.moveTo(x, y); else tCtx.lineTo(x, y);
    });
    tCtx.stroke();
  };
  drawSeries("sharp", "#7c3aed");
  drawSeries("jaw", "#d97706");
  drawSeries("blink", "#0284c7");
  drawSeries("smile", "#dc2626");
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
  const jaw = b.jawOpen || 0;
  const blinkL = b.eyeBlinkLeft || 0, blinkR = b.eyeBlinkRight || 0;
  const frown = ((b.mouthFrownLeft || 0) + (b.mouthFrownRight || 0)) / 2;
  if (blinkL > 0.6 && blinkR > 0.6) return "Blink";
  if ((blinkL > 0.6 && blinkR < 0.25) || (blinkR > 0.6 && blinkL < 0.25)) return "Winking";
  if (jaw > 0.45 && browUp > 0.35) return "Surprised";
  if (jaw > 0.38) return "Speaking / Open";
  if (smile > 0.42) return "Smiling";
  if (browDown > 0.42) return "Focused / Serious";
  if (frown > 0.38) return "Frowning";
  if (browUp > 0.42) return "Raised Brows";
  return "Neutral";
}

function updateReadinessCoach(ipd, sharpness, brightness) {
  if (brightness < 45) {
    hudCoachTag.className = "hud-tag coach";
    hudCoachTag.textContent = "COACH: DIM LIGHTING";
  } else if (sharpness < 120) {
    hudCoachTag.className = "hud-tag coach";
    hudCoachTag.textContent = "COACH: HOLD STEADY (BLURRY)";
  } else if (ipd < 135) {
    hudCoachTag.className = "hud-tag coach";
    hudCoachTag.textContent = "COACH: MOVE CLOSER FOR OCR";
  } else {
    hudCoachTag.className = "hud-tag coach ok";
    hudCoachTag.textContent = "COACH: READY FOR CORNEAL OCR";
  }
}

function saveSnapshotCard(dataUrl, label) {
  const empty = snapStrip.querySelector(".snap-empty");
  if (empty) empty.remove();
  const card = document.createElement("div");
  card.className = "snap-card";
  const ts = new Date().toTimeString().slice(0, 8);
  card.innerHTML = `<img src="${dataUrl}" alt="${label}" /><div class="snap-meta"><strong>${label}</strong> · ${ts}<br/>Sym ${lastBiometrics.symmetry.toFixed(0)}% · Sharp ${lastBiometrics.sharpness.toFixed(0)}</div>`;
  card.onclick = () => window.EyeTextBridge?.inspectEyeDataUrl(dataUrl, label);
  snapStrip.prepend(card);
  while (snapStrip.children.length > 8) snapStrip.removeChild(snapStrip.lastChild);
}

function processResult(sourceEl, srcW, srcH, result, latencyMs) {
  lastResult = result;
  lastSourceEl = sourceEl;
  viewportStage.classList.toggle("mirrored", opts.mirror.checked && runningMode === "VIDEO");
  if (overlay.width !== srcW || overlay.height !== srcH) { overlay.width = srcW; overlay.height = srcH; }
  overlayCtx.clearRect(0, 0, srcW, srcH);

  const qual = computeFrameQuality(sourceEl, srcW, srcH);
  document.getElementById("mLatency").textContent = `${latencyMs.toFixed(0)} ms`;
  document.getElementById("mSharp").textContent = qual.sharpness.toFixed(0);
  document.getElementById("mBright").textContent = qual.brightness.toFixed(0);

  const faces = result.faceLandmarks || [];
  document.getElementById("faceCountBadge").textContent = `${faces.length} ${faces.length === 1 ? "Face" : "Faces"}`;

  if (faces.length === 0) {
    if (facePresent) { logEvent("TRACK", "Target lost."); facePresent = false; }
    hudFaceTag.textContent = "TARGET: NOT DETECTED";
    hudExprTag.textContent = "EXPRESSION: —";
    hudCoachTag.className = "hud-tag coach";
    hudCoachTag.textContent = "COACH: ALIGN FACE";
    document.getElementById("mLandmarks").textContent = "0";
    document.getElementById("loupeInfo").textContent = "NO IRIS LOCKED";
    setActionButtons(false);
    return;
  }

  const lm = faces[0];
  if (!facePresent) { logEvent("LOCK", `Red lock acquired (${lm.length} landmarks).`); facePresent = true; }
  hudFaceTag.textContent = `LOCKED: ${lm.length} PTS`;
  document.getElementById("mLandmarks").textContent = String(lm.length);
  setActionButtons(true);

  // RED TACTICAL FACE RECOGNITION OVERLAYS
  if (opts.bbox.checked) {
    drawRedTargetBox(overlayCtx, getFaceBox(lm, srcW, srcH));
  }
  if (opts.mesh.checked) {
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, {
      color: "rgba(239, 68, 68, 0.34)",
      lineWidth: 0.85,
    });
  }
  if (opts.contours.checked) {
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, { color: "#ef4444", lineWidth: 2.0 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, { color: "#ff6b6b", lineWidth: 1.8 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, { color: "#ff6b6b", lineWidth: 1.8 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "#dc2626", lineWidth: 1.8 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: "#ff2d55", lineWidth: 2.0 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: "#ff2d55", lineWidth: 2.0 });
  }
  if (opts.iris.checked) {
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, { color: "#ffffff", lineWidth: 2.0 });
    drawingUtils.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS, { color: "#ffffff", lineWidth: 2.0 });
  }

  const leftEyeIdx = [33, 133, 159, 145, 160, 144, 158, 153];
  const rightEyeIdx = [362, 263, 386, 374, 385, 380, 387, 373];
  const leftBox = getBounds(lm, leftEyeIdx, srcW, srcH, 0.55);
  const rightBox = getBounds(lm, rightEyeIdx, srcW, srcH, 0.55);

  if (opts.roi.checked) {
    overlayCtx.strokeStyle = "#ff2d55";
    overlayCtx.lineWidth = 2.0;
    overlayCtx.strokeRect(leftBox.x, leftBox.y, leftBox.w, leftBox.h);
    overlayCtx.strokeRect(rightBox.x, rightBox.y, rightBox.w, rightBox.h);
  }

  // Biometrics
  const earL = computeEAR(lm, [33, 160, 158, 133, 153, 144], srcW, srcH);
  const earR = computeEAR(lm, [362, 385, 387, 263, 373, 380], srcW, srcH);
  const mar = computeMAR(lm, srcW, srcH);
  const symmetry = computeSymmetry(lm);
  const ipd = lm.length >= 474 ? dist2d(lm[468], lm[473], srcW, srcH) : 0;

  document.getElementById("mSymmetry").textContent = `${symmetry.toFixed(1)}%`;
  document.getElementById("mEar").textContent = `${earL.toFixed(2)} / ${earR.toFixed(2)}`;
  document.getElementById("mMar").textContent = mar.toFixed(2);
  document.getElementById("mIpd").textContent = `${ipd.toFixed(0)}`;

  updateReadinessCoach(ipd, qual.sharpness, qual.brightness);

  // Dual eye loupes
  drawEyeLoupe(sourceEl, srcW, srcH, leftBox, leftLoupe, leftLoupeCtx, lm[468]);
  drawEyeLoupe(sourceEl, srcW, srcH, rightBox, rightLoupe, rightLoupeCtx, lm[473]);
  document.getElementById("loupeInfo").textContent = `RED LOCK • SHARP ${qual.sharpness.toFixed(0)} • IPD ${ipd.toFixed(0)}px`;

  // 3D Head Pose
  const pose = matrixToEulerDeg(result.facialTransformationMatrixes?.[0]?.data);
  document.getElementById("poseYaw").textContent = `${pose.yaw.toFixed(1)}°`;
  document.getElementById("posePitch").textContent = `${pose.pitch.toFixed(1)}°`;
  document.getElementById("poseRoll").textContent = `${pose.roll.toFixed(1)}°`;
  if (opts.poseAxes.checked && lm[1]) drawHeadPoseAxes(overlayCtx, lm[1], pose, srcW, srcH);

  document.getElementById("mGaze").textContent = estimateGaze(lm);

  // 52 Blendshapes
  const cats = result.faceBlendshapes?.[0]?.categories || [];
  const b = {};
  for (const c of cats) b[c.categoryName] = c.score;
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
  else if (avgBlink < 0.35 && blinkArmed) { blinkArmed = false; }
  blinkTimestamps = blinkTimestamps.filter((t) => now - t <= 60000);
  document.getElementById("mBlinks").textContent = `${blinkTimestamps.length} / min`;

  const expr = classifyExpression(b);
  hudExprTag.textContent = `EXPRESSION: ${expr.toUpperCase()}`;
  document.getElementById("mMood").textContent = expr;
  if (expr !== lastExpr) {
    if (expr !== "Neutral" && expr !== "Blink") logEvent("PATTERN", `Expression → ${expr} (Sym ${symmetry.toFixed(0)}%, EAR ${earL.toFixed(2)})`);
    lastExpr = expr;
  }

  lastBiometrics = { symmetry, earL, earR, mar, ipd, sharpness: qual.sharpness, brightness: qual.brightness, expr };

  const matrixDetails = document.querySelector("details.matrix");
  if (matrixDetails && matrixDetails.open && cats.length) {
    const grid = document.getElementById("allBlendshapes");
    grid.innerHTML = [...cats].sort((x, y) => y.score - x.score)
      .map((c) => `<div class="m-item"><span>${c.categoryName}</span><strong>${(c.score * 100).toFixed(0)}%</strong></div>`).join("");
  }

  // Log-scaled sharpness so high-sharpness webcams oscillate cleanly instead of flat-lining at top!
  const sharpNorm = Math.min(1, Math.log10(1 + qual.sharpness) / Math.log10(6000));
  history.push({ smile, blink: avgBlink, jaw: jawOpen, sharp: sharpNorm });
  if (history.length > MAX_HISTORY) history.shift();
  drawTimeline();

  if (opts.autoCap.checked && qual.sharpness >= 300 && ipd >= 120 && now - lastAutoCapTs > 4500) {
    lastAutoCapTs = now;
    const url = captureEyeCropDataUrl("left");
    if (url) { saveSnapshotCard(url, "AUTO EYE"); logEvent("AUTO", `Captured sharp eye (${qual.sharpness.toFixed(0)}).`); }
  }
}

function captureEyeCropDataUrl(side) {
  const c = captureEyeCropCanvas(side);
  return c ? c.toDataURL("image/png") : null;
}

function captureEyeCropCanvas(side) {
  if (!lastResult?.faceLandmarks?.length || !lastSourceEl) return null;
  const lm = lastResult.faceLandmarks[0];
  const srcW = lastSourceEl.videoWidth || lastSourceEl.naturalWidth;
  const srcH = lastSourceEl.videoHeight || lastSourceEl.naturalHeight;
  const indices = side === "left" ? [33, 133, 159, 145, 160, 144, 158, 153] : [362, 263, 386, 374, 385, 380, 387, 373];
  const box = getBounds(lm, indices, srcW, srcH, 0.55);
  const out = document.createElement("canvas");
  out.width = 360; out.height = 200;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, out.width, out.height);
  const sc = Math.min(out.width / box.w, out.height / box.h);
  const dw = box.w * sc, dh = box.h * sc;
  ctx.drawImage(lastSourceEl, box.x, box.y, box.w, box.h, (out.width - dw) / 2, (out.height - dh) / 2, dw, dh);
  return out;
}

// Preprocess an eye canvas into crisp high-contrast binary ready for OCR
function preprocessEyeCanvas(srcCanvas, mirror) {
  const w = srcCanvas.width, h = srcCanvas.height;
  const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
  const ctx = tmp.getContext("2d");
  if (mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
  ctx.drawImage(srcCanvas, 0, 0);
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  // Isolate bright highlight inside center region
  let minL = 255, maxL = 0;
  for (let i = 0; i < d.length; i += 4) {
    const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    if (l < minL) minL = l; if (l > maxL) maxL = l;
  }
  const span = Math.max(1, maxL - minL);
  const cut = minL + span * 0.55;
  for (let i = 0; i < d.length; i += 4) {
    const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    const v = l <= cut ? 0 : 255;
    d[i] = v; d[i + 1] = v; d[i + 2] = v; d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return tmp;
}

async function runDualPassLiveOcr(eyeCanvas, sourceLabel) {
  if (ocrBusy || !eyeCanvas) return;
  ocrBusy = true;
  btnAutoOcr.disabled = true;
  btnBurstStack.disabled = true;
  setLiveOcrPill("busy", "SCANNING...");
  liveOcrMeta.textContent = `Running normal + mirrored OCR on ${sourceLabel}...`;
  const t0 = performance.now();

  try {
    const loadOcr = window.EyeTextBridge?.loadOcrEngine;
    if (!loadOcr) throw new Error("OCR engine bridge unavailable.");
    await loadOcr();

    const normalCanvas = preprocessEyeCanvas(eyeCanvas, false);
    const mirrorCanvas = preprocessEyeCanvas(eyeCanvas, true);
    const optsOcr = {
      tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ",
      tessedit_pageseg_mode: "7",
    };

    const [rNorm, rMir] = await Promise.all([
      window.Tesseract.recognize(normalCanvas, "eng", optsOcr),
      window.Tesseract.recognize(mirrorCanvas, "eng", optsOcr),
    ]);
    const clean = (r) => ({
      text: (r.data.text || "").trim().replace(/\s+/g, " "),
      conf: typeof r.data.confidence === "number" ? r.data.confidence : 0,
    });
    const a = clean(rNorm), b = clean(rMir);
    const best = (a.conf >= b.conf ? { ...a, mode: "normal" } : { ...b, mode: "mirrored" });
    const ms = Math.round(performance.now() - t0);

    if (best.text && best.conf >= 40) {
      liveOcrValue.textContent = best.text;
      setLiveOcrPill("ready", `${best.conf.toFixed(0)}% ${best.mode.toUpperCase()}`);
      liveOcrMeta.textContent = `${sourceLabel} • ${ms} ms • Confidence ${best.conf.toFixed(1)}% (${best.mode})`;
      logEvent("OCR", `Read "${best.text}" (${best.conf.toFixed(0)}%, ${best.mode}) in ${ms}ms.`);
    } else {
      liveOcrValue.textContent = "(no confident text)";
      setLiveOcrPill("", "REJECTED");
      liveOcrMeta.textContent = `${sourceLabel} • ${ms} ms • Move closer or increase screen text contrast.`;
      logEvent("OCR", `No confident text on ${sourceLabel} (max ${best.conf.toFixed(0)}%).`);
    }
  } catch (err) {
    setLiveOcrPill("err", "ERROR");
    liveOcrMeta.textContent = err.message || "OCR failed.";
  } finally {
    ocrBusy = false;
    if (facePresent) { btnAutoOcr.disabled = false; btnBurstStack.disabled = false; }
  }
}

// Multi-frame burst stacker: captures 6 live eye frames and averages pixels to reduce sensor noise!
async function runBurstStackAndOcr() {
  if (!facePresent || ocrBusy) return;
  const frames = [];
  const N = 6;
  setLiveOcrPill("busy", `BURST 0/${N}`);
  logEvent("BURST", `Capturing ${N}-frame corneal noise-reduction stack...`);

  for (let i = 0; i < N; i++) {
    const c = captureEyeCropCanvas("left");
    if (c) frames.push(c.getContext("2d").getImageData(0, 0, c.width, c.height));
    setLiveOcrPill("busy", `BURST ${i + 1}/${N}`);
    await new Promise((r) => setTimeout(r, 85));
  }
  if (!frames.length) return;

  const w = frames[0].width, h = frames[0].height;
  const acc = new Float32Array(frames[0].data.length);
  for (const f of frames) {
    for (let i = 0; i < f.data.length; i++) acc[i] += f.data[i];
  }
  const out = cropCtx.createImageData(w, h);
  for (let i = 0; i < out.data.length; i++) out.data[i] = Math.round(acc[i] / frames.length);

  const stacked = document.createElement("canvas"); stacked.width = w; stacked.height = h;
  stacked.getContext("2d").putImageData(out, 0, 0);
  const url = stacked.toDataURL("image/png");
  saveSnapshotCard(url, `STACK ${N}×`);
  await runDualPassLiveOcr(stacked, `${N}-Frame Stacked Eye`);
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
      const instFps = 1000 / Math.max(1, t0 - lastFrameTs);
      fpsSmooth = fpsSmooth ? 0.85 * fpsSmooth + 0.15 * instFps : instFps;
      document.getElementById("mFps").textContent = fpsSmooth.toFixed(1);
    }
    lastFrameTs = t0;
    processResult(liveVideo, liveVideo.videoWidth, liveVideo.videoHeight, res, dt);
  }
  rafId = requestAnimationFrame(loopVideo);
}

async function startLiveCamera() {
  stopLive();
  staticPreview.style.display = "none";
  liveVideo.style.display = "block";
  viewportEmpty.classList.add("hidden");
  try {
    await ensureLandmarker("VIDEO");
    setStatus("busy", "OPENING CAMERA...");
    currentStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    liveVideo.srcObject = currentStream;
    await liveVideo.play();
    lastVideoTime = -1; lastFrameTs = 0;
    btnStop.disabled = false; btnSwitch.disabled = false; btnStart.disabled = true;
    setStatus("live", "RED LOCK LIVE");
    logEvent("CAM", `Camera active (${liveVideo.videoWidth}×${liveVideo.videoHeight}, ${facingMode}).`);
    rafId = requestAnimationFrame(loopVideo);
  } catch (err) {
    setStatus("err", "CAMERA ERROR");
    viewportEmpty.classList.remove("hidden");
    logEvent("ERROR", err.message || "Could not access camera.");
  }
}

async function handleUploadedMedia(file) {
  stopLive();
  viewportEmpty.classList.add("hidden");
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("video/")) {
    try {
      await ensureLandmarker("VIDEO");
      staticPreview.style.display = "none"; liveVideo.style.display = "block";
      liveVideo.src = url; liveVideo.loop = true; await liveVideo.play();
      btnStop.disabled = false;
      setStatus("live", "VIDEO LOCK LIVE");
      logEvent("FILE", `Tracking video: ${file.name}`);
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
      logEvent("FILE", `Analyzed photo: ${file.name}`);
    };
    staticPreview.src = url;
  } catch (err) { setStatus("err", "IMAGE ERROR"); logEvent("ERROR", err.message); }
}

// Controls
btnStart.onclick = startLiveCamera;
btnStartHero.onclick = startLiveCamera;
btnStop.onclick = () => { stopLive(); logEvent("CAM", "Tracking stopped."); };
btnSwitch.onclick = () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  opts.mirror.checked = facingMode === "user";
  startLiveCamera();
};
btnExpand.onclick = () => {
  isExpanded = !isExpanded;
  cockpitGrid.classList.toggle("expanded", isExpanded);
  viewportFrame.classList.toggle("expanded-mode", isExpanded);
  btnExpand.textContent = isExpanded ? "Exit Expand" : "Expand View";
};
btnAutoOcr.onclick = () => {
  const c = captureEyeCropCanvas("left");
  if (c) { saveSnapshotCard(c.toDataURL("image/png"), "OCR CROP"); runDualPassLiveOcr(c, "Left Eye Crop"); }
};
btnBurstStack.onclick = runBurstStackAndOcr;
btnSendL.onclick = () => { const u = captureEyeCropDataUrl("left"); if (u) { saveSnapshotCard(u, "LEFT EYE"); window.EyeTextBridge?.inspectEyeDataUrl(u, "LEFT EYE"); } };
btnSendR.onclick = () => { const u = captureEyeCropDataUrl("right"); if (u) { saveSnapshotCard(u, "RIGHT EYE"); window.EyeTextBridge?.inspectEyeDataUrl(u, "RIGHT EYE"); } };
btnSnapRecord.onclick = () => { const u = captureEyeCropDataUrl("left"); if (u) { saveSnapshotCard(u, "SNAPSHOT"); logEvent("SNAP", `Saved snapshot (Sym ${lastBiometrics.symmetry.toFixed(0)}%, EAR ${lastBiometrics.earL.toFixed(2)}).`); } };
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
  logEvent("EXPORT", "Downloaded full telemetry JSON.");
};
opts.mirror.onchange = () => viewportStage.classList.toggle("mirrored", opts.mirror.checked && runningMode === "VIDEO");
drawTimeline();
