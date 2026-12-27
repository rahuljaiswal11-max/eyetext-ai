// Pure Eye-Controlled Website Cursor (Face & Corneal Vision Studio)
// Local-only real webcam gaze cursor using the existing 478-landmark pipeline,
// 9-point Thin-Plate-Spline (TPS) calibration, low-confidence freeze, jump guard,
// non-linear acceleration, One-Euro + light EMA smoothing, full-website interactive
// hovering, and optional dwell-click. Zero simulated tracking data.

import {
  ACCURACY_GATE_THRESHOLD_NORM,
  AdaptiveGazeSmoother,
  DwellController,
  GazeCalibrator,
  GazeStateClassifier,
  MIN_TRACK_CONFIDENCE,
  OneEuroFilter2D,
  applyGazeAcceleration,
  clampCursorJump,
  clampPointer,
  findMagneticTarget,
  fuseGazeFeatures,
  getCalibrationTargets,
  rejectVectorOutliers,
  trimmedMedian,
} from "./gaze_control.js?v=11";

const SESSION_CAL_KEY = "eyetext_session_cal_v1";
const POINTER_CIRC = 2 * Math.PI * 22;
const CAL_RING_CIRC = 2 * Math.PI * 24;
const CAL_SETTLE_FRAMES = 8;
const CAL_COLLECT_FRAMES = 18;
const BASELINE_WARMUP = 8;

const FULL_SITE_TARGETS = [
  "a[href]",
  "button:not(:disabled)",
  '[role="tab"]',
  '[role="button"]',
  'input:not([type="hidden"]):not([id="ecConsent"]):not(:disabled)',
  "select:not(:disabled)",
  "summary",
  "label.chip",
  "label.btn",
].join(", ");

const calibrator = new GazeCalibrator();
const fallbackOneEuro = new OneEuroFilter2D({ minCutoff: 1.15, beta: 2.8, deadZone: 0.004 });
const fallbackEma = new AdaptiveGazeSmoother({ minAlpha: 0.34, maxAlpha: 0.88, speedScale: 7.5, deadZone: 0.003 });
const fallbackClassifier = new GazeStateClassifier({ blinkThreshold: 0.38, saccadeVelThreshold: 2.8 });
const dwell = new DwellController({ dwellMs: 1000, cooldownMs: 900, destructiveMultiplier: 1.8, graceMs: 240 });

// Off-main-thread worker
let worker = null;
let workerReady = false;
let workerLatencyMs = 0;

// Runtime state
let consentGiven = false;
let enabled = false;
let paused = false;
let camActive = false;
let trackMode = "hybrid"; // "hybrid" | "iris"
let trackingLostSince = null;
let calibrating = false;
let calTargets = [];
let calTargetSamples = [];
let calIdx = 0;
let calSamplesX = [];
let calSamplesY = [];
let latestSample = null;
let lastPointerNorm = { x: 0.5, y: 0.5 };
let baselineSamples = [];
let baseline = { x: 0.5, y: 0.5, set: false };
let lastGazeState = "FIXATION";
let lastAutoTransition = false;
let accuracyGateOverride = false;
let pendingConfirmAction = null;
let gazeTrail = [];
let lastFrameMs = 0;

const $ = (id) => document.getElementById(id);

function getElements() {
  return {
    consentChk: $("ecConsent"),
    trackModeSel: $("ecTrackMode"),
    autoZoomChk: $("ecAutoZoom"),
    btnStartCam: $("ecBtnStartCam"),
    btnStopCam: $("ecBtnStopCam"),
    btnToggle: $("ecBtnToggle"),
    btnPause: $("ecBtnPause"),
    btnCal9: $("ecBtnCal9"),
    btnResetCal: $("ecBtnResetCal"),
    gateBanner: $("ecGateBanner"),
    gateText: $("ecGateText"),
    btnGateRecal: $("ecBtnGateRecal"),
    btnGateOverride: $("ecBtnGateOverride"),
    step1: $("ecStep1"),
    step2: $("ecStep2"),
    step3: $("ecStep3"),
    camStatusBadge: $("ecCamStatus"),
    statusPill: $("ecStatusPill"),
    calQuality: $("ecCalQuality"),
    calError: $("ecCalError"),
    calModel: $("ecCalModel"),
    trackConf: $("ecTrackConf"),
    ecFps: $("ecFps"),
    ecLatency: $("ecLatency"),
    ecWorkerMs: $("ecWorkerMs"),
    ecDrops: $("ecDrops"),
    ecEyeLock: $("ecEyeLock"),
    ecIpdDist: $("ecIpdDist"),
    ecGazeState: $("ecGazeState"),
    ecGazeCoord: $("ecGazeCoord"),
    notice: $("ecNotice"),
    rngSens: $("ecSens"),
    rngSmooth: $("ecSmooth"),
    rngAccel: $("ecAccel"),
    chkDwell: $("ecDwellEnable"),
    rngDwell: $("ecDwell"),
    valSens: $("ecValSens"),
    valSmooth: $("ecValSmooth"),
    valAccel: $("ecValAccel"),
    valDwell: $("ecValDwell"),
    pointer: $("ecGazePointer"),
    pointerRing: $("ecDwellRingCircle"),
    calOverlay: $("ecCalOverlay"),
    calDotWrap: $("ecCalDotWrap"),
    calDotRing: $("ecCalDotRing"),
    calHud: $("ecCalHud"),
    calPrompt: $("ecCalPrompt"),
    calProgress: $("ecCalProgress"),
    calCancel: $("ecCalCancel"),
    confirmModal: $("ecConfirmModal"),
    confirmText: $("ecConfirmText"),
    confirmYes: $("ecConfirmYes"),
    confirmNo: $("ecConfirmNo"),
    camPreview: $("ecCamPreview"),
    gazeCanvas: $("ecGazeCanvas"),
  };
}

function saveSessionCalibration(profile) {
  try { sessionStorage.setItem(SESSION_CAL_KEY, JSON.stringify(profile)); } catch {}
}
function loadSessionCalibration() {
  try {
    const raw = sessionStorage.getItem(SESSION_CAL_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch { return null; }
}
function clearSessionCalibration() {
  try { sessionStorage.removeItem(SESSION_CAL_KEY); } catch {}
}

function setPill(el, cls, label) {
  if (!el) return;
  el.className = "status-pill" + (cls ? " " + cls : "");
  el.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
}

function showNotice(els, msg) {
  if (els.notice) els.notice.textContent = msg;
}

function clearHoverHighlights() {
  document.querySelectorAll(".ec-hover").forEach((n) => {
    n.classList.remove("ec-hover");
    n.style.removeProperty("--ec-dwell-pct");
  });
}

function hidePointer(els) {
  if (els.pointer) {
    els.pointer.classList.remove("visible", "preview", "snapped");
  }
  if (els.pointerRing) {
    els.pointerRing.style.strokeDasharray = `${POINTER_CIRC}`;
    els.pointerRing.style.strokeDashoffset = `${POINTER_CIRC}`;
  }
  clearHoverHighlights();
}

function resetFilters() {
  fallbackOneEuro.reset();
  fallbackEma.reset();
  fallbackClassifier.reset();
  dwell.reset();
  worker?.postMessage({ type: "resetFilter" });
}

function updateAccuracyGateUI(els) {
  const needsRecal = calibrator.isCalibrated() && !calibrator.gatePassed && !accuracyGateOverride;
  if (els.gateBanner) els.gateBanner.style.display = needsRecal ? "flex" : "none";
  if (needsRecal && els.gateText) {
    els.gateText.textContent =
      `Mean calibration error is ${(calibrator.meanErrorNorm * 100).toFixed(1)}% screen (recommended ≤ ${(ACCURACY_GATE_THRESHOLD_NORM * 100).toFixed(0)}%). Recalibrate with 9-Point TPS or click Use Anyway.`;
  }
}

function syncOnboardingSteps(els) {
  const camLive = Boolean(latestSample && latestSample.facePresent);
  const calReady = calibrator.isCalibrated() && (calibrator.gatePassed || accuracyGateOverride);

  if (els.step1) {
    els.step1.classList.toggle("done", consentGiven);
    els.step1.classList.toggle("active", !consentGiven);
  }
  if (els.step2) {
    els.step2.classList.toggle("done", consentGiven && camLive);
    els.step2.classList.toggle("active", consentGiven && !camLive);
  }
  if (els.step3) {
    els.step3.classList.toggle("done", consentGiven && calReady);
    els.step3.classList.toggle("active", consentGiven && camLive && !calReady);
  }
}

function syncStatusBadge(els) {
  if (calibrating) { setPill(els.statusPill, "busy", "CALIBRATING"); return; }
  if (!consentGiven) { setPill(els.statusPill, "", "CONSENT REQUIRED"); return; }
  if (paused) { setPill(els.statusPill, "busy", "PAUSED"); return; }
  if (calibrator.isCalibrated() && !calibrator.gatePassed && !accuracyGateOverride) {
    setPill(els.statusPill, "busy", "RECALIBRATION REQUIRED");
    return;
  }
  if (enabled) { setPill(els.statusPill, "live", "EYE CURSOR LIVE"); return; }
  setPill(els.statusPill, "ready", "READY");
}

function updateButtons(els) {
  const stopBtn = $("btnStopLive");
  const isCamOn = camActive || Boolean(stopBtn && !stopBtn.disabled);
  if (els.btnStartCam) els.btnStartCam.disabled = isCamOn;
  if (els.btnStopCam) els.btnStopCam.disabled = !isCamOn;
  if (els.btnToggle) {
    els.btnToggle.disabled = !consentGiven;
    els.btnToggle.textContent = enabled ? "Disable Eye Cursor" : "Enable Eye Cursor";
    els.btnToggle.classList.toggle("primary", !enabled);
    els.btnToggle.classList.toggle("danger", enabled);
  }
  if (els.btnPause) {
    els.btnPause.disabled = !enabled;
    els.btnPause.textContent = paused ? "Resume (Space)" : "Pause (Esc)";
  }
  if (els.btnCal9) els.btnCal9.disabled = !consentGiven;
  if (els.btnResetCal) els.btnResetCal.disabled = !calibrator.isCalibrated();
  updateAccuracyGateUI(els);
  syncOnboardingSteps(els);
  syncStatusBadge(els);
}

function pauseCursor(els, reason) {
  paused = true;
  resetFilters();
  hidePointer(els);
  showNotice(els, reason);
  updateButtons(els);
}

function askConfirmation(els, text, onConfirm) {
  pendingConfirmAction = onConfirm;
  if (els.confirmText) els.confirmText.textContent = text;
  els.confirmModal?.classList.add("open");
}

function closeConfirmation(els) {
  pendingConfirmAction = null;
  els.confirmModal?.classList.remove("open");
}

// ===== Live Mirrored Camera Preview with Auto-Zoom & Gaze Vector =====
function drawCamPreview(els, sample) {
  const cvs = els.camPreview;
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  ctx.fillStyle = "#080d14";
  ctx.fillRect(0, 0, w, h);

  if (!sample || !sample.sourceEl || !sample.srcW || !sample.srcH) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Click 'Start Camera' to begin real-time eye tracking", w / 2, h / 2 - 6);
    ctx.font = "500 11px sans-serif";
    ctx.fillStyle = "#64748b";
    ctx.fillText("100% local processing — video frames never leave this browser", w / 2, h / 2 + 14);
    ctx.textAlign = "left";
    return;
  }

  const lm = sample.landmarks;
  const autoZoom = Boolean(els.autoZoomChk?.checked);
  let sx = 0, sy = 0, sw = sample.srcW, sh = sample.srcH;
  const faceWidthPct = sample.faceWidthPct || 0;

  if (lm && lm.length >= 478 && autoZoom) {
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (let i = 0; i < 468; i++) {
      const p = lm[i];
      if (!p) continue;
      if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    }
    const cx = ((minX + maxX) / 2) * sample.srcW;
    const cy = ((minY + maxY) / 2) * sample.srcH;
    const span = Math.max((maxX - minX) * sample.srcW, (maxY - minY) * sample.srcH) * 1.95;
    const aspect = w / h;
    sh = Math.min(sample.srcH, Math.max(120, span));
    sw = Math.min(sample.srcW, sh * aspect);
    sx = Math.max(0, Math.min(sample.srcW - sw, cx - sw / 2));
    sy = Math.max(0, Math.min(sample.srcH - sh, cy - sh / 2));
  }

  const sc = Math.min(w / sw, h / sh);
  const dw = sw * sc, dh = sh * sc;
  const ox = (w - dw) / 2, oy = (h - dh) / 2;

  ctx.save();
  if (sample.mirrored) { ctx.translate(w, 0); ctx.scale(-1, 1); }
  ctx.drawImage(sample.sourceEl, sx, sy, sw, sh, ox, oy, dw, dh);

  if (lm && lm.length >= 478) {
    const toPx = (p) => ({
      x: ox + ((p.x * sample.srcW - sx) / sw) * dw,
      y: oy + ((p.y * sample.srcH - sy) / sh) * dh,
    });
    const strokeCol = lastGazeState === "BLINK" ? "#f59e0b" : (sample.theme?.reticle || "#FF1744");
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1.8;
    [468, 473].forEach((idx) => {
      if (!lm[idx]) return;
      const pt = toPx(lm[idx]);
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pt.x - 13, pt.y); ctx.lineTo(pt.x + 13, pt.y);
      ctx.moveTo(pt.x, pt.y - 13); ctx.lineTo(pt.x, pt.y + 13);
      ctx.stroke();
    });
    if (lm[468] && lm[473]) {
      const l = toPx(lm[468]), r = toPx(lm[473]);
      const mx = (l.x + r.x) / 2, my = (l.y + r.y) / 2;
      const dirX = (lastPointerNorm.x - 0.5) * 2 * (sample.mirrored ? -1 : 1);
      const dirY = (lastPointerNorm.y - 0.5) * 2;
      const ex = mx + dirX * 48, ey = my + dirY * 36;
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(ex, ey, 4.5, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.restore();

  ctx.fillStyle = "rgba(2,6,23,0.72)";
  ctx.fillRect(8, 8, Math.min(w - 16, 360), 22);
  ctx.fillStyle = sample.facePresent ? "#34d399" : "#f87171";
  ctx.font = "700 11px monospace";
  ctx.fillText(
    sample.facePresent
      ? `${trackMode.toUpperCase()} · ${(sample.fps || 0).toFixed(0)} FPS · YAW ${(sample.yawDeg || 0).toFixed(0)}° PITCH ${(sample.pitchDeg || 0).toFixed(0)}° · ${lastGazeState}`
      : "NO FACE DETECTED — ALIGN WITH WEBCAM",
    14,
    22,
  );

  if (sample.facePresent && faceWidthPct > 0 && faceWidthPct < 19) {
    ctx.fillStyle = "rgba(180,83,9,0.92)";
    ctx.fillRect(8, h - 28, Math.min(w - 16, 390), 21);
    ctx.fillStyle = "#fff";
    ctx.font = "700 10.5px sans-serif";
    const zoomNote = autoZoom ? "Auto-Zoom ON" : "Auto-Zoom OFF";
    const transNote = lastAutoTransition ? " → auto-hybrid blend active" : " — Move closer (~50–60 cm) for best accuracy";
    ctx.fillText(`Face far (${zoomNote})${transNote}`, 14, h - 14);
  }
}

// ===== Gaze Coordinate Map & Residual Heatmap (Real Tracking Data Only) =====
function drawGazeVisualizer(els, curX, curY) {
  const cvs = els.gazeCanvas;
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  const dark = document.documentElement.getAttribute("data-theme") === "dark";

  ctx.fillStyle = dark ? "#0b111b" : "#f8fafc";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = dark ? "rgba(148,163,184,0.14)" : "rgba(100,116,139,0.16)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath(); ctx.moveTo((w * i) / 4, 0); ctx.lineTo((w * i) / 4, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke();
  }

  (calibrator.residuals || []).forEach((r) => {
    const tx = r.targetX * w, ty = r.targetY * h;
    const radius = Math.max(18, Math.min(54, r.errorNorm * 260));
    const grad = ctx.createRadialGradient(tx, ty, 2, tx, ty, radius);
    const hot = r.errorNorm > 0.14;
    grad.addColorStop(0, hot ? "rgba(239,68,68,0.34)" : "rgba(16,185,129,0.28)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(tx, ty, radius, 0, Math.PI * 2); ctx.fill();
  });

  (calibrator.residuals || []).forEach((r) => {
    const tx = r.targetX * w, ty = r.targetY * h;
    const px = r.predX * w, py = r.predY * h;
    ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();
    ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(tx, ty, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#10b981";
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
  });

  if (gazeTrail.length > 1) {
    ctx.strokeStyle = "rgba(255,23,68,0.32)";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    gazeTrail.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x * w, pt.y * h);
      else ctx.lineTo(pt.x * w, pt.y * h);
    });
    ctx.stroke();
  }
  gazeTrail.forEach((pt, idx) => {
    const a = ((idx + 1) / gazeTrail.length) * 0.55;
    ctx.fillStyle = `rgba(255, 23, 68, ${a.toFixed(2)})`;
    ctx.beginPath(); ctx.arc(pt.x * w, pt.y * h, 1.8 + (idx / gazeTrail.length) * 3.2, 0, Math.PI * 2); ctx.fill();
  });

  const cx = curX * w, cy = curY * h;
  ctx.strokeStyle = lastGazeState === "SACCADE" ? "#f59e0b" : (dark ? "#38c6f4" : "#0284c7");
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - 15, cy); ctx.lineTo(cx + 15, cy);
  ctx.moveTo(cx, cy - 15); ctx.lineTo(cx, cy + 15);
  ctx.stroke();

  if (consentGiven && !enabled && !paused && !calibrating) {
    const label = "Preview cursor ON full page — click 'Enable Eye Cursor' to interact";
    ctx.font = "600 10.5px sans-serif";
    const tw = Math.min(w - 16, ctx.measureText(label).width + 16);
    ctx.fillStyle = "rgba(15, 23, 42, 0.80)";
    ctx.fillRect(8, 8, tw, 22);
    ctx.fillStyle = "#fde68a";
    ctx.fillText(label, 16, 23, w - 28);
  }
}

// ===== 9-Point Thin-Plate-Spline (TPS) Calibration Lifecycle =====
function applyCalibrationReport(els, report, profile) {
  calibrator.importProfile(profile);
  saveSessionCalibration(profile);
  accuracyGateOverride = false;
  resetFilters();

  if (els.calQuality) els.calQuality.textContent = report.qualityLabel;
  if (els.calError) els.calError.textContent = `${(report.meanErrorNorm * 100).toFixed(1)}% screen`;
  if (els.calModel) els.calModel.textContent = `TPS (${report.sampleCount} pt)`;
  drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);

  if (report.gatePassed) {
    if (consentGiven) {
      enabled = true;
      paused = false;
    }
    showNotice(
      els,
      `9-Point TPS Calibration PASSED (error ${(report.meanErrorNorm * 100).toFixed(1)}%, ${report.outliersRejected || 0} outliers dropped): ${report.qualityLabel}. Eye Cursor is LIVE across the entire website!`,
    );
  } else {
    enabled = false;
    hidePointer(els);
    showNotice(
      els,
      `Calibration error ${(report.meanErrorNorm * 100).toFixed(1)}% exceeds ${(ACCURACY_GATE_THRESHOLD_NORM * 100).toFixed(0)}%. Move closer (~50–60 cm) with even lighting and recalibrate, or click "Use Anyway".`,
    );
  }
  updateButtons(els);
}

function positionCalDot(els, target, collectProgress = 0) {
  if (!els.calDotWrap) return;
  els.calDotWrap.style.left = `${target.x * 100}%`;
  els.calDotWrap.style.top = `${target.y * 100}%`;
  if (els.calHud) {
    if (target.y > 0.62) { els.calHud.style.top = "26px"; els.calHud.style.bottom = "auto"; }
    else { els.calHud.style.top = "auto"; els.calHud.style.bottom = "26px"; }
  }
  if (els.calDotRing) {
    els.calDotRing.style.strokeDasharray = `${CAL_RING_CIRC}`;
    els.calDotRing.style.strokeDashoffset = `${CAL_RING_CIRC * (1 - Math.max(0, Math.min(1, collectProgress)))}`;
  }
  if (els.calPrompt) {
    els.calPrompt.textContent = `Look directly at dot ${calIdx + 1}/${calTargets.length} — hold eyes steady (slight head turn OK).`;
  }
  if (els.calProgress) {
    const overall = ((calIdx + collectProgress) / Math.max(1, calTargets.length)) * 100;
    els.calProgress.textContent = `${Math.round(overall)}% (${calIdx + 1}/${calTargets.length})`;
  }
}

function finishCalibration(els) {
  calibrating = false;
  els.calOverlay?.classList.remove("open");

  if (workerReady && worker) {
    worker.postMessage({ type: "fitCalibration", targetSamples: calTargetSamples, mappingType: "tps" });
    return;
  }

  try {
    calibrator.reset();
    let totalRejected = 0;
    for (const item of calTargetSamples) {
      const cleaned = rejectVectorOutliers(item.xs, item.ys);
      totalRejected += cleaned.rejected;
      calibrator.addSample(trimmedMedian(cleaned.xs), trimmedMedian(cleaned.ys), item.targetX, item.targetY);
    }
    const report = calibrator.fit({ mappingType: "tps" });
    report.outliersRejected = totalRejected;
    applyCalibrationReport(els, report, calibrator.exportProfile());
  } catch (err) {
    showNotice(els, err.message || "Calibration failed — ensure both eyes are clearly visible and retry.");
    updateButtons(els);
  }
}

function startCalibration(els) {
  if (!consentGiven) { showNotice(els, "Step 1: Tick the Consent checkbox first."); return; }
  if (!latestSample || !latestSample.facePresent) {
    showNotice(els, "Step 2: Start Camera and align your face in the preview before calibrating.");
    return;
  }
  calTargets = getCalibrationTargets(9);
  calTargetSamples = [];
  calIdx = 0;
  calSamplesX = [];
  calSamplesY = [];
  calibrating = true;
  paused = true;
  hidePointer(els);
  els.calOverlay?.classList.add("open");
  positionCalDot(els, calTargets[0], 0);
  syncStatusBadge(els);
  showNotice(els, "9-Point TPS calibration started. Press Escape to cancel.");
}

// ===== Full-Website Interactive Gaze Pointer =====
function applyPointerAndInteract(els, normX, normY, now = performance.now()) {
  const clamped = clampPointer(normX * window.innerWidth, normY * window.innerHeight, window.innerWidth, window.innerHeight);

  gazeTrail.push({ x: normX, y: normY });
  if (gazeTrail.length > 40) gazeTrail.shift();
  if (els.ecGazeCoord) els.ecGazeCoord.textContent = `${Math.round(normX * 100)}%, ${Math.round(normY * 100)}%`;

  const el = document.elementFromPoint(clamped.x, clamped.y);
  const rawTarget = el?.closest?.(FULL_SITE_TARGETS);
  let target = rawTarget && !rawTarget.disabled ? rawTarget : null;
  let snapped = false;
  let ptrX = clamped.x;
  let ptrY = clamped.y;

  // Gentle 26px magnetic snap across visible interactive elements on the active page
  if (!target) {
    const scope = els.confirmModal?.classList?.contains("open") ? els.confirmModal : document;
    const candidates = [];
    const rects = [];
    scope.querySelectorAll(FULL_SITE_TARGETS).forEach((node) => {
      if (node.disabled) return;
      const r = node.getBoundingClientRect();
      if (r.width < 12 || r.height < 12 || r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) return;
      candidates.push(node);
      rects.push({
        id: node.id || node.dataset?.tab || node.textContent?.trim()?.slice(0, 28) || "el",
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
      });
    });
    const match = findMagneticTarget(clamped.x, clamped.y, rects, 26);
    if (match) {
      target = candidates[match.index];
      snapped = match.snapped;
      ptrX = clamped.x * 0.45 + match.centerX * 0.55;
      ptrY = clamped.y * 0.45 + match.centerY * 0.55;
    }
  }

  if (els.pointer) {
    els.pointer.classList.remove("preview");
    els.pointer.classList.add("visible");
    els.pointer.classList.toggle("snapped", snapped);
    els.pointer.style.left = `${ptrX}px`;
    els.pointer.style.top = `${ptrY}px`;
  }

  clearHoverHighlights();
  if (target) target.classList.add("ec-hover");

  const dwellEnabled = Boolean(els.chkDwell?.checked);
  const targetId = target ? (target.id || target.dataset?.tab || target.textContent?.trim()?.slice(0, 32) || "el") : null;
  const isProtected = target && ["ecBtnStopCam", "ecBtnResetCal", "ecBtnToggle"].includes(target.id);
  dwell.dwellMs = parseInt(els.rngDwell?.value || "1000", 10);

  const allowDwell = dwellEnabled && lastGazeState !== "BLINK";
  const dState = allowDwell ? dwell.update(targetId, now, { destructive: isProtected }) : { progress: 0, triggered: false };

  if (target && dState.progress > 0) {
    target.style.setProperty("--ec-dwell-pct", `${Math.round(dState.progress * 100)}%`);
  }
  if (els.pointerRing) {
    els.pointerRing.style.strokeDasharray = `${POINTER_CIRC}`;
    els.pointerRing.style.strokeDashoffset = `${POINTER_CIRC * (1 - dState.progress)}`;
  }

  if (dState.triggered && target) {
    if (els.pointer) {
      els.pointer.classList.add("clicked");
      setTimeout(() => els.pointer?.classList.remove("clicked"), 280);
    }
    target.click();
    showNotice(els, `✓ Dwell-clicked: ${target.textContent?.trim()?.slice(0, 40) || target.tagName}`);
  }

  drawGazeVisualizer(els, normX, normY);
}

function updateTelemetryUI(els, sample) {
  if (els.ecFps) els.ecFps.textContent = (sample.fps || 0).toFixed(1);
  if (els.ecLatency) els.ecLatency.textContent = `${(sample.latencyMs || 0).toFixed(0)} ms`;
  if (els.ecWorkerMs) els.ecWorkerMs.textContent = `${workerLatencyMs.toFixed(1)} ms`;
  if (els.ecDrops) els.ecDrops.textContent = String(sample.frameDropCount || 0);
  if (els.trackConf) els.trackConf.textContent = sample.facePresent ? `${Math.round((sample.confidence || 0) * 100)}%` : "0%";
  if (els.ecEyeLock) {
    const l = sample.perEyeLock?.left ? "L:OK" : "L:—";
    const r = sample.perEyeLock?.right ? "R:OK" : "R:—";
    els.ecEyeLock.textContent = `${l} / ${r}`;
  }
  if (els.ecIpdDist) {
    const ipd = sample.ipdPx ? `${sample.ipdPx.toFixed(0)}px` : "—";
    const dist = sample.distanceCm ? `${sample.distanceCm.toFixed(0)}cm` : "—";
    els.ecIpdDist.textContent = `${ipd} · ${dist}`;
  }
  if (els.ecGazeState) {
    els.ecGazeState.textContent = lastGazeState;
    els.ecGazeState.className = `state-chip ${lastGazeState.toLowerCase()}`;
  }
}

function handleProcessedFrame(els, normX, normY, gazeState, autoTrans, sample, now, lowConfidence = false) {
  lastGazeState = gazeState;
  lastAutoTransition = autoTrans;

  updateTelemetryUI(els, sample);
  drawCamPreview(els, sample);
  syncOnboardingSteps(els);

  if (enabled && paused && !calibrating) return;

  const bothEyesLost = sample.facePresent && sample.perEyeLock && !sample.perEyeLock.left && !sample.perEyeLock.right;
  const confTooLow = lowConfidence || bothEyesLost || (sample.facePresent && Number.isFinite(sample.confidence) && sample.confidence < MIN_TRACK_CONFIDENCE);
  if (!confTooLow) lastPointerNorm = { x: normX, y: normY };
  if (els.ecGazeCoord) els.ecGazeCoord.textContent = `${Math.round(lastPointerNorm.x * 100)}%, ${Math.round(lastPointerNorm.y * 100)}%`;

  if (!enabled || !consentGiven || (calibrator.isCalibrated() && !calibrator.gatePassed && !accuracyGateOverride)) {
    if (sample.facePresent) {
      gazeTrail.push({ x: lastPointerNorm.x, y: lastPointerNorm.y });
      if (gazeTrail.length > 28) gazeTrail.shift();
      drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);
      const onEcTab = document.getElementById("tab-eyecontrol")?.classList.contains("active");
      if (consentGiven && !calibrating && !paused && onEcTab && els.pointer && !confTooLow) {
        const clamped = clampPointer(lastPointerNorm.x * window.innerWidth, lastPointerNorm.y * window.innerHeight, window.innerWidth, window.innerHeight);
        els.pointer.classList.add("visible", "preview");
        els.pointer.style.left = `${clamped.x}px`;
        els.pointer.style.top = `${clamped.y}px`;
      } else if (!sample.facePresent || paused || calibrating || !onEcTab) {
        hidePointer(els);
      }
    } else {
      hidePointer(els);
    }
    return;
  }

  if (!sample.facePresent) {
    dwell.reset();
    if (trackingLostSince === null) trackingLostSince = now;
    if (!paused && now - trackingLostSince > 1200) {
      pauseCursor(els, "Auto-paused: face tracking lost. Re-align and press Space or Resume.");
    }
    return;
  }
  trackingLostSince = null;
  if (paused) return;

  if (confTooLow) {
    dwell.reset();
    setPill(els.statusPill, "busy", "LOW CONFIDENCE — HOLD");
    drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);
    return;
  }

  syncStatusBadge(els);
  applyPointerAndInteract(els, lastPointerNorm.x, lastPointerNorm.y, now);
}

function feedGazeTick(els, sample) {
  latestSample = sample;
  const now = performance.now();

  if (enabled && paused && !calibrating) {
    updateTelemetryUI(els, sample);
    drawCamPreview(els, sample);
    return;
  }

  const fused = fuseGazeFeatures(sample, trackMode);

  if (calibrating) {
    drawCamPreview(els, sample);
    if (!sample.facePresent) {
      if (els.calPrompt) els.calPrompt.textContent = "Face lost — look back at the webcam.";
      return;
    }
    if ((sample.avgBlink || 0) > 0.42) {
      if (els.calPrompt) els.calPrompt.textContent = "Blink detected — keep eyes open on the dot...";
      return;
    }
    const target = calTargets[calIdx];
    calSamplesX.push(fused.x);
    calSamplesY.push(fused.y);
    const collected = Math.max(0, calSamplesX.length - CAL_SETTLE_FRAMES);
    positionCalDot(els, target, collected / CAL_COLLECT_FRAMES);

    if (calSamplesX.length >= CAL_SETTLE_FRAMES + CAL_COLLECT_FRAMES) {
      calTargetSamples.push({
        targetX: target.x,
        targetY: target.y,
        xs: calSamplesX.slice(CAL_SETTLE_FRAMES),
        ys: calSamplesY.slice(CAL_SETTLE_FRAMES),
      });
      calSamplesX = [];
      calSamplesY = [];
      calIdx++;
      if (calIdx >= calTargets.length) finishCalibration(els);
      else positionCalDot(els, calTargets[calIdx], 0);
    }
    return;
  }

  const sens = parseFloat(els.rngSens?.value || "1.2");
  const smooth = parseFloat(els.rngSmooth?.value || "0.50");
  const accel = parseFloat(els.rngAccel?.value || "1.15");

  if (workerReady && worker) {
    worker.postMessage({
      type: "process",
      sample: {
        facePresent: sample.facePresent,
        gazeX: sample.gazeX,
        gazeY: sample.gazeY,
        blendGazeX: sample.blendGazeX,
        blendGazeY: sample.blendGazeY,
        yawDeg: sample.yawDeg,
        pitchDeg: sample.pitchDeg,
        rollDeg: sample.rollDeg,
        faceWidthPct: sample.faceWidthPct,
        mirrored: sample.mirrored,
        avgBlink: sample.avgBlink,
        confidence: sample.confidence,
        perEyeLock: sample.perEyeLock,
      },
      mode: trackMode,
      sens,
      smooth,
      accel,
      nowMs: now,
    });
    return;
  }

  // Main-thread fallback (identical 4-stage pipeline)
  const t0 = performance.now();
  const dt = lastFrameMs > 0 ? Math.max(0.008, Math.min(0.15, (now - lastFrameMs) / 1000)) : 1 / 30;
  lastFrameMs = now;
  const bothEyesLost = sample.perEyeLock && !sample.perEyeLock.left && !sample.perEyeLock.right;
  const confLow = Number.isFinite(sample.confidence) && sample.confidence < MIN_TRACK_CONFIDENCE;
  if (!sample.facePresent || bothEyesLost || confLow) {
    workerLatencyMs = Number((performance.now() - t0).toFixed(2));
    handleProcessedFrame(els, lastPointerNorm.x, lastPointerNorm.y, (sample.avgBlink || 0) >= 0.38 ? "BLINK" : "FIXATION", fused.autoTransitioned, sample, now, true);
    return;
  }
  const isBlink = (sample.avgBlink || 0) >= 0.38;
  if (!baseline.set && !isBlink) {
    baselineSamples.push({ x: fused.x, y: fused.y });
    const sumX = baselineSamples.reduce((a, p) => a + p.x, 0);
    const sumY = baselineSamples.reduce((a, p) => a + p.y, 0);
    baseline = {
      x: sumX / baselineSamples.length,
      y: sumY / baselineSamples.length,
      set: baselineSamples.length >= BASELINE_WARMUP,
    };
  }
  const rawPred = calibrator.predict(fused.x, fused.y, sens, {
    baselineX: baseline.x,
    baselineY: baseline.y,
    uncalibratedGain: trackMode === "iris" ? 3.6 : 2.4,
  });
  let smoothed = lastPointerNorm;
  if (!isBlink) {
    const curved = {
      x: applyGazeAcceleration(rawPred.x, 0.5, accel),
      y: applyGazeAcceleration(rawPred.y, 0.5, accel),
    };
    const guarded = clampCursorJump(fallbackOneEuro._last, curved, 0.22);
    const euro = fallbackOneEuro.update(guarded.x, guarded.y, dt, smooth);
    smoothed = fallbackEma.update(euro.x, euro.y, smooth * 0.55);
  }
  const cls = fallbackClassifier.classify(smoothed.x, smoothed.y, sample.avgBlink || 0, now);
  workerLatencyMs = Number((performance.now() - t0).toFixed(2));
  handleProcessedFrame(els, smoothed.x, smoothed.y, cls.state, fused.autoTransitioned, sample, now, false);
}

function initWorker(els) {
  if (typeof Worker === "undefined") return;
  try {
    worker = new Worker("./gaze_worker.js?v=11", { type: "module" });
    worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.workerMs !== undefined) workerLatencyMs = msg.workerMs;
      if (msg.type === "processed" && latestSample) {
        if (!msg.facePresent) {
          handleProcessedFrame(els, lastPointerNorm.x, lastPointerNorm.y, "BLINK", false, latestSample, performance.now(), true);
          return;
        }
        handleProcessedFrame(
          els,
          msg.smoothed.x,
          msg.smoothed.y,
          msg.gazeState,
          msg.fused.autoTransitioned,
          latestSample,
          performance.now(),
          Boolean(msg.lowConfidence),
        );
      } else if (msg.type === "calibrationFit") {
        applyCalibrationReport(els, msg.report, msg.profile);
      } else if (msg.type === "profileImported") {
        calibrator.importProfile(msg.profile);
        updateButtons(els);
      } else if (msg.type === "error") {
        showNotice(els, `Gaze engine warning: ${msg.message}`);
      }
    };
    worker.onerror = () => {
      workerReady = false;
      worker = null;
    };
    workerReady = true;
  } catch {
    workerReady = false;
  }
}

function initEyeControlUI() {
  const els = getElements();
  if (!els.btnToggle) return;

  initWorker(els);
  drawCamPreview(els, null);
  drawGazeVisualizer(els, 0.5, 0.5);

  // Restore calibration saved during this active browser session
  const savedProfile = loadSessionCalibration();
  if (savedProfile) {
    try {
      calibrator.importProfile(savedProfile);
      worker?.postMessage({ type: "importProfile", profile: savedProfile });
      if (els.calQuality) els.calQuality.textContent = calibrator.qualityLabel;
      if (els.calError) els.calError.textContent = `${(calibrator.meanErrorNorm * 100).toFixed(1)}% screen`;
      if (els.calModel) els.calModel.textContent = `TPS (${savedProfile.sampleCount || 9} pt)`;
      drawGazeVisualizer(els, 0.5, 0.5);
    } catch {}
  }

  // Clickable setup pills
  els.step1?.addEventListener("click", () => {
    if (els.consentChk && !els.consentChk.checked) {
      els.consentChk.checked = true;
      els.consentChk.dispatchEvent(new Event("change"));
    }
  });
  els.step2?.addEventListener("click", () => { if (!els.btnStartCam?.disabled) els.btnStartCam?.click(); });
  els.step3?.addEventListener("click", () => startCalibration(els));

  // Accuracy gate actions
  els.btnGateRecal?.addEventListener("click", () => startCalibration(els));
  els.btnGateOverride?.addEventListener("click", () => {
    accuracyGateOverride = true;
    enabled = consentGiven;
    paused = false;
    resetFilters();
    showNotice(els, "Accuracy gate overridden for this session. Recalibrate anytime for better precision.");
    updateButtons(els);
  });

  // Consent checkbox
  els.consentChk?.addEventListener("change", () => {
    consentGiven = Boolean(els.consentChk.checked);
    if (!consentGiven) {
      enabled = false;
      calibrating = false;
      els.calOverlay?.classList.remove("open");
      hidePointer(els);
      showNotice(els, "Eye Control disabled. Camera data is never stored.");
    } else {
      showNotice(els, "Consent confirmed. Click 'Start Camera', then run 9-Point Calibration (or Enable Eye Cursor).");
    }
    updateButtons(els);
  });

  // Mode selector (real webcam modes only)
  els.trackModeSel?.addEventListener("change", () => {
    trackMode = els.trackModeSel.value === "iris" ? "iris" : "hybrid";
    resetFilters();
    drawCamPreview(els, latestSample);
    showNotice(els, trackMode === "hybrid" ? "Hybrid (Head + Iris) mode active." : "Iris Only mode active (auto-hybrid guard when far).");
  });
  els.autoZoomChk?.addEventListener("change", () => drawCamPreview(els, latestSample));

  // Start / Stop Camera
  els.btnStartCam?.addEventListener("click", () => {
    $("btnStartLive")?.click();
    showNotice(els, "Starting local webcam and 478-point eye tracker...");
  });
  els.btnStopCam?.addEventListener("click", () => {
    $("btnStopLive")?.click();
    camActive = false;
    hidePointer(els);
    resetFilters();
    if (enabled) paused = true;
    showNotice(els, "Camera stopped — webcam resources released.");
    updateButtons(els);
  });

  // Enable / Disable Eye Cursor
  els.btnToggle.addEventListener("click", () => {
    if (!consentGiven) return;
    enabled = !enabled;
    paused = false;
    trackingLostSince = null;
    resetFilters();
    if (!enabled) {
      hidePointer(els);
      showNotice(els, "Eye Cursor turned off.");
    } else {
      showNotice(
        els,
        calibrator.isCalibrated()
          ? "Eye Cursor is LIVE across the entire website. Press Escape to pause."
          : "Eye Cursor is LIVE (uncalibrated). Run 9-Point Calibration for best accuracy.",
      );
    }
    updateButtons(els);
  });

  // Pause / Resume
  els.btnPause?.addEventListener("click", () => {
    if (!enabled) return;
    if (paused) {
      paused = false;
      trackingLostSince = null;
      resetFilters();
      showNotice(els, "Eye Cursor resumed.");
    } else {
      pauseCursor(els, "Eye Cursor paused.");
    }
    updateButtons(els);
  });

  // Calibration
  els.btnCal9?.addEventListener("click", () => startCalibration(els));
  els.calCancel?.addEventListener("click", () => {
    calibrating = false;
    els.calOverlay?.classList.remove("open");
    showNotice(els, "Calibration canceled.");
    syncStatusBadge(els);
  });
  els.btnResetCal?.addEventListener("click", () => {
    askConfirmation(els, "Reset active session calibration?", () => {
      calibrator.reset();
      clearSessionCalibration();
      worker?.postMessage({ type: "resetCalibration" });
      baselineSamples = [];
      baseline = { x: 0.5, y: 0.5, set: false };
      accuracyGateOverride = false;
      gazeTrail = [];
      resetFilters();
      if (els.calQuality) els.calQuality.textContent = "Uncalibrated";
      if (els.calError) els.calError.textContent = "—";
      if (els.calModel) els.calModel.textContent = "9-pt TPS";
      drawGazeVisualizer(els, 0.5, 0.5);
      showNotice(els, "Session calibration reset.");
      updateButtons(els);
    });
  });

  // Sliders
  const syncSliders = () => {
    if (els.valSens && els.rngSens) els.valSens.textContent = `${parseFloat(els.rngSens.value).toFixed(1)}×`;
    if (els.valSmooth && els.rngSmooth) els.valSmooth.textContent = parseFloat(els.rngSmooth.value).toFixed(2);
    if (els.valAccel && els.rngAccel) els.valAccel.textContent = parseFloat(els.rngAccel.value).toFixed(2);
    if (els.valDwell && els.rngDwell) els.valDwell.textContent = `${els.rngDwell.value} ms`;
  };
  els.rngSens?.addEventListener("input", syncSliders);
  els.rngSmooth?.addEventListener("input", syncSliders);
  els.rngAccel?.addEventListener("input", syncSliders);
  els.rngDwell?.addEventListener("input", syncSliders);
  els.chkDwell?.addEventListener("change", () => { dwell.reset(); });
  syncSliders();

  // Confirmation modal
  els.confirmYes?.addEventListener("click", () => {
    const fn = pendingConfirmAction; closeConfirmation(els); fn?.();
  });
  els.confirmNo?.addEventListener("click", () => closeConfirmation(els));

  // Keyboard safety shortcuts
  document.addEventListener("keydown", (e) => {
    const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (e.key === "Escape") {
      if (els.confirmModal?.classList.contains("open")) { closeConfirmation(els); return; }
      if (calibrating) {
        calibrating = false; els.calOverlay?.classList.remove("open");
        showNotice(els, "Calibration canceled via Escape."); syncStatusBadge(els); return;
      }
      if (enabled && !paused) pauseCursor(els, "Emergency pause triggered via Escape.");
    } else if (e.code === "Space" && !inInput && enabled && paused && !calibrating) {
      e.preventDefault();
      paused = false;
      trackingLostSince = null;
      resetFilters();
      showNotice(els, "Eye Cursor resumed via Space.");
      updateButtons(els);
    }
  });

  // Bridge to existing 478-point tracker.js stream
  window.EyeTextGazeStream = {
    onTick(sample) { feedGazeTick(els, sample); },
    onStatus(state, label) {
      if (els.camStatusBadge) setPill(els.camStatusBadge, state, `CAM: ${label}`);
      camActive = state === "live" || state === "busy";
      if (state === "" && label === "IDLE") {
        camActive = false;
        trackingLostSince = null;
        hidePointer(els);
        if (enabled && !paused) pauseCursor(els, "Camera stopped — cursor paused.");
      }
      if (state === "err") {
        camActive = false;
        hidePointer(els);
        showNotice(els, `Camera error: ${label}. Check webcam permissions and retry.`);
      }
      updateButtons(els);
    },
  };

  updateButtons(els);
}

initEyeControlUI();
