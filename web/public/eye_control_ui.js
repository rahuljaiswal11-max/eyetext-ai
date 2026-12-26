// Consent-Based Browser-Only Eye-Controlled Computer Assistant MVP (Upgraded)
// Fixes: Hybrid Iris+Head gaze fusion, Z-score standardized calibration, blink freeze,
// visible non-overlapping calibration targets with live fill ring, Space/Esc shortcuts,
// live mini camera preview, live gaze trajectory/error map, and Mouse Test mode.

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
} from "./gaze_control.js?v=5";
import { renderEcSparkline } from "./charts.js?v=5";

const calibrator = new GazeCalibrator();
const smoother = new AdaptiveGazeSmoother();
const dwell = new DwellController({ dwellMs: 1000, cooldownMs: 850 });
const blinkGuard = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1100 });

// Runtime state
let consentGiven = false;
let enabled = false;
let paused = false;
let trackMode = "hybrid"; // "hybrid" | "iris" | "mouse"
let trackingLostSince = null;
let calibrating = false;
let calTargets = [];
let calIdx = 0;
let calSamplesX = [];
let calSamplesY = [];
let latestSample = null;
let lastPointerNorm = { x: 0.5, y: 0.5 };
let baseline = { x: 0.5, y: 0.5, set: false };
let lastScrollTs = 0;
let pendingConfirmAction = null;
let hitCount = 0;
let gazeTrail = [];
let confHistory = [];
let lastSparkDraw = 0;
let mouseTestListener = null;

const CAL_SETTLE_FRAMES = 6;
const CAL_COLLECT_FRAMES = 18;
const CAL_RING_CIRC = 2 * Math.PI * 24;
const POINTER_CIRC = 2 * Math.PI * 22;

const $ = (id) => document.getElementById(id);

function getElements() {
  return {
    consentChk: $("ecConsent"),
    trackModeSel: $("ecTrackMode"),
    autoZoomChk: $("ecAutoZoom"),
    btnToggle: $("ecBtnToggle"),
    btnPause: $("ecBtnPause"),
    btnRecenter: $("ecBtnRecenter"),
    btnCal5: $("ecBtnCal5"),
    btnCal9: $("ecBtnCal9"),
    btnResetCal: $("ecBtnResetCal"),
    chkBlink: $("ecBlinkClick"),
    chkScrollZones: $("ecScrollZones"),
    rngSens: $("ecSens"),
    rngSmooth: $("ecSmooth"),
    rngDwell: $("ecDwell"),
    valSens: $("ecValSens"),
    valSmooth: $("ecValSmooth"),
    valDwell: $("ecValDwell"),
    statusPill: $("ecStatusPill"),
    camStatusBadge: $("ecCamStatus"),
    step1: $("ecStep1"),
    step2: $("ecStep2"),
    step3: $("ecStep3"),
    calQuality: $("ecCalQuality"),
    calError: $("ecCalError"),
    trackConf: $("ecTrackConf"),
    ecFps: $("ecFps"),
    ecLatency: $("ecLatency"),
    ecHits: $("ecHits"),
    ecGazeCoord: $("ecGazeCoord"),
    notice: $("ecNotice"),
    textOut: $("ecTextOut"),
    keyboard: $("ecKeyboard"),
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
    btnSpeak: $("ecBtnSpeak"),
    btnClearText: $("ecBtnClearText"),
    btnScrollUp: $("ecBtnScrollUp"),
    btnScrollDown: $("ecBtnScrollDown"),
    btnStartCamFromEc: $("ecBtnStartCam"),
    camPreview: $("ecCamPreview"),
    gazeCanvas: $("ecGazeCanvas"),
    sparkEl: $("ecSparkEchart"),
  };
}

function setPill(el, cls, label) {
  if (!el) return;
  el.className = "status-pill" + (cls ? " " + cls : "");
  el.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
}

function showNotice(els, msg) {
  if (els.notice) els.notice.textContent = msg;
}

function hidePointer(els) {
  if (els.pointer) els.pointer.classList.remove("visible");
  document.querySelectorAll(".ec-hover").forEach((n) => n.classList.remove("ec-hover"));
}

function syncOnboardingSteps(els) {
  const camLive = Boolean(latestSample && latestSample.facePresent);
  const calReady = calibrator.isCalibrated() || trackMode === "mouse";

  if (els.step1) {
    els.step1.classList.toggle("done", consentGiven || trackMode === "mouse");
    els.step1.classList.toggle("active", !consentGiven && trackMode !== "mouse");
  }
  if (els.step2) {
    els.step2.classList.toggle("done", camLive || trackMode === "mouse");
    els.step2.classList.toggle("active", consentGiven && !camLive && trackMode !== "mouse");
  }
  if (els.step3) {
    els.step3.classList.toggle("done", calReady);
    els.step3.classList.toggle("active", consentGiven && camLive && !calReady && trackMode !== "mouse");
  }
}

function updateButtons(els) {
  const ready = consentGiven || trackMode === "mouse";
  if (els.btnToggle) {
    els.btnToggle.disabled = !ready;
    els.btnToggle.textContent = enabled ? "Disable Eye Control" : "Enable Eye Control";
    els.btnToggle.classList.toggle("primary", !enabled);
    els.btnToggle.classList.toggle("danger", enabled);
  }
  if (els.btnPause) {
    els.btnPause.disabled = !enabled;
    els.btnPause.textContent = paused ? "Resume (Space)" : "Pause (Esc)";
  }
  if (els.btnRecenter) els.btnRecenter.disabled = !latestSample?.facePresent || trackMode === "mouse";
  if (els.btnCal5) els.btnCal5.disabled = !consentGiven || trackMode === "mouse";
  if (els.btnCal9) els.btnCal9.disabled = !consentGiven || trackMode === "mouse";
  if (els.btnResetCal) els.btnResetCal.disabled = !calibrator.isCalibrated();
  syncOnboardingSteps(els);
}

function pauseAssistant(els, reason) {
  paused = true;
  dwell.reset();
  blinkGuard.reset();
  hidePointer(els);
  setPill(els.statusPill, "busy", "PAUSED");
  showNotice(els, reason);
  updateButtons(els);
}

function askConfirmation(els, message, onConfirm) {
  pendingConfirmAction = onConfirm;
  if (els.confirmText) els.confirmText.textContent = message;
  if (els.confirmModal) {
    els.confirmModal.classList.add("open");
    els.confirmYes?.focus();
  }
}

function closeConfirmation(els) {
  pendingConfirmAction = null;
  els.confirmModal?.classList.remove("open");
}

function buildKeyboard(els) {
  if (!els.keyboard || els.keyboard.children.length > 0) return;
  const rows = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", ".", "?"],
    ["SPACE", "BACK", "CLEAR"],
  ];

  rows.forEach((row) => {
    const rowEl = document.createElement("div");
    rowEl.className = "ec-kb-row";
    row.forEach((key) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ec-key" + (key.length > 1 ? " wide" : "");
      btn.dataset.ecTarget = `key-${key}`;
      btn.setAttribute("aria-label", key === "BACK" ? "Backspace" : key);
      btn.textContent = key === "SPACE" ? "Space" : key === "BACK" ? "⌫ Back" : key === "CLEAR" ? "Clear" : key;
      btn.addEventListener("click", () => handleKey(els, key));
      rowEl.appendChild(btn);
    });
    els.keyboard.appendChild(rowEl);
  });
}

function handleKey(els, key) {
  if (!els.textOut) return;
  if (key === "SPACE") els.textOut.value += " ";
  else if (key === "BACK") els.textOut.value = els.textOut.value.slice(0, -1);
  else if (key === "CLEAR") {
    askConfirmation(els, "Clear all text typed in the Eye Control message box?", () => {
      els.textOut.value = "";
      showNotice(els, "Message box cleared.");
    });
    return;
  } else {
    els.textOut.value += key;
  }
}

/** Render live mirrored camera preview (with Auto-Zoom Face Crop, iris crosshairs & gaze vector arrow) */
function drawCamPreview(els, sample) {
  const cvs = els.camPreview;
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  ctx.fillStyle = "#080d14";
  ctx.fillRect(0, 0, w, h);

  if (!sample || !sample.sourceEl || !sample.srcW || !sample.srcH) {
    ctx.strokeStyle = "rgba(56,198,244,0.22)";
    ctx.setLineDash([6, 6]);
    ctx.strokeRect(12, 12, w - 24, h - 24);
    ctx.setLineDash([]);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(trackMode === "mouse" ? "MOUSE TEST MODE ACTIVE" : "NO LIVE CAMERA FEED", w / 2, h / 2 - 6);
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#64748b";
    ctx.fillText(
      trackMode === "mouse" ? "Move your mouse to test dwell-click, keyboard & heatmap" : "Step 1: Tick Consent → Step 2: Click Start Camera",
      w / 2,
      h / 2 + 14,
    );
    ctx.textAlign = "left";
    return;
  }

  const lm = sample.landmarks;
  const autoZoom = Boolean(els.autoZoomChk?.checked);
  let sx = 0, sy = 0, sw = sample.srcW, sh = sample.srcH;
  let faceWidthPct = 0;

  if (lm && lm.length >= 478) {
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (let i = 0; i < 468; i++) {
      const p = lm[i];
      if (!p) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    faceWidthPct = (maxX - minX) * 100;
    if (autoZoom) {
      const cx = ((minX + maxX) / 2) * sample.srcW;
      const cy = ((minY + maxY) / 2) * sample.srcH;
      const faceSpan = Math.max((maxX - minX) * sample.srcW, (maxY - minY) * sample.srcH) * 1.95;
      const targetAspect = w / h;
      sh = Math.min(sample.srcH, Math.max(120, faceSpan));
      sw = Math.min(sample.srcW, sh * targetAspect);
      if (sw < faceSpan) {
        sw = Math.min(sample.srcW, faceSpan);
        sh = Math.min(sample.srcH, sw / targetAspect);
      }
      sx = Math.max(0, Math.min(sample.srcW - sw, cx - sw / 2));
      sy = Math.max(0, Math.min(sample.srcH - sh, cy - sh / 2));
    }
  }

  const sc = Math.min(w / sw, h / sh);
  const dw = sw * sc, dh = sh * sc;
  const ox = (w - dw) / 2, oy = (h - dh) / 2;

  ctx.save();
  if (sample.mirrored) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(sample.sourceEl, sx, sy, sw, sh, ox, oy, dw, dh);

  if (lm && lm.length >= 478) {
    const toPx = (p) => ({
      x: ox + ((p.x * sample.srcW - sx) / sw) * dw,
      y: oy + ((p.y * sample.srcH - sy) / sh) * dh,
    });
    const strokeCol = sample.theme?.reticle || "#FF1744";
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1.8;

    // Dual iris reticles
    [468, 473].forEach((idx) => {
      if (!lm[idx]) return;
      const pt = toPx(lm[idx]);
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pt.x - 13, pt.y); ctx.lineTo(pt.x + 13, pt.y);
      ctx.moveTo(pt.x, pt.y - 13); ctx.lineTo(pt.x, pt.y + 13);
      ctx.stroke();
    });

    // Live Gaze Vector Arrow (between eyes pointing toward estimated gaze direction)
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

  // Top HUD bar (Mode, FPS, Head Yaw/Pitch)
  ctx.fillStyle = "rgba(7,11,17,0.78)";
  ctx.fillRect(8, 8, Math.min(w - 16, 305), 22);
  ctx.fillStyle = sample.facePresent ? "#34d399" : "#f59e0b";
  ctx.font = "700 10.5px ui-monospace, monospace";
  ctx.fillText(
    sample.facePresent
      ? `LOCKED · ${trackMode.toUpperCase()} · ${sample.fps.toFixed(0)} FPS · YAW ${(sample.yawDeg || 0).toFixed(0)}° PITCH ${(sample.pitchDeg || 0).toFixed(0)}°`
      : "SEARCHING FOR FACE...",
    14,
    22,
  );

  // Distance coaching badge when user sits far away (accurately reflects Auto-Zoom state)
  if (sample.facePresent && faceWidthPct > 0 && faceWidthPct < 19) {
    ctx.fillStyle = "rgba(180,83,9,0.90)";
    ctx.fillRect(8, h - 28, Math.min(w - 16, 390), 21);
    ctx.fillStyle = "#fff";
    ctx.font = "700 10.5px sans-serif";
    const zoomNote = autoZoom ? "Auto-Zoom ON" : "Auto-Zoom OFF (tick Auto-Zoom above)";
    ctx.fillText(
      trackMode === "iris"
        ? `Face far (${zoomNote}) — switch to Hybrid mode!`
        : `Face far (${zoomNote}) — Hybrid tracks head+eyes smoothly`,
      14,
      h - 14,
    );
  }
}

/** Render live 2D Gaze Coordinate Map + Calibration Error Vectors + Heatmap Trail */
function drawGazeVisualizer(els, curX, curY) {
  const cvs = els.gazeCanvas;
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  const dark = document.documentElement.getAttribute("data-theme") === "dark";

  ctx.fillStyle = dark ? "#0a0f16" : "#f8fafc";
  ctx.fillRect(0, 0, w, h);

  // Screen quadrant grid
  ctx.strokeStyle = dark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.10)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath(); ctx.moveTo((w * i) / 4, 0); ctx.lineTo((w * i) / 4, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke();
  }
  // Safe edge scroll zones indicator
  if (els.chkScrollZones?.checked) {
    ctx.fillStyle = "rgba(2,132,199,0.10)";
    ctx.fillRect(0, 0, w, h * 0.09);
    ctx.fillRect(0, h * 0.91, w, h * 0.09);
  }

  // Plot calibration targets vs fitted predictions (error vectors)
  calibrator.pointDiagnostics.forEach((pt) => {
    const tx = pt.targetX * w, ty = pt.targetY * h;
    const px = pt.predX * w, py = pt.predY * h;
    ctx.strokeStyle = "rgba(245,158,11,0.75)";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();

    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(tx, ty, 6, 0, Math.PI * 2); ctx.stroke();

    ctx.fillStyle = "#10b981";
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
  });

  // Plot rolling gaze trail (heatmap fade)
  gazeTrail.forEach((pt, idx) => {
    const alpha = ((idx + 1) / gazeTrail.length) * 0.65;
    ctx.fillStyle = `rgba(255, 23, 68, ${alpha.toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(pt.x * w, pt.y * h, 2 + (idx / gazeTrail.length) * 4, 0, Math.PI * 2);
    ctx.fill();
  });

  // Current live crosshair
  const cx = curX * w, cy = curY * h;
  ctx.strokeStyle = dark ? "#38c6f4" : "#0284c7";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - 15, cy); ctx.lineTo(cx + 15, cy);
  ctx.moveTo(cx, cy - 15); ctx.lineTo(cx, cy + 15);
  ctx.stroke();

  // Legend caption
  ctx.fillStyle = dark ? "#94a3b8" : "#475569";
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillText("○ Target   ● Fit   ┼ Live Gaze   ■ Error Vector", 8, h - 8);
}

function positionCalDot(els, target, collectProgress = 0) {
  if (!els.calDotWrap) return;
  els.calDotWrap.style.left = `${target.x * 100}%`;
  els.calDotWrap.style.top = `${target.y * 100}%`;

  // NEVER let the instruction HUD cover the current calibration dot!
  if (els.calHud) {
    if (target.y > 0.62) {
      els.calHud.style.top = "26px";
      els.calHud.style.bottom = "auto";
    } else {
      els.calHud.style.top = "auto";
      els.calHud.style.bottom = "26px";
    }
  }

  if (els.calDotRing) {
    els.calDotRing.style.strokeDasharray = `${CAL_RING_CIRC}`;
    els.calDotRing.style.strokeDashoffset = `${CAL_RING_CIRC * (1 - Math.max(0, Math.min(1, collectProgress)))}`;
  }
  if (els.calPrompt) {
    els.calPrompt.textContent = `Look at the glowing red dot (${calIdx + 1}/${calTargets.length}) — follow smoothly with eyes & slight head turn.`;
  }
  if (els.calProgress) {
    const overall = ((calIdx + collectProgress) / Math.max(1, calTargets.length)) * 100;
    els.calProgress.textContent = `${Math.round(overall)}% (${calIdx + 1}/${calTargets.length})`;
  }
}

function finishCalibration(els) {
  calibrating = false;
  els.calOverlay?.classList.remove("open");
  try {
    const res = calibrator.fit();
    if (els.calQuality) els.calQuality.textContent = res.qualityLabel;
    if (els.calError) els.calError.textContent = `${(res.meanErrorNorm * 100).toFixed(1)}% screen`;
    drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);

    // Automatically activate Eye Control right after successful calibration so
    // the user immediately sees the live gaze pointer (Escape pauses anytime).
    if (consentGiven) {
      enabled = true;
      paused = false;
      smoother.reset();
      dwell.reset();
      setPill(els.statusPill, "live", "ACTIVE");
    }

    if (res.spreadWarning) {
      showNotice(els, `Calibration finished (${res.qualityLabel}), but low gaze span detected! Switch to Hybrid mode and actually follow each dot while recalibrating.`);
    } else {
      showNotice(els, `Calibration complete (${res.sampleCount} pts, error ${(res.meanErrorNorm * 100).toFixed(1)}%): ${res.qualityLabel}. Eye Control is now ACTIVE — press Escape anytime to pause.`);
    }
  } catch (err) {
    showNotice(els, err.message || "Calibration failed — keep your face visible and retry.");
  }
  updateButtons(els);
}

function startCalibration(els, points) {
  if (!consentGiven) {
    showNotice(els, "Please check the Eye Control consent box first.");
    return;
  }
  if (trackMode === "mouse") {
    showNotice(els, "Calibration isn't needed in Mouse Test Mode — switch to Hybrid or Iris Only with camera.");
    return;
  }
  if (!latestSample || !latestSample.facePresent) {
    showNotice(els, "Click 'Start Camera' first and make sure your face appears in the Live Preview box above.");
    return;
  }
  calibrator.reset();
  calTargets = getCalibrationTargets(points);
  calIdx = 0;
  calSamplesX = [];
  calSamplesY = [];
  calibrating = true;
  paused = true;
  hidePointer(els);
  els.calOverlay?.classList.add("open");
  positionCalDot(els, calTargets[0], 0);
  showNotice(els, `${points}-point calibration started (${trackMode.toUpperCase()} mode). Press Escape anytime to cancel.`);
}

function applyPointerAndInteract(els, normX, normY, avgBlink = 0, now = performance.now()) {
  const clamped = clampPointer(
    normX * window.innerWidth,
    normY * window.innerHeight,
    window.innerWidth,
    window.innerHeight,
  );

  // Rolling trail & coord telemetry
  gazeTrail.push({ x: normX, y: normY });
  if (gazeTrail.length > 36) gazeTrail.shift();
  if (els.ecGazeCoord) els.ecGazeCoord.textContent = `${Math.round(normX * 100)}%, ${Math.round(normY * 100)}%`;

  // Move pointer reticle
  if (els.pointer) {
    els.pointer.classList.add("visible");
    els.pointer.style.left = `${clamped.x}px`;
    els.pointer.style.top = `${clamped.y}px`;
  }

  // Throttled hands-free edge scrolling (gentle 18px every 70ms max)
  if (els.chkScrollZones?.checked && now - lastScrollTs > 70) {
    const zone = detectScrollZone(normY, 0.09);
    if (zone === "up") { window.scrollBy({ top: -22, behavior: "instant" }); lastScrollTs = now; }
    else if (zone === "down") { window.scrollBy({ top: 22, behavior: "instant" }); lastScrollTs = now; }
  }

  // Hit-test gaze-interactive controls inside the web app
  const el = document.elementFromPoint(clamped.x, clamped.y);
  const target = el?.closest?.("[data-ec-target], button.ec-action, .ec-key, .ec-target-pad");
  const targetId = target ? (target.dataset.ecTarget || target.id || target.textContent) : null;

  document.querySelectorAll(".ec-hover").forEach((n) => n.classList.remove("ec-hover"));
  if (target) target.classList.add("ec-hover");

  // Dwell-to-click
  dwell.dwellMs = parseInt(els.rngDwell?.value || "1100", 10);
  const dState = dwell.update(targetId, now);
  if (els.pointerRing) {
    els.pointerRing.style.strokeDasharray = `${POINTER_CIRC}`;
    els.pointerRing.style.strokeDashoffset = `${POINTER_CIRC * (1 - dState.progress)}`;
  }
  if (dState.triggered && target) {
    target.click();
    showNotice(els, `Dwell-clicked: ${target.textContent?.trim() || "target"}`);
  }

  // Optional blink-to-click (strict sustained-blink guard)
  if (els.chkBlink?.checked && trackMode !== "mouse") {
    const bState = blinkGuard.update(avgBlink, now);
    if (bState.triggered && target) {
      target.click();
      showNotice(els, `Blink-clicked (${bState.durationMs.toFixed(0)} ms): ${target.textContent?.trim() || "target"}`);
    }
  }

  drawGazeVisualizer(els, normX, normY);
}

function feedGazeTick(els, sample) {
  latestSample = sample;
  if (els.ecFps) els.ecFps.textContent = sample.fps.toFixed(1);
  if (els.ecLatency) els.ecLatency.textContent = `${sample.latencyMs.toFixed(0)} ms`;
  if (els.trackConf) els.trackConf.textContent = sample.facePresent ? `${Math.round(sample.confidence * 100)}%` : "0%";

  drawCamPreview(els, sample);

  // Track confidence & eye openness sparkline (throttled ~5Hz for smooth perf)
  const now = performance.now();
  confHistory.push({ conf: sample.facePresent ? sample.confidence : 0, blink: sample.avgBlink || 0 });
  if (confHistory.length > 60) confHistory.shift();
  if (els.sparkEl && now - lastSparkDraw > 180) {
    lastSparkDraw = now;
    renderEcSparkline(els.sparkEl, confHistory);
  }

  if (trackMode === "mouse") return;

  const fused = fuseGazeFeatures(sample, trackMode);

  // Handle calibration sampling with settle skip, blink reject & live dot ring
  if (calibrating) {
    if (!sample.facePresent) {
      if (els.calPrompt) els.calPrompt.textContent = "Face temporarily lost — look back at the camera.";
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
      const mx = trimmedMedian(calSamplesX.slice(CAL_SETTLE_FRAMES));
      const my = trimmedMedian(calSamplesY.slice(CAL_SETTLE_FRAMES));
      calibrator.addSample(mx, my, target.x, target.y);
      calSamplesX = [];
      calSamplesY = [];
      calIdx++;
      if (calIdx >= calTargets.length) {
        finishCalibration(els);
      } else {
        positionCalDot(els, calTargets[calIdx], 0);
      }
    }
    return;
  }

  // Always update visualizer dot when face present (even before clicking Enable)
  const sens = parseFloat(els.rngSens?.value || "1.0");
  const smooth = parseFloat(els.rngSmooth?.value || "0.5");

  // Freeze gaze coordinate during blinks so intentional blink-click doesn't drag off-target!
  let normX = lastPointerNorm.x;
  let normY = lastPointerNorm.y;
  if (sample.facePresent && (sample.avgBlink || 0) < 0.38) {
    if (!baseline.set) {
      baseline = { x: fused.x, y: fused.y, set: true };
    }
    const rawPred = calibrator.predict(fused.x, fused.y, sens, {
      baselineX: baseline.x,
      baselineY: baseline.y,
      uncalibratedGain: trackMode === "iris" ? 4.8 : 3.4,
    });
    const smoothed = smoother.update(rawPred.x, rawPred.y, smooth);
    normX = smoothed.x;
    normY = smoothed.y;
    lastPointerNorm = { x: normX, y: normY };
  }
  syncOnboardingSteps(els);
  if (els.btnRecenter) els.btnRecenter.disabled = !sample.facePresent || trackMode === "mouse";
  if (els.ecGazeCoord) els.ecGazeCoord.textContent = `${Math.round(normX * 100)}%, ${Math.round(normY * 100)}%`;

  if (!enabled || !consentGiven) {
    if (sample.facePresent) {
      gazeTrail.push({ x: normX, y: normY });
      if (gazeTrail.length > 26) gazeTrail.shift();
      drawGazeVisualizer(els, normX, normY);
    }
    return;
  }

  // Auto-pause on tracking loss (> 1.2s)
  if (!sample.facePresent) {
    if (trackingLostSince === null) trackingLostSince = now;
    if (!paused && now - trackingLostSince > 1200) {
      pauseAssistant(els, "Auto-paused: face tracking lost. Re-align and click Resume or press Space.");
    }
    return;
  }
  trackingLostSince = null;
  if (paused) return;

  setPill(els.statusPill, "live", "ACTIVE");
  applyPointerAndInteract(els, normX, normY, sample.avgBlink || 0, now);
}

function detachMouseTest() {
  if (mouseTestListener) {
    window.removeEventListener("mousemove", mouseTestListener);
    mouseTestListener = null;
  }
}

function attachMouseTest(els) {
  detachMouseTest();
  mouseTestListener = (e) => {
    if (trackMode !== "mouse" || !enabled || paused) return;
    const nx = Math.max(0, Math.min(1, e.clientX / Math.max(1, window.innerWidth)));
    const ny = Math.max(0, Math.min(1, e.clientY / Math.max(1, window.innerHeight)));
    lastPointerNorm = { x: nx, y: ny };
    applyPointerAndInteract(els, nx, ny, 0, performance.now());
  };
  window.addEventListener("mousemove", mouseTestListener);
}

export function initEyeControlUI() {
  const els = getElements();
  if (!els.btnToggle) return;
  buildKeyboard(els);
  drawCamPreview(els, null);
  drawGazeVisualizer(els, 0.5, 0.5);

  const logEcAction = (label) => {
    const logEl = document.getElementById("ecActionLog");
    if (!logEl) return;
    const empty = logEl.querySelector(".ec-log-empty");
    if (empty) empty.remove();
    const row = document.createElement("div");
    row.className = "event-row";
    const ts = new Date().toTimeString().slice(0, 8);
    row.innerHTML = `<span>[${ts}]</span>${label}`;
    logEl.prepend(row);
    while (logEl.children.length > 15) logEl.removeChild(logEl.lastChild);
  };

  // Practice target pads (verify dwell-click accuracy visually)
  document.querySelectorAll(".ec-target-pad").forEach((pad) => {
    pad.addEventListener("click", () => {
      hitCount++;
      if (els.ecHits) els.ecHits.textContent = String(hitCount);
      logEcAction(`Clicked ${pad.textContent?.trim()}`);
      pad.classList.add("hit");
      setTimeout(() => pad.classList.remove("hit"), 450);
    });
  });

  // Real-world AAC Quick Phrases (dwell or click to type + speak aloud locally)
  document.querySelectorAll(".ec-phrase-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const phrase = btn.dataset.ecPhrase || btn.textContent?.trim() || "";
      if (!phrase) return;
      if (els.textOut) {
        els.textOut.value = els.textOut.value.trim() ? `${els.textOut.value.trim()} ${phrase}` : phrase;
      }
      if ("speechSynthesis" in window) {
        try {
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(new SpeechSynthesisUtterance(phrase));
        } catch {}
      }
      showNotice(els, `Spoke phrase locally: "${phrase}"`);
      logEcAction(`Quick Phrase → "${phrase}"`);
      btn.classList.add("hit");
      setTimeout(() => btn.classList.remove("hit"), 500);
    });
  });

  els.autoZoomChk?.addEventListener("change", () => drawCamPreview(els, latestSample));

  els.btnRecenter?.addEventListener("click", () => {
    if (!latestSample?.facePresent) {
      showNotice(els, "Start the camera and look at the center of your screen first.");
      return;
    }
    const fused = fuseGazeFeatures(latestSample, trackMode);
    baseline = { x: fused.x, y: fused.y, set: true };
    smoother.reset();
    gazeTrail = [];
    lastPointerNorm = { x: 0.5, y: 0.5 };
    drawGazeVisualizer(els, 0.5, 0.5);
    showNotice(els, "Quick-centered! Move your head or eyes to see full-range tracking on the Gaze Map.");
  });

  // Make the 3 onboarding step pills directly clickable
  els.step1?.addEventListener("click", () => {
    if (els.consentChk && !els.consentChk.checked) {
      els.consentChk.checked = true;
      els.consentChk.dispatchEvent(new Event("change"));
    }
  });
  els.step2?.addEventListener("click", () => {
    if (!latestSample?.facePresent) els.btnStartCamFromEc?.click();
  });
  els.step3?.addEventListener("click", () => {
    if (consentGiven && latestSample?.facePresent && trackMode !== "mouse") startCalibration(els, 5);
  });

  // Reset baseline on tracking mode change & keep dropdown synced
  els.trackModeSel?.addEventListener("change", () => {
    trackMode = els.trackModeSel.value || "hybrid";
    baseline.set = false;
    smoother.reset();
    dwell.reset();
    gazeTrail = [];
    if (trackMode === "mouse") {
      enabled = true;
      paused = false;
      attachMouseTest(els);
      setPill(els.statusPill, "live", "MOUSE TEST");
      showNotice(els, "Mouse Test Mode active — move mouse over any key or practice pad to test dwell-to-click without a webcam.");
    } else {
      detachMouseTest();
      if (!consentGiven) {
        enabled = false;
        hidePointer(els);
        setPill(els.statusPill, "", "CONSENT REQUIRED");
      } else {
        setPill(els.statusPill, enabled ? "live" : "ready", enabled ? "ACTIVE" : "OPTED IN");
      }
      showNotice(els, `Switched to ${trackMode === "hybrid" ? "Hybrid (Iris + Head Pose — recommended)" : "Iris Only"} mode.`);
    }
    drawCamPreview(els, latestSample);
    updateButtons(els);
  });

  els.consentChk?.addEventListener("change", () => {
    consentGiven = Boolean(els.consentChk.checked);
    if (!consentGiven && trackMode !== "mouse") {
      enabled = false;
      calibrating = false;
      els.calOverlay?.classList.remove("open");
      hidePointer(els);
      setPill(els.statusPill, "", "CONSENT REQUIRED");
      showNotice(els, "Eye Control disabled. Camera data is never stored.");
    } else if (consentGiven) {
      setPill(els.statusPill, "ready", "OPTED IN");
      showNotice(els, "Consent confirmed! Click 'Start Camera', then '5-Point Calibrate' (Hybrid mode recommended).");
    }
    updateButtons(els);
  });

  els.btnToggle.addEventListener("click", () => {
    if (!consentGiven && trackMode !== "mouse") return;
    enabled = !enabled;
    paused = false;
    smoother.reset();
    dwell.reset();
    blinkGuard.reset();
    if (trackMode === "mouse" && enabled) attachMouseTest(els);
    else detachMouseTest();

    if (!enabled) {
      hidePointer(els);
      setPill(els.statusPill, "ready", "OPTED IN");
      showNotice(els, "Eye Control turned off.");
    } else {
      setPill(els.statusPill, "live", trackMode === "mouse" ? "MOUSE TEST" : "ACTIVE");
      showNotice(els, calibrator.isCalibrated() || trackMode === "mouse"
        ? "Eye Control active. Press Escape to pause or Space to resume."
        : "Eye Control active (uncalibrated). Run 5-Point Calibrate for much better accuracy!");
    }
    updateButtons(els);
  });

  els.btnPause?.addEventListener("click", () => {
    if (!enabled) return;
    if (paused) {
      paused = false;
      trackingLostSince = null;
      setPill(els.statusPill, "live", trackMode === "mouse" ? "MOUSE TEST" : "ACTIVE");
      showNotice(els, "Eye Control resumed.");
    } else {
      pauseAssistant(els, "Paused by user.");
    }
    updateButtons(els);
  });

  els.btnCal5?.addEventListener("click", () => startCalibration(els, 5));
  els.btnCal9?.addEventListener("click", () => startCalibration(els, 9));
  els.calCancel?.addEventListener("click", () => {
    calibrating = false;
    els.calOverlay?.classList.remove("open");
    showNotice(els, "Calibration canceled.");
  });

  els.btnResetCal?.addEventListener("click", () => {
    askConfirmation(els, "Reset saved gaze calibration data for this session?", () => {
      calibrator.reset();
      gazeTrail = [];
      if (els.calQuality) els.calQuality.textContent = "Uncalibrated";
      if (els.calError) els.calError.textContent = "—";
      drawGazeVisualizer(els, 0.5, 0.5);
      showNotice(els, "Calibration reset.");
      updateButtons(els);
    });
  });

  els.btnClearText?.addEventListener("click", () => handleKey(els, "CLEAR"));
  els.btnScrollUp?.addEventListener("click", () => window.scrollBy({ top: -320, behavior: "smooth" }));
  els.btnScrollDown?.addEventListener("click", () => window.scrollBy({ top: 320, behavior: "smooth" }));
  els.btnSpeak?.addEventListener("click", () => {
    const txt = els.textOut?.value?.trim();
    if (!txt) { showNotice(els, "Type a message using the on-screen keyboard first."); return; }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(txt));
      showNotice(els, "Speaking message locally via browser speech synthesis.");
    } else {
      showNotice(els, "Speech synthesis is unavailable in this browser.");
    }
  });

  els.btnStartCamFromEc?.addEventListener("click", () => {
    $("btnStartLive")?.click();
    showNotice(els, "Initializing camera and 478-landmark tracking model...");
  });

  const syncSliders = () => {
    if (els.valSens) els.valSens.textContent = `${parseFloat(els.rngSens.value).toFixed(1)}×`;
    if (els.valSmooth) els.valSmooth.textContent = parseFloat(els.rngSmooth.value).toFixed(2);
    if (els.valDwell) els.valDwell.textContent = `${els.rngDwell.value} ms`;
  };
  els.rngSens?.addEventListener("input", syncSliders);
  els.rngSmooth?.addEventListener("input", syncSliders);
  els.rngDwell?.addEventListener("input", syncSliders);
  syncSliders();

  els.confirmYes?.addEventListener("click", () => {
    const fn = pendingConfirmAction;
    closeConfirmation(els);
    fn?.();
  });
  els.confirmNo?.addEventListener("click", () => closeConfirmation(els));

  // Keyboard shortcuts: Escape (emergency pause/cancel) + Space (resume/toggle when paused)
  document.addEventListener("keydown", (e) => {
    const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (e.key === "Escape") {
      if (els.confirmModal?.classList.contains("open")) {
        closeConfirmation(els);
        return;
      }
      if (calibrating) {
        calibrating = false;
        els.calOverlay?.classList.remove("open");
        showNotice(els, "Calibration canceled via Escape.");
        return;
      }
      if (enabled && !paused) {
        pauseAssistant(els, "Emergency pause triggered via Escape key.");
      }
    } else if (e.code === "Space" && !inInput && enabled && paused && !calibrating) {
      e.preventDefault();
      paused = false;
      trackingLostSince = null;
      setPill(els.statusPill, "live", trackMode === "mouse" ? "MOUSE TEST" : "ACTIVE");
      showNotice(els, "Eye Control resumed via Space.");
      updateButtons(els);
    }
  });

  // Register safe gaze + status listener for tracker.js
  window.EyeTextGazeStream = {
    onTick(sample) {
      feedGazeTick(els, sample);
    },
    onStatus(state, label) {
      if (els.camStatusBadge) {
        setPill(els.camStatusBadge, state, `CAM: ${label}`);
      }
      if (state === "err") {
        showNotice(els, `Camera error: ${label}. Check browser camera permissions or switch to Mouse Test Mode.`);
      } else if (state === "live" && consentGiven && !calibrator.isCalibrated()) {
        showNotice(els, "Camera live! Click '5-Point Calibrate' (or '9-Point Calibrate') to map gaze to screen.");
      }
    },
  };

  updateButtons(els);
}

initEyeControlUI();
