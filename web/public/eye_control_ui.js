// Production-Grade Browser-Only Gaze-Control & AAC Studio Controller
// Features: Web Worker pipeline (One-Euro + TPS/Poly/Bilinear + MAD outlier rejection +
// Blink/Saccade/Fixation classifier), 6/9/13-pt calibration, residual heatmap,
// drift compensation, accuracy gate, anonymized profile save/export/import,
// diagnostic telemetry, anti-Midas-touch dwell, scroll inertia, phrase banks,
// next-word prediction, undo/redo, and Web Speech API voice/rate/pitch controls.

import {
  ACCURACY_GATE_THRESHOLD_NORM,
  BlinkClickGuard,
  DwellController,
  GazeCalibrator,
  GazeStateClassifier,
  MIN_TRACK_CONFIDENCE,
  OneEuroFilter2D,
  clampCursorJump,
  clampPointer,
  detectScrollZone,
  findMagneticTarget,
  fuseGazeFeatures,
  getCalibrationTargets,
  rejectVectorOutliers,
  trimmedMedian,
} from "./gaze_control.js?v=10";
import {
  MessageHistory,
  ScrollInertia,
  clearLocalCalibrationProfile,
  loadFeatureFlags,
  loadLocalCalibrationProfile,
  loadPhraseBanks,
  predictNextWords,
  saveLocalCalibrationProfile,
  savePhraseBanks,
} from "./aac_module.js?v=10";
import { renderEcSparkline } from "./charts.js?v=10";

const flags = loadFeatureFlags();
const calibrator = new GazeCalibrator(); // Main-thread mirror for instant drawing & fallback
const fallbackFilter = new OneEuroFilter2D({ minCutoff: 1.15, beta: 2.8, deadZone: 0.004 });
const fallbackClassifier = new GazeStateClassifier({ blinkThreshold: 0.38, saccadeVelThreshold: 2.8 });
const dwell = new DwellController({ dwellMs: 1000, cooldownMs: 850, destructiveMultiplier: 1.6, graceMs: 240 });
const blinkGuard = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1100 });
const scrollInertia = new ScrollInertia({ maxVel: 18, accel: 2.5, damping: 0.84 });
const msgHistory = new MessageHistory("", 50);

// Optional off-main-thread Web Worker
let worker = null;
let workerReady = false;
let workerLatencyMs = 0;

// Runtime state
let consentGiven = false;
let enabled = false;
let paused = false;
let trackMode = "hybrid"; // "hybrid" | "iris" | "mouse"
let trackingLostSince = null;
let calibrating = false;
let calTargets = [];
let calTargetSamples = [];
let calIdx = 0;
let calSamplesX = [];
let calSamplesY = [];
let latestSample = null;
let lastPointerNorm = { x: 0.5, y: 0.5 };
const BASELINE_WARMUP = 8;
let baselineSamples = [];
let baseline = { x: 0.5, y: 0.5, set: false };
let lastGazeState = "FIXATION";
let lastHeadWeightUsed = 0.5;
let lastAutoTransition = false;
let accuracyGateOverride = false;
let pendingConfirmAction = null;
let hitCount = 0;
let gazeTrail = [];
let confHistory = [];
let lastSparkDraw = 0;
let lastFrameMs = 0;
let mouseTestListener = null;

// AAC state
let phraseBanks = loadPhraseBanks();
let activeBank = "Daily";
let selectedVoiceURI = "";

const CAL_SETTLE_FRAMES = 6;
const CAL_COLLECT_FRAMES = 18;
const CAL_RING_CIRC = 2 * Math.PI * 24;
const POINTER_CIRC = 2 * Math.PI * 22;
const $ = (id) => document.getElementById(id);

function getElements() {
  return {
    consentChk: $("ecConsent"),
    trackModeSel: $("ecTrackMode"),
    mapTypeSel: $("ecMapType"),
    autoZoomChk: $("ecAutoZoom"),
    btnToggle: $("ecBtnToggle"),
    btnPause: $("ecBtnPause"),
    btnRecenter: $("ecBtnRecenter"),
    btnCal6: $("ecBtnCal6"),
    btnCal9: $("ecBtnCal9"),
    btnCal13: $("ecBtnCal13"),
    btnResetCal: $("ecBtnResetCal"),
    btnExportCal: $("ecBtnExportCal"),
    inputImportCal: $("ecImportCal"),
    gateBanner: $("ecGateBanner"),
    gateText: $("ecGateText"),
    btnGateRecal: $("ecBtnGateRecal"),
    btnGateOverride: $("ecBtnGateOverride"),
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
    calModel: $("ecCalModel"),
    trackConf: $("ecTrackConf"),
    ecFps: $("ecFps"),
    ecLatency: $("ecLatency"),
    ecWorkerMs: $("ecWorkerMs"),
    ecDrops: $("ecDrops"),
    ecEyeLock: $("ecEyeLock"),
    ecIpdDist: $("ecIpdDist"),
    ecGazeState: $("ecGazeState"),
    ecHits: $("ecHits"),
    ecGazeCoord: $("ecGazeCoord"),
    notice: $("ecNotice"),
    textOut: $("ecTextOut"),
    btnUndo: $("ecBtnUndo"),
    btnRedo: $("ecBtnRedo"),
    bankTabs: $("ecBankTabs"),
    phraseGrid: $("ecPhraseGrid"),
    customPhraseInput: $("ecCustomPhraseInput"),
    btnAddPhrase: $("ecBtnAddPhrase"),
    predictRow: $("ecPredictRow"),
    voiceSel: $("ecVoiceSel"),
    rngRate: $("ecSpeechRate"),
    rngPitch: $("ecSpeechPitch"),
    valRate: $("ecValRate"),
    valPitch: $("ecValPitch"),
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
    chkMagnetic: $("ecMagnetic"),
    btnCopy: $("ecBtnCopy"),
    miniDock: $("ecMiniDock"),
    dockHits: $("ecDockHits"),
    dockTop: $("ecDockTop"),
    dockUp: $("ecDockUp"),
    dockDown: $("ecDockDown"),
    dockSpeak: $("ecDockSpeak"),
    dockCenter: $("ecDockCenter"),
    dockPause: $("ecDockPause"),
    scrollTopGuide: $("ecScrollTopGuide"),
    scrollBotGuide: $("ecScrollBotGuide"),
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

function logEcAction(label) {
  const logEl = document.getElementById("ecActionLog");
  if (!logEl) return;
  const empty = logEl.querySelector(".ec-log-empty");
  if (empty) empty.remove();
  const row = document.createElement("div");
  row.className = "event-row";
  const ts = new Date().toTimeString().slice(0, 8);
  row.innerHTML = `<span>[${ts}]</span>${label}`;
  logEl.prepend(row);
  while (logEl.children.length > 20) logEl.removeChild(logEl.lastChild);
}

function clearHoverHighlights() {
  document.querySelectorAll(".ec-hover").forEach((n) => {
    n.classList.remove("ec-hover");
    n.style.removeProperty("--ec-dwell-pct");
  });
}

function recordHit(els) {
  hitCount++;
  if (els.ecHits) els.ecHits.textContent = String(hitCount);
  if (els.dockHits) els.dockHits.textContent = `${hitCount} hits`;
}

function updateDockAndGuides(els) {
  const active = enabled && !paused && !calibrating;
  if (els.miniDock) els.miniDock.classList.toggle("visible", active);
  const showGuides = active && Boolean(els.chkScrollZones?.checked);
  if (els.scrollTopGuide) els.scrollTopGuide.classList.toggle("visible", showGuides);
  if (els.scrollBotGuide) els.scrollBotGuide.classList.toggle("visible", showGuides);
}

function hidePointer(els) {
  if (els.pointer) {
    els.pointer.classList.remove("visible", "preview", "snapped");
  }
  clearHoverHighlights();
}

function updateAccuracyGateUI(els) {
  const needsRecal = calibrator.isCalibrated() && !calibrator.gatePassed && !accuracyGateOverride;
  if (els.gateBanner) els.gateBanner.style.display = needsRecal ? "flex" : "none";
  if (needsRecal && els.gateText) {
    els.gateText.textContent =
      `Mean calibration error is ${(calibrator.meanErrorNorm * 100).toFixed(1)}% screen (threshold ≤ ${(ACCURACY_GATE_THRESHOLD_NORM * 100).toFixed(0)}%). Recalibrate (9-pt or 13-pt TPS) for accurate dwell-clicking, or explicitly override.`;
  }
}

function syncOnboardingSteps(els) {
  const camLive = Boolean(latestSample && latestSample.facePresent);
  const calReady = (calibrator.isCalibrated() && (calibrator.gatePassed || accuracyGateOverride)) || trackMode === "mouse";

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

function syncStatusBadge(els) {
  if (calibrating) { setPill(els.statusPill, "busy", "CALIBRATING"); return; }
  if (trackMode === "mouse" && enabled && !paused) { setPill(els.statusPill, "live", "MOUSE TEST"); return; }
  if (!consentGiven) { setPill(els.statusPill, "", "CONSENT REQUIRED"); return; }
  if (paused) { setPill(els.statusPill, "busy", "PAUSED"); return; }
  if (calibrator.isCalibrated() && !calibrator.gatePassed && !accuracyGateOverride) {
    setPill(els.statusPill, "busy", "RECALIBRATION REQUIRED");
    return;
  }
  if (enabled) { setPill(els.statusPill, "live", "LIVE LOCK"); return; }
  setPill(els.statusPill, "ready", "OPTED IN");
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
  [els.btnCal6, els.btnCal9, els.btnCal13].forEach((b) => {
    if (b) b.disabled = !consentGiven || trackMode === "mouse";
  });
  if (els.btnResetCal) els.btnResetCal.disabled = !calibrator.isCalibrated();
  if (els.btnExportCal) els.btnExportCal.disabled = !calibrator.isCalibrated();
  if (els.btnUndo) els.btnUndo.disabled = !msgHistory.canUndo();
  if (els.btnRedo) els.btnRedo.disabled = !msgHistory.canRedo();
  updateAccuracyGateUI(els);
  syncOnboardingSteps(els);
  syncStatusBadge(els);
  updateDockAndGuides(els);
}

function pauseAssistant(els, reason) {
  paused = true;
  dwell.reset();
  blinkGuard.reset();
  scrollInertia.reset();
  hidePointer(els);
  updateDockAndGuides(els);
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

// ===== Web Speech API (Voice Selection, Rate & Pitch) =====
function populateVoices(els) {
  if (!els.voiceSel || !("speechSynthesis" in window)) return;
  const voices = window.speechSynthesis.getVoices() || [];
  if (!voices.length) return;
  const prev = selectedVoiceURI || els.voiceSel.value;
  els.voiceSel.innerHTML = `<option value="">System Default Voice</option>` +
    voices.map((v) => `<option value="${v.voiceURI}">${v.name} (${v.lang})</option>`).join("");
  if (prev) els.voiceSel.value = prev;
}

function speakLocally(els, text) {
  const txt = (text || "").trim();
  if (!txt) return;
  if (!("speechSynthesis" in window)) {
    showNotice(els, "Speech synthesis is unavailable in this browser.");
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(txt);
    utt.rate = parseFloat(els.rngRate?.value || "1.0");
    utt.pitch = parseFloat(els.rngPitch?.value || "1.0");
    const uri = els.voiceSel?.value || selectedVoiceURI;
    if (uri) {
      const match = (window.speechSynthesis.getVoices() || []).find((v) => v.voiceURI === uri);
      if (match) utt.voice = match;
    }
    window.speechSynthesis.speak(utt);
  } catch {}
}

// ===== AAC Message, History, Prediction & Customizable Phrase Banks =====
function setMessageText(els, nextVal, pushHist = true) {
  if (!els.textOut) return;
  els.textOut.value = nextVal;
  if (pushHist) msgHistory.push(nextVal);
  renderPredictions(els);
  if (els.btnUndo) els.btnUndo.disabled = !msgHistory.canUndo();
  if (els.btnRedo) els.btnRedo.disabled = !msgHistory.canRedo();
}

function renderPredictions(els) {
  if (!els.predictRow) return;
  const words = predictNextWords(els.textOut?.value || "", phraseBanks.Custom || [], 5);
  els.predictRow.innerHTML = "";
  words.forEach((word) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ec-predict-chip";
    btn.dataset.ecTarget = `pred-${word}`;
    btn.textContent = word;
    btn.addEventListener("click", () => {
      const cur = els.textOut?.value || "";
      const needsReplace = cur.length > 0 && !/\s$/.test(cur);
      const next = needsReplace
        ? cur.replace(/\S+$/, word + " ")
        : `${cur}${cur && !/\s$/.test(cur) ? " " : ""}${word} `;
      setMessageText(els, next);
      logEcAction(`Predicted → "${word}"`);
    });
    els.predictRow.appendChild(btn);
  });
}

function renderPhraseBanks(els) {
  if (els.bankTabs) {
    els.bankTabs.innerHTML = "";
    Object.keys(phraseBanks).forEach((bank) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ec-bank-tab" + (bank === activeBank ? " active" : "");
      btn.textContent = `${bank}${bank === "Custom" ? ` (${phraseBanks.Custom.length})` : ""}`;
      btn.addEventListener("click", () => {
        activeBank = bank;
        renderPhraseBanks(els);
      });
      els.bankTabs.appendChild(btn);
    });
  }
  if (!els.phraseGrid) return;
  const items = phraseBanks[activeBank] || [];
  els.phraseGrid.innerHTML = "";
  if (!items.length) {
    els.phraseGrid.innerHTML = `<div class="ec-bank-empty">No custom phrases yet. Type one below and click <strong>+ Add Phrase</strong>.</div>`;
    return;
  }
  items.forEach((item, idx) => {
    const wrap = document.createElement("div");
    wrap.className = "ec-phrase-wrap";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ec-phrase-btn";
    btn.dataset.ecTarget = `phrase-${activeBank}-${idx}`;
    btn.textContent = item.label || item.text;
    btn.addEventListener("click", () => {
      const cur = (els.textOut?.value || "").trim();
      setMessageText(els, cur ? `${cur} ${item.text} ` : `${item.text} `);
      speakLocally(els, item.text);
      showNotice(els, `Spoke phrase locally: "${item.text}"`);
      logEcAction(`AAC [${activeBank}] → "${item.text}"`);
      btn.classList.add("hit");
      setTimeout(() => btn.classList.remove("hit"), 480);
    });
    wrap.appendChild(btn);
    if (activeBank === "Custom") {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "ec-phrase-del";
      del.title = "Delete custom phrase";
      del.textContent = "×";
      del.addEventListener("click", () => {
        phraseBanks.Custom.splice(idx, 1);
        savePhraseBanks(phraseBanks);
        renderPhraseBanks(els);
      });
      wrap.appendChild(del);
    }
    els.phraseGrid.appendChild(wrap);
  });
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
      btn.className = "ec-key" + (key.length > 1 ? " wide" : "") + (key === "CLEAR" ? " destructive" : "");
      btn.dataset.ecTarget = `key-${key}`;
      btn.setAttribute("aria-label", key === "BACK" ? "Backspace" : key);
      btn.textContent = key === "SPACE" ? "Space" : key === "BACK" ? "⌫ Back" : key === "CLEAR" ? "Clear (Hold)" : key;
      btn.addEventListener("click", () => handleKey(els, key));
      rowEl.appendChild(btn);
    });
    els.keyboard.appendChild(rowEl);
  });
}

function handleKey(els, key) {
  if (!els.textOut) return;
  if (key === "SPACE") setMessageText(els, els.textOut.value + " ");
  else if (key === "BACK") setMessageText(els, els.textOut.value.slice(0, -1));
  else if (key === "CLEAR") {
    askConfirmation(els, "Clear all text typed in the Eye Control message box?", () => {
      setMessageText(els, "");
      showNotice(els, "Message box cleared.");
      logEcAction("Cleared message box");
    });
  } else {
    setMessageText(els, els.textOut.value + key);
  }
}

// ===== Live Mirrored Preview with Auto-Zoom & Gaze Vector Arrow =====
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
      trackMode === "mouse"
        ? "Move cursor to test dwell-click, AAC phrases, prediction & heatmap"
        : "Step 1: Tick Consent → Step 2: Click Start Camera",
      w / 2,
      h / 2 + 14,
    );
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
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(ex, ey, 4.5, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.restore();

  ctx.fillStyle = "rgba(7,11,17,0.80)";
  ctx.fillRect(8, 8, Math.min(w - 16, 360), 22);
  ctx.fillStyle = lastGazeState === "BLINK" ? "#f59e0b" : "#34d399";
  ctx.font = "700 10px ui-monospace, monospace";
  const modeTag = lastAutoTransition ? "AUTO-HYBRID" : trackMode.toUpperCase();
  ctx.fillText(
    sample.facePresent
      ? `${modeTag} · ${sample.fps.toFixed(0)} FPS · YAW ${(sample.yawDeg || 0).toFixed(0)}° PITCH ${(sample.pitchDeg || 0).toFixed(0)}° · ${lastGazeState}`
      : "SEARCHING FOR FACE...",
    14,
    22,
  );

  if (sample.facePresent && faceWidthPct > 0 && faceWidthPct < 19) {
    ctx.fillStyle = "rgba(180,83,9,0.92)";
    ctx.fillRect(8, h - 28, Math.min(w - 16, 405), 21);
    ctx.fillStyle = "#fff";
    ctx.font = "700 10.5px sans-serif";
    const zoomNote = autoZoom ? "Auto-Zoom ON" : "Auto-Zoom OFF";
    const transNote = lastAutoTransition ? " → auto-hybrid blend active" : " — Hybrid head+eye active";
    ctx.fillText(`Face far (${zoomNote})${transNote}`, 14, h - 14);
  }
}

// ===== Gaze Coordinate Map with Per-Target Residual Heatmap Overlay =====
function drawGazeVisualizer(els, curX, curY) {
  const cvs = els.gazeCanvas;
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  const dark = document.documentElement.getAttribute("data-theme") === "dark";

  ctx.fillStyle = dark ? "#0a0f16" : "#f8fafc";
  ctx.fillRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = dark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.10)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath(); ctx.moveTo((w * i) / 4, 0); ctx.lineTo((w * i) / 4, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke();
  }

  // Edge scroll zones
  if (els.chkScrollZones?.checked) {
    ctx.fillStyle = "rgba(2,132,199,0.10)";
    ctx.fillRect(0, 0, w, h * 0.09);
    ctx.fillRect(0, h * 0.91, w, h * 0.09);
  }

  // Per-target residual heatmap glow + error vector arrows
  calibrator.pointDiagnostics.forEach((pt) => {
    const tx = pt.targetX * w, ty = pt.targetY * h;
    const px = pt.predX * w, py = pt.predY * h;
    const err = Math.min(0.35, pt.errorNorm || 0);
    const radius = 16 + err * 150;
    const heatColor = err <= 0.07 ? "rgba(16,185,129,0.28)" : err <= 0.14 ? "rgba(245,158,11,0.30)" : "rgba(239,68,68,0.34)";
    const grad = ctx.createRadialGradient(tx, ty, 2, tx, ty, radius);
    grad.addColorStop(0, heatColor);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(tx, ty, radius, 0, Math.PI * 2); ctx.fill();

    ctx.strokeStyle = "rgba(245,158,11,0.85)";
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();

    ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(tx, ty, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#10b981";
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
  });

  // Smooth trail path + glowing points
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

  // Live gaze crosshair
  const cx = curX * w, cy = curY * h;
  ctx.strokeStyle = lastGazeState === "SACCADE" ? "#f59e0b" : (dark ? "#38c6f4" : "#0284c7");
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - 15, cy); ctx.lineTo(cx + 15, cy);
  ctx.moveTo(cx, cy - 15); ctx.lineTo(cx, cy + 15);
  ctx.stroke();

  if (consentGiven && !enabled && !paused && !calibrating) {
    const label = "Preview pointer ON full page — click 'Enable Eye Control' to dwell-click";
    ctx.font = "600 10.5px sans-serif";
    const tw = Math.min(w - 16, ctx.measureText(label).width + 16);
    ctx.fillStyle = "rgba(15, 23, 42, 0.80)";
    ctx.fillRect(8, 8, tw, 22);
    ctx.fillStyle = "#fde68a";
    ctx.fillText(label, 16, 23, w - 28);
  }
}

// ===== Calibration Lifecycle (6 / 9 / 13-pt TPS / Poly / Bilinear) =====
function applyCalibrationReport(els, report, profile) {
  calibrator.importProfile(profile);
  saveLocalCalibrationProfile(profile);
  accuracyGateOverride = false;

  if (els.calQuality) els.calQuality.textContent = report.qualityLabel;
  if (els.calError) els.calError.textContent = `${(report.meanErrorNorm * 100).toFixed(1)}% screen`;
  if (els.calModel) els.calModel.textContent = `${(report.mappingType || "tps").toUpperCase()} (${report.sampleCount} pt)`;
  drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);

  if (report.gatePassed) {
    if (consentGiven) {
      enabled = true;
      paused = false;
      dwell.reset();
    }
    showNotice(
      els,
      `Calibration PASSED (${report.sampleCount}-pt ${report.mappingType.toUpperCase()}, error ${(report.meanErrorNorm * 100).toFixed(1)}%, ${report.outliersRejected || 0} outliers dropped): ${report.qualityLabel}. Eye Control is LIVE LOCKED!`,
    );
    logEcAction(`Calibrated ${report.sampleCount}-pt ${report.mappingType.toUpperCase()} (${(report.meanErrorNorm * 100).toFixed(1)}% err)`);
  } else {
    enabled = false;
    hidePointer(els);
    showNotice(
      els,
      `Accuracy gate triggered: mean error ${(report.meanErrorNorm * 100).toFixed(1)}% exceeds ${(ACCURACY_GATE_THRESHOLD_NORM * 100).toFixed(0)}%. Try 9-pt/13-pt TPS or Hybrid mode, or click "Use Anyway".`,
    );
    logEcAction(`Gate blocked (${(report.meanErrorNorm * 100).toFixed(1)}% err — recalibrate)`);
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
    els.calPrompt.textContent = `Look at target ${calIdx + 1}/${calTargets.length} — hold steady with eyes + slight head turn.`;
  }
  if (els.calProgress) {
    const overall = ((calIdx + collectProgress) / Math.max(1, calTargets.length)) * 100;
    els.calProgress.textContent = `${Math.round(overall)}% (${calIdx + 1}/${calTargets.length})`;
  }
}

function finishCalibration(els) {
  calibrating = false;
  els.calOverlay?.classList.remove("open");
  const mappingType = els.mapTypeSel?.value || (flags.enableTpsMapping ? "tps" : "poly");

  if (workerReady && worker) {
    worker.postMessage({ type: "fitCalibration", targetSamples: calTargetSamples, mappingType });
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
    const report = calibrator.fit({ mappingType });
    report.outliersRejected = totalRejected;
    applyCalibrationReport(els, report, calibrator.exportProfile());
  } catch (err) {
    showNotice(els, err.message || "Calibration failed — ensure face is visible and retry.");
    updateButtons(els);
  }
}

function startCalibration(els, points) {
  if (!consentGiven) { showNotice(els, "Step 1: Tick the Eye Control consent box first."); return; }
  if (trackMode === "mouse") { showNotice(els, "Calibration is unnecessary in Mouse Test Mode."); return; }
  if (!latestSample || !latestSample.facePresent) {
    showNotice(els, "Step 2: Start camera and align your face in the preview before calibrating.");
    return;
  }
  calTargets = getCalibrationTargets(points);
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
  showNotice(els, `${points}-point calibration started (${(els.mapTypeSel?.value || "tps").toUpperCase()}). Press Escape to cancel.`);
}

const GAZE_TARGET_SELECTOR = [
  "[data-ec-target]",
  "button.ec-action",
  ".ec-key",
  ".ec-target-pad",
  ".ec-phrase-btn",
  ".ec-predict-chip",
  "button.nav-btn",
  "button.ec-bank-tab",
  "button.ec-dock-btn",
  "button#btnTheme",
  "button#ecBtnCopy",
  "button#ecBtnUndo",
  "button#ecBtnRedo",
  "button#ecBtnRecenter",
  "button#ecBtnPause",
  "button#ecConfirmYes",
  "button#ecConfirmNo",
  "button#ecCalCancel",
].join(", ");

// ===== Pointer Interaction, Magnetic Snap, Anti-Midas-Touch Dwell & Scroll Inertia =====
function applyPointerAndInteract(els, normX, normY, avgBlink = 0, now = performance.now()) {
  const clamped = clampPointer(normX * window.innerWidth, normY * window.innerHeight, window.innerWidth, window.innerHeight);

  gazeTrail.push({ x: normX, y: normY });
  if (gazeTrail.length > 40) gazeTrail.shift();
  if (els.ecGazeCoord) els.ecGazeCoord.textContent = `${Math.round(normX * 100)}%, ${Math.round(normY * 100)}%`;

  // Smooth momentum scroll inertia
  if (els.chkScrollZones?.checked) {
    const zone = detectScrollZone(normY, 0.09);
    const vel = scrollInertia.step(zone);
    if (vel !== 0) window.scrollBy({ top: vel, behavior: "instant" });
  } else {
    scrollInertia.reset();
  }

  // Hit-test ALL safe interactive controls across the dashboard (including modals & floating dock)
  const el = document.elementFromPoint(clamped.x, clamped.y);
  const rawTarget = el?.closest?.(GAZE_TARGET_SELECTOR);
  let target = rawTarget && !rawTarget.disabled ? rawTarget : null;
  let snapped = false;
  let ptrX = clamped.x;
  let ptrY = clamped.y;

  // Magnetic Eye Snap (26px assist for real 720p webcams — direct hit always wins)
  if (!target && els.chkMagnetic?.checked) {
    const scope = els.confirmModal?.classList?.contains("open") ? els.confirmModal : document;
    const candidates = [];
    const rects = [];
    scope.querySelectorAll(GAZE_TARGET_SELECTOR).forEach((node) => {
      if (node.disabled) return;
      const r = node.getBoundingClientRect();
      if (r.width < 12 || r.height < 12 || r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) return;
      candidates.push(node);
      rects.push({
        id: node.dataset.ecTarget || node.id || node.textContent?.trim() || "btn",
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

  const targetId = target ? (target.dataset.ecTarget || target.id || target.textContent?.trim()) : null;

  clearHoverHighlights();
  if (target) target.classList.add("ec-hover");

  dwell.dwellMs = parseInt(els.rngDwell?.value || "1000", 10);
  const isDestructive = Boolean(target?.classList?.contains("destructive")) || targetId === "clear-text";
  // Pause dwell only during intentional blink (smoothed saccades already break dwell naturally via target change)
  const allowDwell = trackMode === "mouse" || lastGazeState !== "BLINK";
  const dState = allowDwell ? dwell.update(targetId, now, { destructive: isDestructive }) : { progress: 0, triggered: false };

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
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) {
        const ac = window.__ecAudioCtx || (window.__ecAudioCtx = new Ctx());
        if (ac.state === "suspended") ac.resume().catch(() => {});
        const osc = ac.createOscillator();
        const gain = ac.createGain();
        osc.frequency.value = 660;
        gain.gain.value = 0.04;
        osc.connect(gain); gain.connect(ac.destination);
        osc.start(); osc.stop(ac.currentTime + 0.055);
      }
    } catch {}
    recordHit(els);
    target.dataset.ecByEye = "1";
    target.click();
    delete target.dataset.ecByEye;
    const label = target.textContent?.trim() || "button";
    showNotice(els, `✓ Dwell-clicked: ${label}`);
    logEcAction(`Dwell-click → ${label}`);
  }

  if (els.chkBlink?.checked && trackMode !== "mouse") {
    const bState = blinkGuard.update(avgBlink, now);
    if (bState.triggered && target) {
      recordHit(els);
      target.dataset.ecByEye = "1";
      target.click();
      delete target.dataset.ecByEye;
      showNotice(els, `Blink-clicked (${bState.durationMs.toFixed(0)} ms): ${target.textContent?.trim() || "target"}`);
      logEcAction(`Blink-click → ${target.textContent?.trim() || "target"}`);
    }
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

function handleProcessedFrame(els, normX, normY, gazeState, headWeight, autoTrans, sample, now, lowConfidence = false) {
  lastGazeState = gazeState;
  lastHeadWeightUsed = headWeight;
  lastAutoTransition = autoTrans;

  updateTelemetryUI(els, sample);
  drawCamPreview(els, sample);
  syncOnboardingSteps(els);
  if (els.btnRecenter) els.btnRecenter.disabled = !sample.facePresent || trackMode === "mouse";

  // Immediately freeze cursor position & clicks when paused
  if (enabled && paused && !calibrating) return;

  const bothEyesLost = sample.facePresent && sample.perEyeLock && !sample.perEyeLock.left && !sample.perEyeLock.right;
  const confTooLow = lowConfidence || bothEyesLost || (sample.facePresent && Number.isFinite(sample.confidence) && sample.confidence < MIN_TRACK_CONFIDENCE);
  if (!confTooLow) {
    lastPointerNorm = { x: normX, y: normY };
  }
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
      pauseAssistant(els, "Auto-paused: face tracking lost. Re-align and press Space or Resume.");
    }
    return;
  }
  trackingLostSince = null;
  if (paused) return;

  // Prevent cursor movement & accidental dwell-click when confidence is too low or both eyes are lost
  if (confTooLow) {
    dwell.reset();
    scrollInertia.reset();
    setPill(els.statusPill, "busy", "LOW CONFIDENCE — HOLD");
    drawGazeVisualizer(els, lastPointerNorm.x, lastPointerNorm.y);
    return;
  }

  syncStatusBadge(els);
  applyPointerAndInteract(els, lastPointerNorm.x, lastPointerNorm.y, sample.avgBlink || 0, now);
}

function feedGazeTick(els, sample) {
  latestSample = sample;
  const now = performance.now();

  confHistory.push({ conf: sample.facePresent ? sample.confidence : 0, blink: sample.avgBlink || 0 });
  if (confHistory.length > 60) confHistory.shift();
  if (els.sparkEl && now - lastSparkDraw > 180) {
    lastSparkDraw = now;
    renderEcSparkline(els.sparkEl, confHistory);
  }

  if (trackMode === "mouse") { updateTelemetryUI(els, sample); return; }

  // When paused during LIVE Eye Control, keep preview alive but stop cursor processing immediately
  if (enabled && paused && !calibrating) {
    updateTelemetryUI(els, sample);
    drawCamPreview(els, sample);
    return;
  }

  const fused = fuseGazeFeatures(sample, trackMode);

  // Calibration sampling (ignores blink frames + MAD rejects outliers on fit)
  if (calibrating) {
    drawCamPreview(els, sample);
    if (!sample.facePresent) {
      if (els.calPrompt) els.calPrompt.textContent = "Face lost — look back at the camera.";
      return;
    }
    if ((sample.avgBlink || 0) > 0.42) {
      if (els.calPrompt) els.calPrompt.textContent = "Blink detected — keep eyes open on the target...";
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
  const smooth = parseFloat(els.rngSmooth?.value || "0.55");

  // Use off-main-thread Web Worker when available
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
      nowMs: now,
    });
    return;
  }

  // Transparent main-thread One-Euro fallback
  const t0 = performance.now();
  const dt = lastFrameMs > 0 ? Math.max(0.008, Math.min(0.15, (now - lastFrameMs) / 1000)) : 1 / 30;
  lastFrameMs = now;
  const bothEyesLost = sample.perEyeLock && !sample.perEyeLock.left && !sample.perEyeLock.right;
  const confLow = Number.isFinite(sample.confidence) && sample.confidence < MIN_TRACK_CONFIDENCE;
  if (!sample.facePresent || bothEyesLost || confLow) {
    workerLatencyMs = Number((performance.now() - t0).toFixed(2));
    handleProcessedFrame(els, lastPointerNorm.x, lastPointerNorm.y, (sample.avgBlink || 0) >= 0.38 ? "BLINK" : "FIXATION", fused.headWeightUsed, fused.autoTransitioned, sample, now, true);
    return;
  }
  if (sample.facePresent && !baseline.set && (sample.avgBlink || 0) < 0.38) {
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
  const isBlink = (sample.avgBlink || 0) >= 0.38;
  const guardedPred = isBlink ? lastPointerNorm : clampCursorJump(fallbackFilter._last, rawPred, 0.22);
  const smoothed = isBlink ? lastPointerNorm : fallbackFilter.update(guardedPred.x, guardedPred.y, dt, smooth);
  const cls = fallbackClassifier.classify(smoothed.x, smoothed.y, sample.avgBlink || 0, now);
  workerLatencyMs = Number((performance.now() - t0).toFixed(2));
  handleProcessedFrame(els, smoothed.x, smoothed.y, cls.state, fused.headWeightUsed, fused.autoTransitioned, sample, now, false);
}

function initWorker(els) {
  if (!flags.useWorker || typeof Worker === "undefined") return;
  try {
    worker = new Worker("./gaze_worker.js?v=10", { type: "module" });
    worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.workerMs !== undefined) workerLatencyMs = msg.workerMs;
      if (msg.type === "processed" && latestSample) {
        if (!msg.facePresent) {
          handleProcessedFrame(els, lastPointerNorm.x, lastPointerNorm.y, "BLINK", lastHeadWeightUsed, false, latestSample, performance.now(), true);
          return;
        }
        handleProcessedFrame(
          els,
          msg.smoothed.x,
          msg.smoothed.y,
          msg.gazeState,
          msg.fused.headWeightUsed,
          msg.fused.autoTransitioned,
          latestSample,
          performance.now(),
          Boolean(msg.lowConfidence),
        );
      } else if (msg.type === "calibrationFit") {
        applyCalibrationReport(els, msg.report, msg.profile);
      } else if (msg.type === "baselineUpdated" && msg.drift) {
        calibrator.driftX = msg.drift.driftX;
        calibrator.driftY = msg.drift.driftY;
      } else if (msg.type === "profileImported") {
        calibrator.importProfile(msg.profile);
        updateButtons(els);
      } else if (msg.type === "error") {
        showNotice(els, `Gaze worker warning: ${msg.message}`);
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

let mouseTestTimer = null;

function detachMouseTest() {
  if (mouseTestListener) {
    window.removeEventListener("mousemove", mouseTestListener);
    mouseTestListener = null;
  }
  if (mouseTestTimer) {
    clearInterval(mouseTestTimer);
    mouseTestTimer = null;
  }
}

function attachMouseTest(els) {
  detachMouseTest();
  mouseTestListener = (e) => {
    if (trackMode !== "mouse" || !enabled || paused) return;
    const nx = Math.max(0, Math.min(1, e.clientX / Math.max(1, window.innerWidth)));
    const ny = Math.max(0, Math.min(1, e.clientY / Math.max(1, window.innerHeight)));
    lastPointerNorm = { x: nx, y: ny };
    lastGazeState = "FIXATION";
    applyPointerAndInteract(els, nx, ny, 0, performance.now());
  };
  window.addEventListener("mousemove", mouseTestListener);
  // Heartbeat so dwell ring fills smoothly & clicks even when cursor is held perfectly still
  mouseTestTimer = setInterval(() => {
    if (trackMode !== "mouse" || !enabled || paused) return;
    lastGazeState = "FIXATION";
    applyPointerAndInteract(els, lastPointerNorm.x, lastPointerNorm.y, 0, performance.now());
  }, 50);
}

export function initEyeControlUI() {
  const els = getElements();
  if (!els.btnToggle) return;

  initWorker(els);
  buildKeyboard(els);
  renderPhraseBanks(els);
  renderPredictions(els);
  populateVoices(els);
  if ("speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = () => populateVoices(els);
  }
  drawCamPreview(els, null);
  drawGazeVisualizer(els, 0.5, 0.5);

  // Restore saved anonymized calibration profile automatically if available
  const savedProfile = loadLocalCalibrationProfile();
  if (savedProfile) {
    try {
      calibrator.importProfile(savedProfile);
      worker?.postMessage({ type: "importProfile", profile: savedProfile });
      if (els.calQuality) els.calQuality.textContent = calibrator.qualityLabel;
      if (els.calError) els.calError.textContent = `${(calibrator.meanErrorNorm * 100).toFixed(1)}% screen`;
      if (els.calModel) els.calModel.textContent = `${(calibrator.mappingType || "tps").toUpperCase()} (${savedProfile.sampleCount || 0} pt)`;
      drawGazeVisualizer(els, 0.5, 0.5);
    } catch {}
  }

  // Practice target pads
  document.querySelectorAll(".ec-target-pad").forEach((pad) => {
    pad.addEventListener("click", () => {
      if (!pad.dataset.ecByEye) recordHit(els);
      logEcAction(`Clicked ${pad.textContent?.trim()}`);
      pad.classList.add("hit");
      setTimeout(() => pad.classList.remove("hit"), 450);
    });
  });

  // Copy typed message to clipboard (hands-free friendly)
  els.btnCopy?.addEventListener("click", async () => {
    const txt = (els.textOut?.value || "").trim();
    if (!txt) { showNotice(els, "Message box is empty — type or pick a phrase first."); return; }
    try {
      await navigator.clipboard.writeText(txt);
      showNotice(els, `✓ Copied "${txt}" to clipboard!`);
      logEcAction(`Copied "${txt.slice(0, 28)}"`);
    } catch {
      els.textOut?.select();
      document.execCommand?.("copy");
      showNotice(els, `✓ Selected & copied "${txt}"!`);
      logEcAction(`Copied "${txt.slice(0, 28)}"`);
    }
  });

  // Edge scroll guide strip sync
  els.chkScrollZones?.addEventListener("change", () => updateDockAndGuides(els));

  // Floating hands-free eye-control dock
  els.dockTop?.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
  els.dockUp?.addEventListener("click", () => window.scrollBy({ top: -320, behavior: "smooth" }));
  els.dockDown?.addEventListener("click", () => window.scrollBy({ top: 320, behavior: "smooth" }));
  els.dockSpeak?.addEventListener("click", () => els.btnSpeak?.click());
  els.dockCenter?.addEventListener("click", () => els.btnRecenter?.click());
  els.dockPause?.addEventListener("click", () => els.btnPause?.click());

  // Add custom AAC phrase
  els.btnAddPhrase?.addEventListener("click", () => {
    const val = (els.customPhraseInput?.value || "").trim();
    if (!val) return;
    phraseBanks.Custom = phraseBanks.Custom || [];
    phraseBanks.Custom.push({ label: `★ ${val.slice(0, 18)}`, text: val });
    savePhraseBanks(phraseBanks);
    els.customPhraseInput.value = "";
    activeBank = "Custom";
    renderPhraseBanks(els);
    logEcAction(`Added custom phrase "${val}"`);
  });

  // Undo / Redo & live prediction update
  els.textOut?.addEventListener("input", () => {
    msgHistory.push(els.textOut.value);
    renderPredictions(els);
    updateButtons(els);
  });
  els.btnUndo?.addEventListener("click", () => setMessageText(els, msgHistory.undo(), false));
  els.btnRedo?.addEventListener("click", () => setMessageText(els, msgHistory.redo(), false));

  // Speech rate/pitch controls
  els.voiceSel?.addEventListener("change", () => { selectedVoiceURI = els.voiceSel.value; });
  const syncSpeech = () => {
    if (els.valRate && els.rngRate) els.valRate.textContent = `${parseFloat(els.rngRate.value).toFixed(1)}×`;
    if (els.valPitch && els.rngPitch) els.valPitch.textContent = `${parseFloat(els.rngPitch.value).toFixed(1)}`;
  };
  els.rngRate?.addEventListener("input", syncSpeech);
  els.rngPitch?.addEventListener("input", syncSpeech);
  syncSpeech();

  // Accuracy gate controls
  els.btnGateRecal?.addEventListener("click", () => startCalibration(els, 9));
  els.btnGateOverride?.addEventListener("click", () => {
    accuracyGateOverride = true;
    if (consentGiven) enabled = true;
    showNotice(els, "Accuracy gate overridden manually. Consider recalibrating at 50 cm distance.");
    updateButtons(els);
  });

  // Export / Import anonymized calibration profile
  els.btnExportCal?.addEventListener("click", () => {
    if (!calibrator.isCalibrated()) return;
    const blob = new Blob([JSON.stringify(calibrator.exportProfile(), null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.download = `eyetext_cal_profile_${Date.now()}.json`;
    a.href = URL.createObjectURL(blob);
    a.click();
    logEcAction("Exported anonymized calibration JSON");
  });
  els.inputImportCal?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const prof = JSON.parse(String(reader.result));
        calibrator.importProfile(prof);
        saveLocalCalibrationProfile(prof);
        worker?.postMessage({ type: "importProfile", profile: prof });
        applyCalibrationReport(els, prof, prof);
      } catch (err) {
        showNotice(els, `Import failed: ${err.message}`);
      }
    };
    reader.readAsText(file);
  });

  els.autoZoomChk?.addEventListener("change", () => drawCamPreview(els, latestSample));

  // Quick Center (Weighted Residual Drift Compensation!)
  els.btnRecenter?.addEventListener("click", () => {
    if (!latestSample?.facePresent) {
      showNotice(els, "Start the camera and look directly at the center of your screen first.");
      return;
    }
    const fused = fuseGazeFeatures(latestSample, trackMode);
    baselineSamples = [{ x: fused.x, y: fused.y }];
    baseline = { x: fused.x, y: fused.y, set: true };
    if (calibrator.isCalibrated()) {
      const drift = calibrator.applyDriftCorrection(fused.x, fused.y, 0.5, 0.5, 0.65);
      showNotice(els, `Drift compensated (Δx=${(drift.driftX * 100).toFixed(1)}%, Δy=${(drift.driftY * 100).toFixed(1)}%) without losing calibration!`);
      logEcAction(`Quick Center drift fix (${(drift.driftX * 100).toFixed(1)}%, ${(drift.driftY * 100).toFixed(1)}%)`);
    } else {
      showNotice(els, "Quick-centered! Move your head or eyes to see smooth full-range tracking.");
    }
    worker?.postMessage({ type: "resetBaseline", sample: latestSample, mode: trackMode });
    fallbackFilter.reset();
    gazeTrail = [];
    lastPointerNorm = { x: 0.5, y: 0.5 };
    drawGazeVisualizer(els, 0.5, 0.5);
  });

  // Clickable 3-step onboarding pills
  els.step1?.addEventListener("click", () => {
    if (els.consentChk && !els.consentChk.checked) {
      els.consentChk.checked = true;
      els.consentChk.dispatchEvent(new Event("change"));
    }
  });
  els.step2?.addEventListener("click", () => { if (!latestSample?.facePresent) els.btnStartCamFromEc?.click(); });
  els.step3?.addEventListener("click", () => { if (consentGiven && latestSample?.facePresent && trackMode !== "mouse") startCalibration(els, 6); });

  els.trackModeSel?.addEventListener("change", () => {
    trackMode = els.trackModeSel.value || "hybrid";
    baseline.set = false;
    fallbackFilter.reset();
    dwell.reset();
    scrollInertia.reset();
    gazeTrail = [];
    if (trackMode === "mouse") {
      enabled = true; paused = false; attachMouseTest(els);
      showNotice(els, "Mouse Test Mode active — test dwell-click, AAC phrases, prediction & heatmap without a webcam.");
    } else {
      detachMouseTest();
      if (!consentGiven) { enabled = false; hidePointer(els); }
      showNotice(els, `Switched to ${trackMode === "hybrid" ? "Hybrid (Head + Iris — recommended)" : "Iris Only (with auto-hybrid distance guard)"}.`);
    }
    drawCamPreview(els, latestSample);
    updateButtons(els);
  });

  els.consentChk?.addEventListener("change", () => {
    consentGiven = Boolean(els.consentChk.checked);
    if (!consentGiven && trackMode !== "mouse") {
      enabled = false; calibrating = false;
      els.calOverlay?.classList.remove("open");
      hidePointer(els);
      showNotice(els, "Eye Control disabled. Camera data is never stored.");
    } else if (consentGiven) {
      showNotice(els, "Consent confirmed! Click 'Start Camera', then run 6-pt, 9-pt, or 13-pt TPS calibration.");
    }
    updateButtons(els);
  });

  els.btnToggle.addEventListener("click", () => {
    if (!consentGiven && trackMode !== "mouse") return;
    enabled = !enabled; paused = false;
    fallbackFilter.reset(); dwell.reset(); blinkGuard.reset(); scrollInertia.reset();
    worker?.postMessage({ type: "resetFilter" });
    if (trackMode === "mouse" && enabled) attachMouseTest(els); else detachMouseTest();
    if (!enabled) { hidePointer(els); showNotice(els, "Eye Control turned off."); }
    else showNotice(els, calibrator.isCalibrated() || trackMode === "mouse"
      ? "Eye Control LIVE LOCK active. Press Escape to pause or Space to resume."
      : "Eye Control active (uncalibrated). Run 6-pt or 9-pt TPS calibration for best accuracy.");
    updateButtons(els);
  });

  els.btnPause?.addEventListener("click", () => {
    if (!enabled) return;
    if (paused) {
      paused = false;
      trackingLostSince = null;
      fallbackFilter.reset(); dwell.reset(); blinkGuard.reset(); scrollInertia.reset();
      worker?.postMessage({ type: "resetFilter" });
      showNotice(els, "Eye Control resumed.");
    } else {
      pauseAssistant(els, "Paused by user.");
    }
    updateButtons(els);
  });

  els.btnCal6?.addEventListener("click", () => startCalibration(els, 6));
  els.btnCal9?.addEventListener("click", () => startCalibration(els, 9));
  els.btnCal13?.addEventListener("click", () => startCalibration(els, 13));
  els.calCancel?.addEventListener("click", () => {
    calibrating = false; els.calOverlay?.classList.remove("open");
    showNotice(els, "Calibration canceled.");
    syncStatusBadge(els);
  });

  els.btnResetCal?.addEventListener("click", () => {
    askConfirmation(els, "Reset saved anonymized calibration profile?", () => {
      calibrator.reset();
      clearLocalCalibrationProfile();
      worker?.postMessage({ type: "resetCalibration" });
      baselineSamples = [];
      baseline = { x: 0.5, y: 0.5, set: false };
      accuracyGateOverride = false;
      gazeTrail = [];
      if (els.calQuality) els.calQuality.textContent = "Uncalibrated";
      if (els.calError) els.calError.textContent = "—";
      if (els.calModel) els.calModel.textContent = "—";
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
    if (!txt) { showNotice(els, "Type a message or pick an AAC Quick Phrase first."); return; }
    speakLocally(els, txt);
    showNotice(els, "Speaking message locally via Web Speech API.");
    logEcAction(`Spoke "${txt.slice(0, 32)}"`);
  });
  els.btnStartCamFromEc?.addEventListener("click", () => {
    const stopBtn = $("btnStopLive");
    const camRunning = Boolean(stopBtn && !stopBtn.disabled);
    if (camRunning) {
      stopBtn.click();
      hidePointer(els);
      if (enabled && trackMode !== "mouse") pauseAssistant(els, "Camera stopped — webcam released.");
      else showNotice(els, "Camera stopped — webcam released.");
      return;
    }
    $("btnStartLive")?.click();
    showNotice(els, "Starting local webcam & 478-landmark tracker...");
  });

  const syncSliders = () => {
    if (els.valSens && els.rngSens) els.valSens.textContent = `${parseFloat(els.rngSens.value).toFixed(1)}×`;
    if (els.valSmooth && els.rngSmooth) els.valSmooth.textContent = parseFloat(els.rngSmooth.value).toFixed(2);
    if (els.valDwell && els.rngDwell) els.valDwell.textContent = `${els.rngDwell.value} ms`;
  };
  els.rngSens?.addEventListener("input", syncSliders);
  els.rngSmooth?.addEventListener("input", syncSliders);
  els.rngDwell?.addEventListener("input", syncSliders);
  syncSliders();

  els.confirmYes?.addEventListener("click", () => {
    const fn = pendingConfirmAction; closeConfirmation(els); fn?.();
  });
  els.confirmNo?.addEventListener("click", () => closeConfirmation(els));

  // Keyboard & switch fallback (Escape = emergency stop, Space = resume, Alt+1..6 = quick phrases)
  document.addEventListener("keydown", (e) => {
    const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (e.key === "Escape") {
      if (els.confirmModal?.classList.contains("open")) { closeConfirmation(els); return; }
      if (calibrating) {
        calibrating = false; els.calOverlay?.classList.remove("open");
        showNotice(els, "Calibration canceled via Escape."); syncStatusBadge(els); return;
      }
      if (enabled && !paused) pauseAssistant(els, "Emergency pause triggered via Escape.");
    } else if (e.code === "Space" && !inInput && enabled && paused && !calibrating) {
      e.preventDefault();
      paused = false;
      trackingLostSince = null;
      fallbackFilter.reset(); dwell.reset(); blinkGuard.reset(); scrollInertia.reset();
      worker?.postMessage({ type: "resetFilter" });
      showNotice(els, "Eye Control resumed via Space.");
      updateButtons(els);
    } else if (e.altKey && e.key >= "1" && e.key <= "6") {
      const idx = parseInt(e.key, 10) - 1;
      const btns = document.querySelectorAll(".ec-phrase-btn");
      if (btns[idx]) btns[idx].click();
    }
  });

  window.EyeTextGazeStream = {
    onTick(sample) { feedGazeTick(els, sample); },
    onStatus(state, label) {
      if (els.camStatusBadge) setPill(els.camStatusBadge, state, `CAM: ${label}`);
      if (els.btnStartCamFromEc) {
        const active = state === "live" || state === "busy";
        els.btnStartCamFromEc.textContent = active ? "Stop Camera" : "Start Camera";
      }
      if (state === "" && label === "IDLE") {
        trackingLostSince = null;
        if (trackMode !== "mouse") hidePointer(els);
      }
      if (state === "err") {
        hidePointer(els);
        showNotice(els, `Camera error: ${label}. Check permissions or use Mouse Test Mode.`);
      }
    },
  };

  updateButtons(els);
}

initEyeControlUI();
