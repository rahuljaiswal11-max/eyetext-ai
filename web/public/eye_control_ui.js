// Consent-Based Browser-Only Eye-Controlled Computer Assistant MVP
// Reuses safe gaze/blink ticks from tracker.js without storing video,
// identifying people, or reading private screen reflections.

import {
  AdaptiveGazeSmoother,
  BlinkClickGuard,
  DwellController,
  GazeCalibrator,
  clampPointer,
  detectScrollZone,
  getCalibrationTargets,
} from "./gaze_control.js";

const calibrator = new GazeCalibrator();
const smoother = new AdaptiveGazeSmoother();
const dwell = new DwellController({ dwellMs: 1100, cooldownMs: 850 });
const blinkGuard = new BlinkClickGuard({ minMs: 260, maxMs: 950, cooldownMs: 1100 });

// Runtime state
let consentGiven = false;
let enabled = false;
let paused = false;
let trackingLostSince = null;
let calibrating = false;
let calTargets = [];
let calIdx = 0;
let calSamples = [];
let calMode = 5;
let latestSample = null;
let pendingConfirmAction = null;

// DOM refs (resolved once DOM is ready)
const $ = (id) => document.getElementById(id);

function getElements() {
  return {
    consentChk: $("ecConsent"),
    btnToggle: $("ecBtnToggle"),
    btnPause: $("ecBtnPause"),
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
    calQuality: $("ecCalQuality"),
    calError: $("ecCalError"),
    trackConf: $("ecTrackConf"),
    ecFps: $("ecFps"),
    ecLatency: $("ecLatency"),
    notice: $("ecNotice"),
    textOut: $("ecTextOut"),
    keyboard: $("ecKeyboard"),
    pointer: $("ecGazePointer"),
    pointerRing: $("ecDwellRingCircle"),
    calOverlay: $("ecCalOverlay"),
    calDot: $("ecCalDot"),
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
  };
}

const CIRCUMFERENCE = 2 * Math.PI * 22;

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
}

function updateButtons(els) {
  const ready = consentGiven;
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
  if (els.btnCal5) els.btnCal5.disabled = !ready;
  if (els.btnCal9) els.btnCal9.disabled = !ready;
  if (els.btnResetCal) els.btnResetCal.disabled = !calibrator.isCalibrated();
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
  if (key === "SPACE") {
    els.textOut.value += " ";
  } else if (key === "BACK") {
    els.textOut.value = els.textOut.value.slice(0, -1);
  } else if (key === "CLEAR") {
    askConfirmation(els, "Clear all text typed in the Eye Control message box?", () => {
      els.textOut.value = "";
      showNotice(els, "Message box cleared.");
    });
    return;
  } else {
    els.textOut.value += key;
  }
}

function finishCalibration(els) {
  calibrating = false;
  els.calOverlay?.classList.remove("open");
  try {
    const res = calibrator.fit();
    if (els.calQuality) els.calQuality.textContent = res.qualityLabel;
    if (els.calError) els.calError.textContent = `${(res.meanErrorNorm * 100).toFixed(1)}% screen`;
    showNotice(els, `Calibration complete (${res.sampleCount} samples): ${res.qualityLabel}.`);
  } catch (err) {
    showNotice(els, err.message || "Calibration failed — ensure your face is visible and retry.");
  }
  updateButtons(els);
}

function positionCalDot(els, target) {
  if (!els.calDot) return;
  els.calDot.style.left = `${target.x * 100}%`;
  els.calDot.style.top = `${target.y * 100}%`;
  if (els.calPrompt) {
    els.calPrompt.textContent = `Look at the glowing target (${calIdx + 1}/${calTargets.length}) and keep your head steady...`;
  }
  if (els.calProgress) {
    els.calProgress.textContent = `${Math.round(((calIdx) / calTargets.length) * 100)}%`;
  }
}

function startCalibration(els, points) {
  if (!consentGiven) {
    showNotice(els, "Please check the Eye Control consent box first.");
    return;
  }
  if (!latestSample || !latestSample.facePresent) {
    showNotice(els, "Start the camera and keep your face centered before calibrating.");
    return;
  }
  calMode = points;
  calibrator.reset();
  calTargets = getCalibrationTargets(points);
  calIdx = 0;
  calSamples = [];
  calibrating = true;
  paused = true;
  hidePointer(els);
  els.calOverlay?.classList.add("open");
  positionCalDot(els, calTargets[0]);
  showNotice(els, `${points}-point calibration started. Press Escape anytime to cancel.`);
}

function feedGazeTick(els, sample) {
  latestSample = sample;
  if (els.ecFps) els.ecFps.textContent = sample.fps.toFixed(1);
  if (els.ecLatency) els.ecLatency.textContent = `${sample.latencyMs.toFixed(0)} ms`;
  if (els.trackConf) els.trackConf.textContent = sample.facePresent ? `${Math.round(sample.confidence * 100)}%` : "0%";

  // Handle calibration sampling
  if (calibrating) {
    if (!sample.facePresent) {
      if (els.calPrompt) els.calPrompt.textContent = "Face temporarily lost — look back at the camera.";
      return;
    }
    const target = calTargets[calIdx];
    calSamples.push({ gx: sample.gazeX, gy: sample.gazeY });
    if (calSamples.length >= 16) {
      // Average steady fixation samples after skipping initial saccade frames
      const steady = calSamples.slice(5);
      const meanX = steady.reduce((s, p) => s + p.gx, 0) / steady.length;
      const meanY = steady.reduce((s, p) => s + p.gy, 0) / steady.length;
      calibrator.addSample(meanX, meanY, target.x, target.y);
      calSamples = [];
      calIdx++;
      if (calIdx >= calTargets.length) {
        finishCalibration(els);
      } else {
        positionCalDot(els, calTargets[calIdx]);
      }
    }
    return;
  }

  if (!enabled || !consentGiven) return;

  const now = performance.now();
  // Auto-pause on tracking loss (> 1.2s)
  if (!sample.facePresent) {
    if (trackingLostSince === null) trackingLostSince = now;
    if (!paused && now - trackingLostSince > 1200) {
      pauseAssistant(els, "Auto-paused: face tracking lost. Re-align and click Resume.");
    }
    return;
  }
  trackingLostSince = null;
  if (paused) return;

  setPill(els.statusPill, "live", "ACTIVE");

  // Map gaze -> viewport pixels with adaptive smoothing
  const sens = parseFloat(els.rngSens?.value || "1.0");
  const smooth = parseFloat(els.rngSmooth?.value || "0.5");
  const rawPred = calibrator.predict(sample.gazeX, sample.gazeY, sens);
  const smoothed = smoother.update(rawPred.x, rawPred.y, smooth);
  const clamped = clampPointer(
    smoothed.x * window.innerWidth,
    smoothed.y * window.innerHeight,
    window.innerWidth,
    window.innerHeight,
  );

  // Move pointer reticle
  if (els.pointer) {
    els.pointer.classList.add("visible");
    els.pointer.style.left = `${clamped.x}px`;
    els.pointer.style.top = `${clamped.y}px`;
  }

  // Optional hands-free edge scrolling
  if (els.chkScrollZones?.checked) {
    const zone = detectScrollZone(smoothed.y, 0.09);
    if (zone === "up") window.scrollBy({ top: -10, behavior: "instant" });
    else if (zone === "down") window.scrollBy({ top: 10, behavior: "instant" });
  }

  // Hit-test gaze-interactive controls inside the web app
  const el = document.elementFromPoint(clamped.x, clamped.y);
  const target = el?.closest?.("[data-ec-target], button.ec-action, .ec-key");
  const targetId = target ? (target.dataset.ecTarget || target.id || target.textContent) : null;

  document.querySelectorAll(".ec-hover").forEach((n) => n.classList.remove("ec-hover"));
  if (target) target.classList.add("ec-hover");

  // Dwell-to-click
  dwell.dwellMs = parseInt(els.rngDwell?.value || "1100", 10);
  const dState = dwell.update(targetId, now);
  if (els.pointerRing) {
    els.pointerRing.style.strokeDasharray = `${CIRCUMFERENCE}`;
    els.pointerRing.style.strokeDashoffset = `${CIRCUMFERENCE * (1 - dState.progress)}`;
  }
  if (dState.triggered && target) {
    target.click();
    showNotice(els, `Dwell-clicked: ${target.textContent?.trim() || "button"}`);
  }

  // Optional blink-to-click (strict sustained-blink guard)
  if (els.chkBlink?.checked) {
    const bState = blinkGuard.update(sample.avgBlink, now);
    if (bState.triggered && target) {
      target.click();
      showNotice(els, `Blink-clicked (${bState.durationMs.toFixed(0)} ms): ${target.textContent?.trim() || "button"}`);
    }
  }
}

export function initEyeControlUI() {
  const els = getElements();
  if (!els.btnToggle) return;
  buildKeyboard(els);

  els.consentChk?.addEventListener("change", () => {
    consentGiven = Boolean(els.consentChk.checked);
    if (!consentGiven) {
      enabled = false;
      calibrating = false;
      els.calOverlay?.classList.remove("open");
      hidePointer(els);
      setPill(els.statusPill, "", "CONSENT REQUIRED");
      showNotice(els, "Eye Control disabled. Camera data is never stored.");
    } else {
      setPill(els.statusPill, "ready", "OPTED IN");
      showNotice(els, "Consent confirmed. Start the camera and run 5- or 9-point calibration.");
    }
    updateButtons(els);
  });

  els.btnToggle.addEventListener("click", () => {
    if (!consentGiven) return;
    enabled = !enabled;
    paused = false;
    smoother.reset();
    dwell.reset();
    blinkGuard.reset();
    if (!enabled) {
      hidePointer(els);
      setPill(els.statusPill, "ready", "OPTED IN");
      showNotice(els, "Eye Control turned off.");
    } else {
      setPill(els.statusPill, "live", "ACTIVE");
      showNotice(els, "Eye Control active. Press Escape anytime for emergency pause.");
    }
    updateButtons(els);
  });

  els.btnPause?.addEventListener("click", () => {
    if (!enabled) return;
    if (paused) {
      paused = false;
      trackingLostSince = null;
      setPill(els.statusPill, "live", "ACTIVE");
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
      if (els.calQuality) els.calQuality.textContent = "Uncalibrated";
      if (els.calError) els.calError.textContent = "—";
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
    showNotice(els, "Starting local camera stream...");
  });

  // Live slider labels
  const syncSliders = () => {
    if (els.valSens) els.valSens.textContent = `${parseFloat(els.rngSens.value).toFixed(1)}×`;
    if (els.valSmooth) els.valSmooth.textContent = parseFloat(els.rngSmooth.value).toFixed(2);
    if (els.valDwell) els.valDwell.textContent = `${els.rngDwell.value} ms`;
  };
  els.rngSens?.addEventListener("input", syncSliders);
  els.rngSmooth?.addEventListener("input", syncSliders);
  els.rngDwell?.addEventListener("input", syncSliders);
  syncSliders();

  // Confirmation modal
  els.confirmYes?.addEventListener("click", () => {
    const fn = pendingConfirmAction;
    closeConfirmation(els);
    fn?.();
  });
  els.confirmNo?.addEventListener("click", () => closeConfirmation(els));

  // Emergency Escape shortcut — immediately cancels calibration or pauses Eye Control
  document.addEventListener("keydown", (e) => {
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
    }
  });

  // Register safe gaze listener for tracker.js
  window.EyeTextGazeStream = {
    onTick(sample) {
      feedGazeTick(els, sample);
    },
  };

  updateButtons(els);
}

initEyeControlUI();
