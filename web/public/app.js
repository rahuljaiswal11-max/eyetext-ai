// Face & Corneal Vision Studio — Tabs, Benchmark Explorer, Glint-Masked Lab, SNR Burst & Real OCR

import {
  enhanceAdaptiveContrast,
  inpaintSpecularHotspots,
  stackBurstFrames,
} from "/cv_math.js";

// Theme toggle (White Dashboard default)
const themeBtn = document.getElementById("btnTheme");
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  if (themeBtn) themeBtn.textContent = theme === "dark" ? "☀️ White" : "🌙 Dark";
  try { localStorage.setItem("eyetext_theme", theme); } catch {}
}
let savedTheme = "light";
try { savedTheme = localStorage.getItem("eyetext_theme") || "light"; } catch {}
applyTheme(savedTheme);
themeBtn?.addEventListener("click", () => {
  applyTheme((document.documentElement.getAttribute("data-theme") || "light") === "light" ? "dark" : "light");
});

// Tabs
function switchTab(name) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
}
document.querySelectorAll(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

// Load verified benchmark results
fetch("/media/benchmark_report.json")
  .then((r) => r.json())
  .then((data) => {
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("kpi-refl", (data.reflection_detection_rate * 100).toFixed(1) + "%");
    set("kpi-acc", (data.avg_char_accuracy * 100).toFixed(1) + "%");
    set("kpi-exact", (data.exact_match_rate * 100).toFixed(1) + "%");
    set("kpi-fp", (data.false_positive_rate * 100).toFixed(1) + "%");
    set("kpi-cer", (data.avg_cer * 100).toFixed(1) + "%");

    const tabsEl = document.getElementById("caseTabs");
    const imgEl = document.getElementById("caseImg");
    const metaEl = document.getElementById("caseMeta");
    const tbody = document.getElementById("benchBody");

    function showCase(idx) {
      const c = data.results[idx];
      document.querySelectorAll(".case-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
      imgEl.src = `/strips/${c.filename.replace(/\.png$/, "")}.png`;
      metaEl.textContent = `${c.filename} • GT: ${c.ground_truth || "<EMPTY>"} • Prediction: ${c.prediction || "<NONE>"} • Conf: ${c.confidence.toFixed(1)}% • Variant: ${c.variant}`;
    }

    data.results.forEach((c, idx) => {
      const b = document.createElement("button");
      b.className = "case-btn";
      b.textContent = c.filename.replace(/\.png$/, "");
      b.onclick = () => showCase(idx);
      tabsEl.appendChild(b);

      const tr = document.createElement("tr");
      const badge = c.exact_match ? `<span class="badge ok">YES</span>` : `<span class="badge warn">NO</span>`;
      tr.innerHTML =
        `<td>${c.filename}</td><td>${c.difficulty}</td>` +
        `<td>${c.ground_truth || "<em>&lt;EMPTY&gt;</em>"}</td>` +
        `<td><strong>${c.prediction || "<em>&lt;NONE&gt;</em>"}</strong></td>` +
        `<td>${c.confidence.toFixed(1)}%</td>` +
        `<td>${(c.char_accuracy * 100).toFixed(1)}%</td>` +
        `<td>${badge}</td><td>${c.latency_ms.toFixed(0)} ms</td>`;
      tbody.appendChild(tr);
    });
    showCase(0);
  })
  .catch(() => {});

// Interactive Corneal Lab
let uploadedImg = null;
let blankMode = false;

const cIn = document.getElementById("cInput"), ctxIn = cIn.getContext("2d");
const cMask = document.getElementById("cMask"), ctxMask = cMask.getContext("2d");
const cUnw = document.getElementById("cUnwarp"), ctxUnw = cUnw.getContext("2d");
const cBin = document.getElementById("cBinary"), ctxBin = cBin.getContext("2d");

function applyRadial(srcData, w, h, k1) {
  const dst = new Uint8ClampedArray(srcData.length);
  const cx = (w - 1) / 2, cy = (h - 1) / 2, norm = Math.max(cx, cy, 1);
  for (let y = 0; y < h; y++) {
    const ny = (y - cy) / norm;
    for (let x = 0; x < w; x++) {
      const nx = (x - cx) / norm;
      const r2 = nx * nx + ny * ny;
      const f = 1 + k1 * r2;
      const sx = Math.round(nx * f * norm + cx);
      const sy = Math.round(ny * f * norm + cy);
      const di = (y * w + x) * 4;
      if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
        const si = (sy * w + sx) * 4;
        dst[di] = srcData[si]; dst[di + 1] = srcData[si + 1]; dst[di + 2] = srcData[si + 2]; dst[di + 3] = 255;
      } else {
        dst[di] = 255; dst[di + 1] = 255; dst[di + 2] = 255; dst[di + 3] = 255;
      }
    }
  }
  return dst;
}

function updateLabSnr(singleSnr, stackedSnr, gainDb) {
  document.getElementById("labSnrVal").textContent = `${gainDb >= 0 ? "+" : ""}${gainDb.toFixed(2)} dB`;
  document.getElementById("labSnrSingle").textContent = `Frame #1 SNR: ${singleSnr.toFixed(2)} dB`;
  document.getElementById("labSnrStacked").textContent = `6× Stack SNR: ${stackedSnr.toFixed(2)} dB`;
  document.getElementById("labSnrFill").style.width = `${Math.max(0, Math.min(100, (gainDb / 10) * 100))}%`;
}

function renderLab(overrideUnwarpRgba = null) {
  const w = cIn.width, h = cIn.height;
  const k1 = parseFloat(document.getElementById("rngK1").value);
  const dist = parseFloat(document.getElementById("rngDist").value);
  const thresh = parseInt(document.getElementById("rngThresh").value, 10);
  const useInpaint = document.getElementById("chkGlintInpaint").checked;
  const useClahe = document.getElementById("chkClahe").checked;
  const mirrorIn = document.getElementById("chkMirror").checked;
  const unmirror = document.getElementById("chkUnmirror").checked;
  const gate = document.getElementById("chkGate").checked;
  const text = (document.getElementById("labText").value || "AI LAB").toUpperCase();

  document.getElementById("valK1").textContent = k1.toFixed(2);
  document.getElementById("valDist").textContent = dist.toFixed(2);
  document.getElementById("valThresh").textContent = String(thresh);

  ctxIn.clearRect(0, 0, w, h);
  if (uploadedImg) {
    const scale = Math.min(w / uploadedImg.width, h / uploadedImg.height);
    const dw = uploadedImg.width * scale, dh = uploadedImg.height * scale;
    ctxIn.fillStyle = "#0f172a"; ctxIn.fillRect(0, 0, w, h);
    ctxIn.drawImage(uploadedImg, (w - dw) / 2, (h - dh) / 2, dw, dh);
  } else {
    ctxIn.fillStyle = "#3a302d"; ctxIn.fillRect(0, 0, w, h);
    ctxIn.fillStyle = "#9c7c6d"; ctxIn.beginPath(); ctxIn.ellipse(w / 2, h / 2, 168, 108, 0, 0, Math.PI * 2); ctxIn.fill();
    ctxIn.fillStyle = "#e6e4e0"; ctxIn.beginPath(); ctxIn.ellipse(w / 2, h / 2, 138, 76, 0, 0, Math.PI * 2); ctxIn.fill();
    ctxIn.fillStyle = "#2b425c"; ctxIn.beginPath(); ctxIn.arc(w / 2, h / 2, 62, 0, Math.PI * 2); ctxIn.fill();
    ctxIn.fillStyle = "#0f1014"; ctxIn.beginPath(); ctxIn.arc(w / 2, h / 2, 26, 0, Math.PI * 2); ctxIn.fill();

    const pw = 108, ph = 56;
    const off = document.createElement("canvas"); off.width = pw; off.height = ph;
    const octx = off.getContext("2d");
    octx.fillStyle = "#f2f4f8"; octx.fillRect(0, 0, pw, ph);
    if (!blankMode) {
      octx.save();
      if (mirrorIn) { octx.translate(pw, 0); octx.scale(-1, 1); }
      octx.fillStyle = "#303642"; octx.font = "bold 20px sans-serif";
      octx.textAlign = "center"; octx.textBaseline = "middle";
      octx.fillText(text, pw / 2, ph / 2 + 1, pw - 14);
      octx.restore();
      // Tiny saturated pinpoint glint to demonstrate glint masking/inpainting
      octx.fillStyle = "#ffffff";
      octx.fillRect(pw / 2 - 22, ph / 2 - 12, 3, 3);
    }
    const rawPatch = octx.getImageData(0, 0, pw, ph);
    const warped = applyRadial(rawPatch.data, pw, ph, dist);
    octx.putImageData(new ImageData(warped, pw, ph), 0, 0);
    ctxIn.save();
    ctxIn.beginPath(); ctxIn.ellipse(w / 2, h / 2 - 4, pw * 0.48, ph * 0.46, 0, 0, Math.PI * 2); ctxIn.clip();
    ctxIn.drawImage(off, w / 2 - pw / 2, h / 2 - ph / 2 - 4);
    ctxIn.restore();
  }

  const srcImg = ctxIn.getImageData(0, 0, w, h);
  const maskImg = ctxMask.createImageData(w, h);
  let minX = w, maxX = 0, minY = h, maxY = 0, activeCount = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const lum = 0.299 * srcImg.data[i] + 0.587 * srcImg.data[i + 1] + 0.114 * srcImg.data[i + 2];
      const dx = x - w / 2, dy = y - h / 2;
      const inIris = uploadedImg ? (Math.abs(dx) < w * 0.42 && Math.abs(dy) < h * 0.38) : (dx * dx + dy * dy <= 58 * 58);
      if (inIris && lum >= thresh) {
        maskImg.data[i] = 255; maskImg.data[i + 1] = 23; maskImg.data[i + 2] = 68; maskImg.data[i + 3] = 255;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        activeCount++;
      } else {
        maskImg.data[i] = srcImg.data[i] * 0.28;
        maskImg.data[i + 1] = srcImg.data[i + 1] * 0.28;
        maskImg.data[i + 2] = srcImg.data[i + 2] * 0.28;
        maskImg.data[i + 3] = 255;
      }
    }
  }
  ctxMask.putImageData(maskImg, 0, 0);

  if (activeCount < 60 || maxX <= minX || maxY <= minY) {
    ctxUnw.fillStyle = "#f1f5f9"; ctxUnw.fillRect(0, 0, w, h);
    ctxBin.fillStyle = "#ffffff"; ctxBin.fillRect(0, 0, w, h);
    document.getElementById("labStatus").textContent = "No bright reflection patch detected at this threshold.";
    return;
  }

  let unwData;
  if (overrideUnwarpRgba) {
    unwData = overrideUnwarpRgba;
  } else {
    const pad = 10;
    const cx1 = Math.max(0, minX - pad), cy1 = Math.max(0, minY - pad);
    const cw = Math.min(w - cx1, (maxX - minX) + pad * 2), ch = Math.min(h - cy1, (maxY - minY) + pad * 2);
    ctxUnw.fillStyle = "#ffffff"; ctxUnw.fillRect(0, 0, w, h);
    ctxUnw.save();
    if (unmirror) { ctxUnw.translate(w, 0); ctxUnw.scale(-1, 1); }
    const sc = Math.min((w - 28) / cw, (h - 28) / ch);
    ctxUnw.drawImage(cIn, cx1, cy1, cw, ch, (w - cw * sc) / 2, (h - ch * sc) / 2, cw * sc, ch * sc);
    ctxUnw.restore();

    const preUnw = ctxUnw.getImageData(0, 0, w, h);
    unwData = applyRadial(preUnw.data, w, h, k1);
    if (useInpaint) unwData = inpaintSpecularHotspots(unwData, w, h, 251);
    if (useClahe) unwData = enhanceAdaptiveContrast(unwData, w, h, 1.35);
  }
  ctxUnw.putImageData(new ImageData(unwData, w, h), 0, 0);

  const lums = [];
  for (let i = 0; i < unwData.length; i += 4) {
    const l = 0.299 * unwData[i] + 0.587 * unwData[i + 1] + 0.114 * unwData[i + 2];
    if (l < 248) lums.push(l);
  }
  const minL = lums.length ? Math.min(...lums) : 255;
  const maxL = lums.length ? Math.max(...lums) : 255;
  const span = maxL - minL;
  const binImg = ctxBin.createImageData(w, h);
  if (gate && span < 45) {
    binImg.data.fill(255);
    document.getElementById("labStatus").textContent = `Blank-glint gate triggered (contrast span ${span.toFixed(0)} < 45) → Rejected cleanly.`;
  } else {
    const cut = minL + span * 0.52;
    for (let i = 0; i < unwData.length; i += 4) {
      const l = 0.299 * unwData[i] + 0.587 * unwData[i + 1] + 0.114 * unwData[i + 2];
      const v = l <= cut ? 0 : 255;
      binImg.data[i] = v; binImg.data[i + 1] = v; binImg.data[i + 2] = v; binImg.data[i + 3] = 255;
    }
    document.getElementById("labStatus").textContent = `Reflection isolated (${activeCount} px) • Span: ${span.toFixed(0)} • Glint Inpaint: ${useInpaint ? "ON" : "OFF"} • CLAHE: ${useClahe ? "ON" : "OFF"}`;
  }
  ctxBin.putImageData(binImg, 0, 0);
}

// Simulate 6-frame noisy burst stack in Corneal Lab and compute real SNR gain (+dB)
document.getElementById("btnLabBurst").onclick = () => {
  renderLab();
  const w = cUnw.width, h = cUnw.height;
  const base = ctxUnw.getImageData(0, 0, w, h).data;
  const frames = [];
  for (let f = 0; f < 6; f++) {
    const noisy = new Uint8ClampedArray(base.length);
    for (let i = 0; i < base.length; i += 4) {
      const n = (Math.random() - 0.5) * 26;
      noisy[i] = Math.max(0, Math.min(255, base[i] + n));
      noisy[i + 1] = Math.max(0, Math.min(255, base[i + 1] + n));
      noisy[i + 2] = Math.max(0, Math.min(255, base[i + 2] + n));
      noisy[i + 3] = 255;
    }
    frames.push(noisy);
  }
  const result = stackBurstFrames(frames, w, h, {
    inpaint: document.getElementById("chkGlintInpaint").checked,
    sharpenAmount: document.getElementById("chkClahe").checked ? 1.35 : 0,
  });
  updateLabSnr(result.singleSnrDb, result.stackedSnrDb, result.snrGainDb);
  renderLab(result.enhanced);
  document.getElementById("labStatus").textContent =
    `6× Burst Stacked • SNR: ${result.singleSnrDb.toFixed(1)} → ${result.stackedSnrDb.toFixed(1)} dB (+${result.snrGainDb.toFixed(2)} dB gain)`;
};

// Lazy-loaded real on-device OCR
let ocrScriptLoaded = false;
function loadOcrScript() {
  if (ocrScriptLoaded && window.Tesseract) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js";
    s.onload = () => { ocrScriptLoaded = true; resolve(); };
    s.onerror = () => reject(new Error("Could not load OCR engine."));
    document.head.appendChild(s);
  });
}

function normalizeAllCapsHomoglyphs(text) {
  if (!text || !/[A-Z]/.test(text)) return text;
  const hasOtherLower = /[a-km-z]/.test(text);
  return !hasOtherLower && text.includes("l") ? text.replace(/l/g, "I") : text;
}

const ocrOutText = document.getElementById("ocrOutText");
const ocrOutMeta = document.getElementById("ocrOutMeta");
const ocrPill = document.getElementById("ocrStatusPill");
const btnOcr = document.getElementById("btnRunRealOcr");

function setOcrPill(cls, label) {
  ocrPill.className = "status-pill" + (cls ? " " + cls : "");
  ocrPill.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
}

btnOcr.onclick = async () => {
  btnOcr.disabled = true;
  setOcrPill("busy", "READING...");
  const t0 = performance.now();
  try {
    await loadOcrScript();
    const res = await window.Tesseract.recognize(cBin, "eng", {
      tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ",
      tessedit_pageseg_mode: "7",
    });
    const raw = (res.data.text || "").trim().replace(/\s+/g, " ");
    const text = normalizeAllCapsHomoglyphs(raw);
    const conf = typeof res.data.confidence === "number" ? res.data.confidence : 0;
    const ms = Math.round(performance.now() - t0);
    if (text && conf >= 40) {
      ocrOutText.textContent = text;
      setOcrPill("ready", `${conf.toFixed(0)}% CONF`);
      ocrOutMeta.textContent = `Real on-device OCR completed in ${ms} ms • Confidence: ${conf.toFixed(1)}%`;
    } else {
      ocrOutText.textContent = "(no confident text)";
      setOcrPill("", "REJECTED");
      ocrOutMeta.textContent = `Completed in ${ms} ms • Raw: "${text || "empty"}" (${conf.toFixed(1)}% confidence).`;
    }
  } catch (err) {
    setOcrPill("err", "ERROR");
    ocrOutMeta.textContent = err.message || "OCR failed.";
  } finally {
    btnOcr.disabled = false;
  }
};

["labText", "rngK1", "rngDist", "rngThresh", "chkGlintInpaint", "chkClahe", "chkMirror", "chkUnmirror", "chkGate"].forEach((id) => {
  document.getElementById(id).addEventListener("input", () => renderLab());
});
document.getElementById("btnSynthetic").onclick = () => { uploadedImg = null; blankMode = false; renderLab(); };
document.getElementById("btnBlank").onclick = () => { uploadedImg = null; blankMode = true; renderLab(); };
document.getElementById("uploadEye").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    const img = new Image();
    img.onload = () => { uploadedImg = img; renderLab(); };
    img.src = ev.target.result;
  };
  reader.readAsDataURL(file);
});
document.getElementById("btnDownloadBinary").onclick = () => {
  const a = document.createElement("a");
  a.download = "corneal_ocr_binary.png";
  a.href = cBin.toDataURL("image/png");
  a.click();
};

window.EyeTextBridge = {
  loadOcrEngine: loadOcrScript,
  normalizeAllCapsHomoglyphs,
  inspectEyeDataUrl(dataUrl, label) {
    const img = new Image();
    img.onload = () => {
      uploadedImg = img; blankMode = false;
      document.getElementById("rngThresh").value = "170";
      switchTab("lab");
      renderLab();
      document.getElementById("labStatus").textContent = `Loaded live ${label} (${img.width}×${img.height} px) from tracker.`;
    };
    img.src = dataUrl;
  },
};

renderLab();
