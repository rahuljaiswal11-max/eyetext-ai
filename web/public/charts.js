// High-DPI Interactive Visualization Engine (Apache ECharts 5 CDN + Canvas fallback)
// Automatically syncs with Light/Dark theme and resizes smoothly across viewports.

let echartsLoadPromise = null;
const instances = new Map();

function isDarkTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function getPalette() {
  const dark = isDarkTheme();
  return {
    dark,
    text: dark ? "#e2e8f0" : "#0f172a",
    muted: dark ? "#94a3b8" : "#475569",
    grid: dark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.09)",
    bg: dark ? "transparent" : "transparent",
    panel: dark ? "#0d131d" : "#f8fafc",
    tooltipBg: dark ? "rgba(15,23,42,0.95)" : "rgba(255,255,255,0.96)",
    tooltipBorder: dark ? "rgba(255,42,42,0.4)" : "#cbd5e1",
    red: dark ? "#ff2a2a" : "#dc2626",
    cyan: dark ? "#38c6f4" : "#0284c7",
    green: dark ? "#34d399" : "#059669",
    amber: dark ? "#f5b95b" : "#d97706",
    violet: dark ? "#a78bfa" : "#6d28d9",
  };
}

/** Lazily load Apache ECharts 5 from CDN; resolves null if offline/blocked. */
export function ensureECharts() {
  if (window.echarts) return Promise.resolve(window.echarts);
  if (echartsLoadPromise) return echartsLoadPromise;
  echartsLoadPromise = new Promise((resolve) => {
    const s = document.createElement("script");
    s.src = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js";
    s.async = true;
    const timer = setTimeout(() => resolve(null), 5000);
    s.onload = () => {
      clearTimeout(timer);
      resolve(window.echarts || null);
    };
    s.onerror = () => {
      clearTimeout(timer);
      resolve(null);
    };
    document.head.appendChild(s);
  });
  return echartsLoadPromise;
}

function getOrCreateChart(el, key) {
  if (!el || !window.echarts) return null;
  const existing = instances.get(key);
  if (existing && existing.getDom() === el) return existing;
  if (existing) existing.dispose();
  const inst = window.echarts.init(el, null, { renderer: "canvas" });
  instances.set(key, inst);
  return inst;
}

export function resizeAllCharts() {
  instances.forEach((inst) => {
    try { inst.resize(); } catch {}
  });
}

window.addEventListener("resize", () => resizeAllCharts());

// Fallback simple high-DPI canvas renderer when ECharts CDN isn't available yet
function ensureFallbackCanvas(el) {
  if (!el) return null;
  let cvs = el.querySelector("canvas.fb-chart");
  if (!cvs) {
    cvs = document.createElement("canvas");
    cvs.className = "fb-chart";
    cvs.style.width = "100%";
    cvs.style.height = "100%";
    cvs.style.display = "block";
    el.innerHTML = "";
    el.appendChild(cvs);
  }
  const rect = el.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || 400));
  const h = Math.max(120, Math.round(rect.height || 180));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (cvs.width !== w * dpr || cvs.height !== h * dpr) {
    cvs.width = w * dpr;
    cvs.height = h * dpr;
  }
  const ctx = cvs.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawFallbackLines(el, series, label = "") {
  const fb = ensureFallbackCanvas(el);
  if (!fb) return;
  const { ctx, w, h } = fb;
  const p = getPalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.panel;
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = p.grid;
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const gy = (h * i) / 4;
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }
  series.forEach((s) => {
    const pts = s.data || [];
    if (pts.length < 2) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = (i / Math.max(1, pts.length - 1)) * (w - 16) + 8;
      const y = h - 10 - Math.max(0, Math.min(1, v / (s.max || 1))) * (h - 22);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  if (label) {
    ctx.fillStyle = p.muted;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(label, 10, 18);
  }
}

function drawFallbackBars(el, labels, values, color, unit = "%") {
  const fb = ensureFallbackCanvas(el);
  if (!fb) return;
  const { ctx, w, h } = fb;
  const p = getPalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.panel;
  ctx.fillRect(0, 0, w, h);
  if (!values.length) return;
  const maxVal = Math.max(1, ...values);
  const padL = 12, padB = 26, padT = 16;
  const bw = (w - padL * 2) / values.length;
  values.forEach((v, i) => {
    const bh = (v / maxVal) * (h - padB - padT);
    const x = padL + i * bw + 3;
    const y = h - padB - bh;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, Math.max(4, bw - 6), bh);
    ctx.fillStyle = p.muted;
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText((labels[i] || "").slice(0, 6), x, h - 10);
    ctx.fillText(`${v.toFixed(0)}${unit}`, x, Math.max(11, y - 3));
  });
}

function drawFallbackHistogram(el, bins, threshIdx = -1) {
  const fb = ensureFallbackCanvas(el);
  if (!fb) return;
  const { ctx, w, h } = fb;
  const p = getPalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.panel;
  ctx.fillRect(0, 0, w, h);
  const maxV = Math.max(1, ...bins);
  const bw = w / Math.max(1, bins.length);
  bins.forEach((v, i) => {
    const bh = (v / maxV) * (h - 20);
    ctx.fillStyle = i >= bins.length - 2 ? p.red : (i === threshIdx ? p.amber : p.cyan);
    ctx.fillRect(i * bw, h - 14 - bh, Math.max(1, bw - 1), bh);
  });
  ctx.fillStyle = p.muted;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText("0 (Dark)", 6, h - 3);
  ctx.fillText("255 (Glint)", w - 68, h - 3);
}

/** 1. Live Tracker Multi-Series Real-Time Telemetry Chart */
export function renderTelemetryChart(el, history) {
  if (!el) return;
  const p = getPalette();
  const labels = history.map((_, i) => String(i + 1));
  const series = [
    { name: "Smile %", color: p.red, data: history.map((h) => Number((h.smile * 100).toFixed(1))), max: 100 },
    { name: "Blink %", color: p.cyan, data: history.map((h) => Number((h.blink * 100).toFixed(1))), max: 100 },
    { name: "Jaw %", color: p.amber, data: history.map((h) => Number((h.jaw * 100).toFixed(1))), max: 100 },
    { name: "Sharpness %", color: p.violet, data: history.map((h) => Number((h.sharp * 100).toFixed(1))), max: 100 },
  ];

  const ec = getOrCreateChart(el, "telemetry");
  if (!ec) {
    drawFallbackLines(el, series, history.length < 2 ? "Start camera to stream live telemetry..." : "Live Telemetry (Smile / Blink / Jaw / Sharpness)");
    return;
  }
  ec.setOption({
    animation: false,
    backgroundColor: "transparent",
    tooltip: {
      trigger: "axis",
      backgroundColor: p.tooltipBg,
      borderColor: p.tooltipBorder,
      textStyle: { color: p.text, fontSize: 11 },
    },
    legend: {
      top: 0,
      textStyle: { color: p.muted, fontSize: 10.5 },
      itemWidth: 12,
      itemHeight: 8,
    },
    grid: { left: 34, right: 12, top: 28, bottom: 20 },
    xAxis: {
      type: "category",
      boundaryGap: false,
      data: labels.length ? labels : ["1", "2", "3", "4", "5"],
      axisLine: { lineStyle: { color: p.grid } },
      axisLabel: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      splitNumber: 4,
      axisLabel: { color: p.muted, fontSize: 10, formatter: "{value}%" },
      splitLine: { lineStyle: { color: p.grid } },
    },
    graphic: history.length < 2 ? [{
      type: "text",
      left: "center",
      top: "52%",
      style: { text: "Awaiting live camera frames — chart streams in real time", fill: p.muted, font: "12px sans-serif" },
    }] : [],
    series: series.map((s) => ({
      name: s.name,
      type: "line",
      smooth: true,
      showSymbol: false,
      data: s.data,
      lineStyle: { width: 2, color: s.color },
      itemStyle: { color: s.color },
      areaStyle: { opacity: 0.08, color: s.color },
    })),
  }, { notMerge: true });
}

/** 2. Live Tracker Biometric Balance Radar Chart */
export function renderBioRadarChart(el, metrics = {}) {
  if (!el) return;
  const p = getPalette();
  const vals = [
    Math.min(100, Math.max(0, Number(metrics.symmetry || 0))),
    Math.min(100, Math.max(0, Number(metrics.sharpNorm || 0))),
    Math.min(100, Math.max(0, Number(metrics.lightNorm || 0))),
    Math.min(100, Math.max(0, Number(metrics.poseScore || 0))),
    Math.min(100, Math.max(0, Number(metrics.eyeOpen || 0))),
    Math.min(100, Math.max(0, Number(metrics.distScore || 0))),
  ];

  const ec = getOrCreateChart(el, "bioRadar");
  if (!ec) {
    drawFallbackBars(el, ["SYM", "SHP", "LGT", "POS", "EYE", "DST"], vals, p.red, "%");
    return;
  }
  ec.setOption({
    animationDurationUpdate: 150,
    backgroundColor: "transparent",
    tooltip: { backgroundColor: p.tooltipBg, borderColor: p.tooltipBorder, textStyle: { color: p.text, fontSize: 11 } },
    radar: {
      radius: "66%",
      indicator: [
        { name: "Symmetry", max: 100 },
        { name: "Focus", max: 100 },
        { name: "Lighting", max: 100 },
        { name: "Head Align", max: 100 },
        { name: "Eye Open", max: 100 },
        { name: "OCR Range", max: 100 },
      ],
      axisName: { color: p.muted, fontSize: 10 },
      splitArea: { areaStyle: { color: [p.dark ? "rgba(255,255,255,0.02)" : "rgba(15,23,42,0.02)", "transparent"] } },
      splitLine: { lineStyle: { color: p.grid } },
      axisLine: { lineStyle: { color: p.grid } },
    },
    series: [{
      name: "Live Quality",
      type: "radar",
      data: [{
        value: vals,
        name: "Biometric Readiness",
        areaStyle: { color: p.dark ? "rgba(255,42,42,0.22)" : "rgba(220,38,38,0.16)" },
        lineStyle: { color: p.red, width: 2 },
        itemStyle: { color: p.red },
      }],
    }],
  });
}

/** 3. Corneal Lab SNR Gain vs Frame Count Curve (Theoretical vs Measured) */
export function renderLabSnrCurve(el, measuredGainDb = null, frameCount = 6) {
  if (!el) return;
  const p = getPalette();
  const ns = [1, 2, 4, 6, 8, 12];
  const theo = ns.map((n) => Number((10 * Math.log10(n)).toFixed(2)));
  const measured = ns.map((n) => {
    if (measuredGainDb === null || n === 1) return 0;
    const ratio = Math.log10(n) / Math.log10(Math.max(2, frameCount));
    return Number((measuredGainDb * ratio).toFixed(2));
  });

  const ec = getOrCreateChart(el, "labSnrCurve");
  if (!ec) {
    drawFallbackLines(
      el,
      [
        { color: p.cyan, data: theo, max: 12 },
        { color: p.green, data: measured, max: 12 },
      ],
      measuredGainDb === null ? "Theoretical 10·log10(N) dB (click Burst to measure)" : `Measured 6x Gain: +${measuredGainDb.toFixed(2)} dB`,
    );
    return;
  }
  ec.setOption({
    animation: true,
    backgroundColor: "transparent",
    tooltip: { trigger: "axis", backgroundColor: p.tooltipBg, borderColor: p.tooltipBorder, textStyle: { color: p.text, fontSize: 11 } },
    legend: { top: 0, textStyle: { color: p.muted, fontSize: 10.5 } },
    grid: { left: 40, right: 16, top: 28, bottom: 24 },
    xAxis: {
      type: "category",
      data: ns.map((n) => `${n}x`),
      axisLabel: { color: p.muted, fontSize: 10 },
      axisLine: { lineStyle: { color: p.grid } },
    },
    yAxis: {
      type: "value",
      name: "dB",
      nameTextStyle: { color: p.muted, fontSize: 10 },
      axisLabel: { color: p.muted, fontSize: 10, formatter: "+{value}" },
      splitLine: { lineStyle: { color: p.grid } },
    },
    series: [
      {
        name: "Theoretical (10·log₁₀N)",
        type: "line",
        smooth: true,
        data: theo,
        lineStyle: { color: p.cyan, type: "dashed", width: 2 },
        itemStyle: { color: p.cyan },
      },
      {
        name: measuredGainDb !== null ? "Measured Burst Gain" : "Run 6× Burst to Measure",
        type: "line",
        smooth: true,
        data: measuredGainDb !== null ? measured : [],
        lineStyle: { color: p.green, width: 2.5 },
        itemStyle: { color: p.green },
        areaStyle: { color: p.green, opacity: 0.14 },
      },
    ],
  }, { notMerge: true });
}

/** 4. Corneal Lab Luminance Histogram (Threshold & Glint Saturation Visualization) */
export function renderLabHistogram(el, rgba, thresh = 155) {
  if (!el || !rgba) return;
  const p = getPalette();
  const numBins = 32;
  const bins = new Array(numBins).fill(0);
  for (let i = 0; i < rgba.length; i += 4) {
    const lum = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
    const b = Math.min(numBins - 1, Math.floor((lum / 256) * numBins));
    bins[b]++;
  }
  const threshIdx = Math.min(numBins - 1, Math.floor((thresh / 256) * numBins));
  const ec = getOrCreateChart(el, "labHist");
  if (!ec) {
    drawFallbackHistogram(el, bins, threshIdx);
    return;
  }
  ec.setOption({
    animation: false,
    backgroundColor: "transparent",
    tooltip: { trigger: "axis", backgroundColor: p.tooltipBg, borderColor: p.tooltipBorder, textStyle: { color: p.text, fontSize: 11 } },
    grid: { left: 36, right: 12, top: 20, bottom: 24 },
    xAxis: {
      type: "category",
      data: bins.map((_, i) => String(i * 8)),
      axisLabel: { color: p.muted, fontSize: 9.5, interval: 7 },
      axisLine: { lineStyle: { color: p.grid } },
    },
    yAxis: {
      type: "value",
      axisLabel: { show: false },
      splitLine: { lineStyle: { color: p.grid } },
    },
    series: [{
      name: "Pixels",
      type: "bar",
      data: bins.map((v, i) => ({
        value: v,
        itemStyle: { color: i >= numBins - 1 ? p.red : (i === threshIdx ? p.amber : p.cyan) },
      })),
      barCategoryGap: "8%",
    }],
  }, { notMerge: true });
}

/** 5. Benchmark Grouped Bar Chart (Char Accuracy, Confidence, CER) */
export function renderBenchBarChart(el, results, key = "benchInd") {
  if (!el || !results?.length) return;
  const p = getPalette();
  const labels = results.map((r) => r.filename.replace(/\.png$/, "").replace(/^(ind_)?\d+_/, ""));
  const accs = results.map((r) => Number(((r.char_accuracy ?? 0) * 100).toFixed(1)));
  const confs = results.map((r) => Number((r.confidence ?? 0).toFixed(1)));
  const cers = results.map((r) => Number(((r.cer ?? 0) * 100).toFixed(1)));

  const ec = getOrCreateChart(el, key);
  if (!ec) {
    drawFallbackBars(el, labels, accs, p.green, "%");
    return;
  }
  ec.setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, backgroundColor: p.tooltipBg, borderColor: p.tooltipBorder, textStyle: { color: p.text, fontSize: 11 } },
    legend: { top: 0, textStyle: { color: p.muted, fontSize: 11 } },
    grid: { left: 40, right: 14, top: 32, bottom: 52 },
    xAxis: {
      type: "category",
      data: labels,
      axisLabel: { color: p.muted, fontSize: 9.5, rotate: 28 },
      axisLine: { lineStyle: { color: p.grid } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { color: p.muted, fontSize: 10, formatter: "{value}%" },
      splitLine: { lineStyle: { color: p.grid } },
    },
    series: [
      { name: "Char Accuracy %", type: "bar", data: accs, itemStyle: { color: p.green, borderRadius: [4, 4, 0, 0] } },
      { name: "Confidence %", type: "bar", data: confs, itemStyle: { color: p.cyan, borderRadius: [4, 4, 0, 0] } },
      { name: "CER (Error) %", type: "bar", data: cers, itemStyle: { color: p.red, borderRadius: [4, 4, 0, 0] } },
    ],
  }, { notMerge: true });
}

/** 6. Benchmark Latency vs Confidence Scatter Chart */
export function renderBenchScatterChart(el, results) {
  if (!el || !results?.length) return;
  const p = getPalette();
  const pts = results.map((r) => ({
    name: r.filename,
    value: [Number((r.latency_ms || 0).toFixed(0)), Number((r.confidence || 0).toFixed(1))],
    itemStyle: {
      color: r.exact_match ? p.green : (!r.accepted ? p.amber : p.red),
    },
  }));

  const ec = getOrCreateChart(el, "benchScatter");
  if (!ec) {
    drawFallbackBars(
      el,
      results.map((r) => r.filename.slice(0, 6)),
      results.map((r) => Number(r.latency_ms || 0)),
      p.cyan,
      "ms",
    );
    return;
  }
  ec.setOption({
    backgroundColor: "transparent",
    tooltip: {
      trigger: "item",
      backgroundColor: p.tooltipBg,
      borderColor: p.tooltipBorder,
      textStyle: { color: p.text, fontSize: 11 },
      formatter: (d) => `<strong>${d.data.name}</strong><br/>Latency: ${d.data.value[0]} ms<br/>Confidence: ${d.data.value[1]}%`,
    },
    grid: { left: 46, right: 16, top: 24, bottom: 38 },
    xAxis: {
      type: "value",
      name: "Latency (ms)",
      nameLocation: "middle",
      nameGap: 24,
      nameTextStyle: { color: p.muted, fontSize: 10 },
      axisLabel: { color: p.muted, fontSize: 10 },
      splitLine: { lineStyle: { color: p.grid } },
    },
    yAxis: {
      type: "value",
      name: "Conf %",
      min: 0,
      max: 100,
      nameTextStyle: { color: p.muted, fontSize: 10 },
      axisLabel: { color: p.muted, fontSize: 10 },
      splitLine: { lineStyle: { color: p.grid } },
    },
    series: [{
      type: "scatter",
      symbolSize: 14,
      data: pts,
    }],
  }, { notMerge: true });
}

/** 7. Eye Control Confidence & Eye-Openness Live Sparkline */
export function renderEcSparkline(el, confHistory) {
  if (!el) return;
  const p = getPalette();
  const ec = getOrCreateChart(el, "ecSpark");
  const series = [
    { name: "Track Conf %", color: p.cyan, data: confHistory.map((h) => Math.round(h.conf * 100)), max: 100 },
    { name: "Eye Open %", color: p.green, data: confHistory.map((h) => Math.round((1 - h.blink) * 100)), max: 100 },
  ];
  if (!ec) {
    drawFallbackLines(el, series, confHistory.length < 2 ? "Tracking confidence & eye openness" : "");
    return;
  }
  ec.setOption({
    animation: false,
    backgroundColor: "transparent",
    legend: { top: 0, textStyle: { color: p.muted, fontSize: 10 }, itemWidth: 10, itemHeight: 6 },
    grid: { left: 34, right: 8, top: 24, bottom: 14 },
    xAxis: { type: "category", show: false, data: confHistory.map((_, i) => i) },
    yAxis: { type: "value", min: 0, max: 100, splitNumber: 2, axisLabel: { color: p.muted, fontSize: 9.5, formatter: "{value}%" }, splitLine: { lineStyle: { color: p.grid } } },
    series: series.map((s) => ({
      name: s.name,
      type: "line",
      smooth: true,
      showSymbol: false,
      data: s.data,
      lineStyle: { color: s.color, width: 2 },
      areaStyle: { color: s.color, opacity: 0.1 },
    })),
  }, { notMerge: true });
}
