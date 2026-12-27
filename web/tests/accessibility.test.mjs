import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.resolve(__dirname, "../public");
const html = fs.readFileSync(path.join(publicDir, "index.html"), "utf-8");
const css = fs.readFileSync(path.join(publicDir, "styles.css"), "utf-8");

test("All existing tabs are preserved alongside Eye Control and Tutorial", () => {
  for (const tab of ["tracker", "eyecontrol", "lab", "demo", "benchmark", "tutorial", "notebook"]) {
    assert.ok(html.includes(`data-tab="${tab}"`), `Missing nav button for tab: ${tab}`);
    assert.ok(html.includes(`id="tab-${tab}"`), `Missing section pane for tab: ${tab}`);
  }
});

test("Accessibility essentials (ARIA roles, labels, focus-visible, Escape stop) are present", () => {
  assert.ok(html.includes('role="tablist"'));
  assert.ok(html.includes('role="tab"'));
  assert.ok(html.includes('aria-selected="true"'));
  assert.ok(html.includes('aria-live="polite"'));
  assert.ok(html.includes('role="dialog"'));
  assert.ok(html.includes('aria-modal="true"'));
  assert.ok(css.includes(":focus-visible"));
});

test("Consent-first defaults: checkboxes unchecked and Auto-Capture OFF", () => {
  assert.match(html, /<input[^>]*id="ecConsent"[^>]*>/);
  assert.doesNotMatch(html, /<input[^>]*id="ecConsent"[^>]*checked/);
  assert.match(html, /<input[^>]*id="reflConsent"[^>]*>/);
  assert.doesNotMatch(html, /<input[^>]*id="reflConsent"[^>]*checked/);
  assert.doesNotMatch(html, /<input[^>]*id="optAutoCap"[^>]*checked/);
  assert.doesNotMatch(html, /<input[^>]*id="ecDwellEnable"[^>]*checked/);
});

test("Transparency notice distinguishes synthetic benchmarks from real-world accuracy", () => {
  assert.ok(html.includes("SYNTHETIC_SIMULATION"));
  assert.ok(html.includes("Do not interpret synthetic scores as 100% real-world accuracy"));
  assert.ok(fs.existsSync(path.join(publicDir, "media", "independent_report.json")));
});

test("All referenced local JS, CSS, and media assets exist", () => {
  for (const rel of ["styles.css", "cv_math.js", "gaze_control.js", "gaze_worker.js", "charts.js", "app.js", "tracker.js", "eye_control_ui.js"]) {
    assert.ok(fs.existsSync(path.join(publicDir, rel)), `Missing public asset: ${rel}`);
  }
});

test("Simplified pure Eye Control cursor controls are wired and removed clutter is absent", () => {
  for (const id of [
    "telemetryEchart",
    "bioRadarEchart",
    "labSnrCurveEchart",
    "labHistEchart",
    "benchBarEchart",
    "benchScatterEchart",
    "indSearch",
    "indFilter",
    "ecConsent",
    "ecTrackMode",
    "ecAutoZoom",
    "ecCamPreview",
    "ecGazeCanvas",
    "ecBtnStartCam",
    "ecBtnStopCam",
    "ecBtnToggle",
    "ecBtnPause",
    "ecBtnCal9",
    "ecBtnResetCal",
    "ecCalDotWrap",
    "ecCalDotRing",
    "ecGateBanner",
    "ecSens",
    "ecSmooth",
    "ecAccel",
    "ecDwellEnable",
    "ecDwell",
    "ecEyeLock",
    "ecIpdDist",
    "ecGazeState",
    "ecStep1",
    "ecStep2",
    "ecStep3",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing element #${id}`);
  }

  // Ensure removed AAC / keyboard / simulated features are gone from Eye Control
  for (const removed of [
    "ecKeyboard",
    "ecTextOut",
    "ecPhraseGrid",
    "ecBankTabs",
    "ecPredictRow",
    "ecCustomPhraseInput",
    "ecBtnAddPhrase",
    "ecBtnSpeak",
    "ecBtnCopy",
    "ecBtnUndo",
    "ecBtnRedo",
    "ecBtnScrollUp",
    "ecBtnScrollDown",
    "ecBtnClearText",
    "ecMiniDock",
    "ecScrollTopGuide",
    "ecScrollBotGuide",
    "ecVoiceSel",
    "ecBtnCal6",
    "ecBtnCal13",
    "ecSparkEchart",
    'value="mouse"',
    "Target A",
  ]) {
    assert.ok(!html.includes(removed), `Removed feature still present in index.html: ${removed}`);
  }
  assert.ok(!html.includes("Quallty"), "Found typo 'Quallty'");
});
