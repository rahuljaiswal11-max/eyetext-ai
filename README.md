<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/banner-light.svg" />
  <img src="./assets/banner.svg" alt="EyeText AI — Face & Corneal Vision Studio" width="100%" />
</picture>

<br />

<a href="https://github.com/rahuljaiswal11-max/eyetext-ai">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=15&duration=3200&pause=900&color=38BDF8&center=true&vCenter=true&width=760&height=34&lines=Corneal+reflection+extraction%2C+radial+unwarp+%26+multi-pass+OCR;Synthetic+benchmark%3A+100%25+exact+match+(6%2F6+positive%2C+0%25+FPR);Web+Studio%2C+Windows+Desktop+Eye+Control+%26+Android+CameraX+app;Automated+Python+unittest+%26+Node.js+ES+module+regression+CI" alt="Typing Subtitle" width="100%" />
</a>

<br />

<a href="https://github.com/rahuljaiswal11-max/eyetext-ai/stargazers">
  <img src="https://img.shields.io/github/stars/rahuljaiswal11-max/eyetext-ai?style=for-the-badge&label=STARS&labelColor=0D1117&color=38BDF8" alt="Stars" />
</a>
<a href="https://github.com/rahuljaiswal11-max/eyetext-ai/network/members">
  <img src="https://img.shields.io/github/forks/rahuljaiswal11-max/eyetext-ai?style=for-the-badge&label=FORKS&labelColor=0D1117&color=22D3EE" alt="Forks" />
</a>
<a href="https://github.com/rahuljaiswal11-max/eyetext-ai/actions/workflows/ci.yml">
  <img src="https://img.shields.io/github/actions/workflow/status/rahuljaiswal11-max/eyetext-ai/ci.yml?style=for-the-badge&label=CI_STATUS&labelColor=0D1117&color=818CF8" alt="CI Status" />
</a>
<a href="https://github.com/rahuljaiswal11-max/eyetext-ai/commits/main">
  <img src="https://img.shields.io/github/last-commit/rahuljaiswal11-max/eyetext-ai?style=for-the-badge&label=LAST_COMMIT&labelColor=0D1117&color=38BDF8" alt="Last Commit" />
</a>
<a href="./LICENSE">
  <img src="https://img.shields.io/badge/LICENSE-MIT-09090B?style=for-the-badge&labelColor=0D1117&color=22D3EE" alt="MIT License" />
</a>

<br /><br />

<p align="center">
  <a href="#-pipeline">Pipeline</a> &nbsp;·&nbsp;
  <a href="#-stack">Stack</a> &nbsp;·&nbsp;
  <a href="#-tree">Tree</a> &nbsp;·&nbsp;
  <a href="#-usage">Usage</a> &nbsp;·&nbsp;
  <a href="#-telemetry">Stats &amp; Benchmark</a> &nbsp;·&nbsp;
  <a href="#-android">Android</a> &nbsp;·&nbsp;
  <a href="#-roadmap">Roadmap</a> &nbsp;·&nbsp;
  <a href="#-contributing">Contribute</a>
</p>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg" />
  <img src="./assets/divider.svg" alt="" width="100%" />
</picture>

## <a id="-pipeline"></a>01 // Overview &amp; Pipeline Architecture

Corneal Reflection-Based Text Recognition — a complete multi-platform prototype covering **real eye capture, eye detection, reflection extraction, image reconstruction, multi-pass OCR, CER/WER evaluation benchmarking, Web Studio, Desktop Eye Control, and an Android CameraX + ML Kit app**.

```mermaid
flowchart LR
    classDef obs fill:#0D1117,stroke:#38BDF8,stroke-width:1.4px,color:#F8FAFC
    classDef cyn fill:#09090B,stroke:#22D3EE,stroke-width:1.4px,color:#F8FAFC
    classDef vio fill:#0D1117,stroke:#818CF8,stroke-width:1.4px,color:#F8FAFC

    P1["1. Capture\nLossless PNG / Live"]:::cyn --> P2["2. Eye Detection\nHaar + Sclera/Iris"]:::obs
    P2 --> P3["3. Reflection ROI\nSpecular Extraction"]:::obs
    P3 --> P4["4. Reconstruct\nUnwarp · CLAHE · Otsu"]:::obs
    P4 --> P5["5. Multi-pass OCR\nTesseract / ML Kit"]:::vio
    P5 --> P6["6. Evaluation\nExact CER · WER · FPR"]:::cyn
```

## <a id="-stack"></a>02 // Tech Stack Matrix

<div align="center">

| Platform | Technologies |
| :--- | :--- |
| **Core Vision &amp; OCR** | <img src="https://skillicons.dev/icons?i=py,opencv&theme=dark" alt="Python and OpenCV" /> |
| **Web Studio** | <img src="https://skillicons.dev/icons?i=js,html,css,nodejs&theme=dark" alt="Web Studio" /> |
| **Android App** | <img src="https://skillicons.dev/icons?i=kotlin,androidstudio&theme=dark" alt="Android Kotlin" /> |
| **Automation &amp; Tooling** | <img src="https://skillicons.dev/icons?i=git,github,githubactions,vscode,powershell&theme=dark" alt="Tooling" /> |

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg" />
  <img src="./assets/divider.svg" alt="" width="100%" />
</picture>

## <a id="-tree"></a>03 // Project Directory Tree

```text
eyetext-ai/
├── .github/
│   ├── ISSUE_TEMPLATE/              # Bug report & feature request templates
│   ├── PULL_REQUEST_TEMPLATE.md     # PR verification checklist
│   └── workflows/
│       ├── ci.yml                   # Python tests, synthetic OCR, Node.js ES module & SVG checks
│       └── stats-update.yml         # Auto-refreshes codebase & benchmark SVG telemetry
├── android/                         # Phase 9: Native Kotlin + CameraX + ML Kit app
│   └── app/src/main/java/com/eyetext/ai/
│       ├── MainActivity.kt          # CameraX live preview + capture + ML Kit OCR
│       └── CornealImageProcessor.kt # Kotlin radial unwarp, contrast stretch, sharpness
├── assets/                          # Adaptive dark/light animated SVG dashboard assets
├── data/
│   ├── captures/                    # Saved lossless PNG webcam captures
│   ├── dataset/                     # Synthetic benchmark dataset + ground_truth.json
│   └── benchmark/                   # Stage outputs + benchmark_report.json
├── desktop_eye_control/             # Gaze tracking, calibration, filters, triggers & OS actions
├── notebook/eyetext_notebook.md     # Running technical knowledge & interview notebook
├── scripts/
│   ├── list_cameras.py              # Discover working webcam indices & resolutions
│   ├── generate_test_dataset.py     # Generate corneal reflection benchmark dataset
│   ├── run_windows.{bat,ps1}        # One-click Windows launchers
│   └── update_readme.py             # Stdlib telemetry & SVG generator
├── src/                             # Phases 1–8 Python vision, OCR, benchmark & Tkinter Studio
├── tests/                           # Unit & integration test suites
└── web/                             # Browser Face/Gaze Studio, AAC module & Node.js tests
```

## <a id="-usage"></a>04 // Quick Start &amp; Commands

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

**OCR Prerequisite (Tesseract):**
- **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
- **Windows:** Install from UB-Mannheim Tesseract releases and add to `PATH`

| Task | Command |
| :--- | :--- |
| One-click Windows Desktop Studio | `scripts\run_windows.bat` or `scripts\run_windows.ps1` |
| Desktop Studio (any OS with GUI) | `python src/desktop_app.py` |
| Probe webcam indices | `python scripts/list_cameras.py` |
| Phase 1 live capture prototype | `python src/phase1_camera_capture.py --mirror` |
| End-to-end pipeline on an image | `python src/pipeline.py --image path/to/eye.png --save-stages` |
| End-to-end pipeline on live webcam | `python src/pipeline.py --camera 0 --mirror --save-stages` |
| Generate benchmark dataset | `python scripts/generate_test_dataset.py` |
| Run full accuracy benchmark | `python -m src.benchmark` |
| Run all Python tests | `python -m unittest discover -s tests -v` |
| Run Web Studio tests | `node --test web/tests/*.test.mjs` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg" />
  <img src="./assets/divider.svg" alt="" width="100%" />
</picture>

## <a id="-telemetry"></a>05 // Codebase &amp; Benchmark Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/progress-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/progress-light.svg" />
  <img src="./assets/progress.svg" alt="EyeText AI Telemetry" width="100%" />
</picture>

<br />

> **Note:** Benchmark metrics above are loaded directly from [`data/benchmark/benchmark_report.json`](./data/benchmark/benchmark_report.json) (7-case synthetic dataset: 6 positive corneal reflection texts + 1 negative glint-only control). Real-world live camera accuracy depends on optics, lighting, focus, and resolution.

<details>
<summary><strong>View Subsystem Breakdown Table (auto-generated)</strong></summary>

<br />

<!-- STATS:START -->
| Subsystem | Files | Lines | Size |
| :--- | :---: | :---: | :---: |
| `web/` | 14 | 7,386 | `296.1 KB` |
| `src/` | 13 | 2,918 | `110.2 KB` |
| `desktop_eye_control/` | 8 | 1,475 | `52.4 KB` |
| `scripts/` | 6 | 608 | `25.4 KB` |
| `tests/` | 5 | 500 | `20.0 KB` |
| `android/` | 2 | 288 | `10.8 KB` |
<!-- STATS:END -->

</details>

## <a id="-android"></a>06 // Android App (Phase 9)

Open `android/` in Android Studio (`compileSdk 35`, `minSdk 24`, Java 17 target), let Gradle sync, and deploy to a physical Android device with CameraX + on-device ML Kit Text Recognition.

## <a id="-roadmap"></a>07 // Roadmap &amp; Status

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **Phases 1–8 Python Pipeline** | Capture, eye detection, reflection extraction, radial unwarp, OCR, benchmark & GUI | `Completed` |
| **Phase 9 Android App** | Kotlin CameraX + ML Kit on-device recognition | `Completed` |
| **Web Studio &amp; Eye Control** | Live tracking, gaze control, AAC module & Node.js regression tests | `Completed` |
| **Dashboard &amp; Automation** | Dark/light adaptive SVGs, templates, telemetry script & CI validation | `Completed` |
| **Real-World Macro Eval** | Expand benchmark beyond synthetic dataset with real macro eye captures | `Planned` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg" />
  <img src="./assets/divider.svg" alt="" width="100%" />
</picture>

## <a id="-contributing"></a>08 // Contributing &amp; License

See [CONTRIBUTING.md](./CONTRIBUTING.md) and the [PR template](./.github/PULL_REQUEST_TEMPLATE.md). Released under the **[MIT License](./LICENSE)** &copy; 2026 Rahul Jaiswal.

<br />

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/footer-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/footer-light.svg" />
    <img src="./assets/footer.svg" alt="" width="100%" />
  </picture>
  <br />
  <a href="#top"><strong>↑ BACK TO TOP</strong></a>
</div>
