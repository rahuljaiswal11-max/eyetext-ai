# PR Verification, Limitations & Rollback Guide

## Additive Preservation Checklist
All existing features and routes remain intact:
- **Live Tracker** (478-point mesh, Red Lock / Cyber Cyan / Emerald themes, 3D head pose, vergence distance, dual loupes, Theater Mode)
- **Corneal Lab & OCR** (radial unwarp, glint masking/inpainting, adaptive CLAHE, 6× burst SNR meter, real on-device OCR — now defaulting to `SYNTHETIC SIMULATION` with explicit consent gate for live/external eye images)
- **Demo Video** (`1280×720` H.264 walkthrough)
- **Benchmark** (7-case regression suite + new 12-case independent synthetic stress suite with 3 negative controls)
- **Notebook** (core CV/OCR concepts, vergence geometry, burst SNR scaling, interview Q&As)
- **New:** **Eye Control** tab (opt-in browser MVP) + **Tutorial** tab (dual-mode interactive guide)

## Run Locally (Windows / Linux)
```bash
# Browser-only studio (zero Node install required via Python):
python -m http.server 8080 -d web/public
# Or with Node.js 22+:
node web/server.js

# Run Python regression tests + standalone synthetic AI LAB reproduction:
python -m unittest discover -s tests -v
python -m src.synthetic_ocr_check
python -m src.independent_benchmark

# Run frontend unit, gaze control, and accessibility tests:
node --test web/tests/*.test.mjs
```

## Staging Preview (Do NOT Deploy to Production Without Approval)
To preview this feature branch without replacing production traffic (`eyetext-ai` / `rahul27.cloud.run`):
```bash
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud alpha run deploy eyetext-ai-staging \
  --project=second-artwork-2tpdm \
  --source ./web --no-build --base-image=nodejs22 --run-upload \
  --region=asia-east1 --allow-unauthenticated \
  --max=1 --no-cpu-boost --labels=managed-by=antigravity --quiet
```

## Rollback Instructions (If Ever Needed After Future Production Deploy)
The previous verified production revision is **`eyetext-ai-00005-zbf`** (`main` commit `89e76d9`).
To shift 100% traffic back immediately:
```bash
gcloud run services update-traffic eyetext-ai \
  --project=second-artwork-2tpdm \
  --region=asia-east1 \
  --to-revisions=eyetext-ai-00005-zbf=100 \
  --quiet
```
To revert in Git:
```bash
git checkout main
git branch -D feat/reliability-eye-control-tutorial
```

## Known Honest Limitations
- **Synthetic vs Real-World OCR:** Benchmark scores (`100.0%` on the 7-case regression set, `88.9%` exact match / `11.1%` safe rejection / `0.0%` false positives on the 12-case independent stress set) come exclusively from **synthetic renders**. Real human eye photography introduces eyelashes, tear-film distortion, ambient glare, and lower pixel resolution where accuracy is substantially lower.
- **Browser Sandbox for Eye Control:** The MVP controls pointer/dwell/keyboard **inside the web tab only**. OS-wide control is intentionally separated into `docs/DESKTOP_COMPANION_DESIGN.md`.
- **No Automatic Retention:** All camera processing is ephemeral and local to the browser. Refreshing or clicking Clear discards session state.
