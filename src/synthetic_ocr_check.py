"""Standalone synthetic OCR reproduction & root-cause check (zero camera code).

Independently reproduces the reported `AI LAB` low-contrast thin-character
failure mode and compares:
  - legacy settings (`clahe_clip=2.0`, `sharpen_amount=1.15`, `inpaint_glint=False`,
    without all-caps `l`->`I` homoglyph normalization)
  - current settings (`clahe_clip=3.0`, `sharpen_amount=1.45`, `inpaint_glint=True`,
    with all-caps `l`->`I` homoglyph normalization)

Run:
    python -m src.synthetic_ocr_check
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .eye_detector import EyeDetector
from .image_reconstructor import ReconstructionConfig, reconstruct_reflection
from .metrics import evaluate_ocr
from .ocr_engine import OCREngine
from .pipeline import make_synthetic_corneal_frame
from .reflection_extractor import ReflectionExtractor


@dataclass(frozen=True)
class SyntheticCheckOutcome:
    mode: str
    ground_truth: str
    prediction: str
    raw_text: str
    confidence: float
    accepted: bool
    cer: float
    exact_match: bool
    variant: str
    note: str


def _make_ai_lab_frame() -> np.ndarray:
    """Create the exact low-contrast curved synthetic `AI LAB` frame (no camera)."""
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "dataset" / "04_ai_lab_low_contrast.png"
    if dataset_path.exists():
        img = cv2.imread(str(dataset_path))
        if img is not None:
            return img
    return make_synthetic_corneal_frame(
        "AI LAB",
        barrel_k1=0.12,
        blur_sigma=0.5,
        low_contrast=True,
        noise_sigma=2.0,
        include_text=True,
    )


def run_synthetic_ai_lab_comparison() -> dict[str, object]:
    """Compare legacy vs upgraded reconstruction on synthetic `AI LAB` only."""
    frame = _make_ai_lab_frame()
    gt = "AI LAB"
    eye = EyeDetector().detect(frame)
    ext = ReflectionExtractor().extract(frame, eye)
    engine = OCREngine(min_confidence=45.0)

    legacy_cfg = ReconstructionConfig(
        unwarp_k1=-0.10,
        clahe_clip=2.0,
        sharpen_amount=1.15,
        inpaint_glint=False,
    )
    upgraded_cfg = ReconstructionConfig(
        unwarp_k1=-0.08,
        clahe_clip=3.0,
        sharpen_amount=1.45,
        inpaint_glint=True,
    )

    legacy_recon = reconstruct_reflection(ext.patch, ext.patch_mask if ext.found else None, legacy_cfg)
    upgraded_recon = reconstruct_reflection(ext.patch, ext.patch_mask if ext.found else None, upgraded_cfg)

    legacy_ocr = engine.recognize(legacy_recon, try_mirrored=False)
    upgraded_ocr = engine.recognize(upgraded_recon, try_mirrored=False)

    legacy_ev = evaluate_ocr(gt, legacy_ocr.text)
    upgraded_ev = evaluate_ocr(gt, upgraded_ocr.text)

    outcomes = [
        SyntheticCheckOutcome(
            mode="legacy_low_clahe",
            ground_truth=gt,
            prediction=legacy_ocr.text,
            raw_text=legacy_ocr.raw_text,
            confidence=round(legacy_ocr.confidence, 2),
            accepted=legacy_ocr.accepted,
            cer=round(legacy_ev.cer, 4),
            exact_match=legacy_ev.exact_match,
            variant=legacy_ocr.variant,
            note="Weaker CLAHE/sharpening drops thin 'I' stroke next to slanted 'A' on synthetic renders.",
        ),
        SyntheticCheckOutcome(
            mode="upgraded_glint_inpaint_clahe",
            ground_truth=gt,
            prediction=upgraded_ocr.text,
            raw_text=upgraded_ocr.raw_text,
            confidence=round(upgraded_ocr.confidence, 2),
            accepted=upgraded_ocr.accepted,
            cer=round(upgraded_ev.cer, 4),
            exact_match=upgraded_ev.exact_match,
            variant=upgraded_ocr.variant,
            note="Higher CLAHE (3.0) + unsharp mask (1.45) + glint inpainting + uppercase l->I cleanup.",
        ),
    ]

    return {
        "data_source": "SYNTHETIC_SIMULATION",
        "camera_used": False,
        "reflection_found": ext.found,
        "outcomes": [asdict(o) for o in outcomes],
        "root_cause": (
            "Synthetic-only test failure stems from thin sans-serif 'I' losing contrast under "
            "low CLAHE/sharpening and Tesseract confusing sans-serif 'I' with lowercase 'l' "
            "inside all-caps phrases. Real-world camera performance is lower and unmeasured here."
        ),
    }


def main() -> int:
    report = run_synthetic_ai_lab_comparison()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
