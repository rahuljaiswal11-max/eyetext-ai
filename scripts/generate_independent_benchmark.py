"""Generate an independent synthetic corneal reflection benchmark (`data/independent_benchmark/`).

Strictly separated from the regression set (`data/dataset/`). Every generated
frame is labeled `SYNTHETIC_SIMULATION` so synthetic test metrics are never
confused with measured real-world human-eye performance.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import make_synthetic_corneal_frame  # noqa: E402


INDEP_DIR = PROJECT_ROOT / "data" / "independent_benchmark"


def _rotate_frame(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _add_dark_iris_only(width: int = 1280, height: int = 720) -> np.ndarray:
    frame = make_synthetic_corneal_frame("", include_text=False, blur_sigma=0.3, noise_sigma=2.0)
    # Dim the bright reflection patch to simulate a dark eye with no screen reflection.
    cx, cy = width // 2, height // 2
    cv2.circle(frame, (cx, cy), 122, (48, 38, 28), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 52, (14, 14, 18), -1, cv2.LINE_AA)
    return frame


INDEPENDENT_CASES = [
    {"filename": "ind_01_exit_clean.png", "ground_truth": "EXIT", "category": "clean", "params": {"barrel_k1": 0.08, "blur_sigma": 0.2, "low_contrast": False, "mirror": False, "noise_sigma": 1.0, "include_text": True}},
    {"filename": "ind_02_safe_curved.png", "ground_truth": "SAFE", "category": "curved", "params": {"barrel_k1": 0.20, "blur_sigma": 0.4, "low_contrast": False, "mirror": False, "noise_sigma": 1.5, "include_text": True}},
    {"filename": "ind_03_help_mirrored.png", "ground_truth": "HELP", "category": "mirrored", "params": {"barrel_k1": 0.14, "blur_sigma": 0.4, "low_contrast": False, "mirror": True, "noise_sigma": 1.5, "include_text": True}},
    {"filename": "ind_04_test_small_res.png", "ground_truth": "TEST", "category": "low_res", "params": {"width": 640, "height": 360, "barrel_k1": 0.10, "blur_sigma": 0.2, "low_contrast": False, "mirror": False, "noise_sigma": 1.0, "include_text": True}},
    {"filename": "ind_05_note_heavy_blur.png", "ground_truth": "NOTE", "category": "heavy_blur", "params": {"barrel_k1": 0.12, "blur_sigma": 1.8, "low_contrast": False, "mirror": False, "noise_sigma": 3.0, "include_text": True}},
    {"filename": "ind_06_stop_tilted.png", "ground_truth": "STOP", "category": "tilted", "rotate_deg": 7.0, "params": {"barrel_k1": 0.10, "blur_sigma": 0.3, "low_contrast": False, "mirror": False, "noise_sigma": 1.0, "include_text": True}},
    {"filename": "ind_07_open_ai_low_contrast.png", "ground_truth": "OPEN AI", "category": "low_contrast", "params": {"barrel_k1": 0.12, "blur_sigma": 0.5, "low_contrast": True, "mirror": False, "noise_sigma": 2.5, "include_text": True}},
    {"filename": "ind_08_scan_low_contrast_mirror.png", "ground_truth": "SCAN", "category": "low_contrast_mirror", "params": {"barrel_k1": 0.14, "blur_sigma": 0.5, "low_contrast": True, "mirror": True, "noise_sigma": 2.5, "include_text": True}},
    {"filename": "ind_09_blur_extreme.png", "ground_truth": "DATA", "category": "extreme_blur", "params": {"barrel_k1": 0.22, "blur_sigma": 2.8, "low_contrast": True, "mirror": False, "noise_sigma": 6.0, "include_text": True}},
    {"filename": "ind_10_neg_blank_glint.png", "ground_truth": "", "category": "negative_control", "params": {"barrel_k1": 0.08, "blur_sigma": 0.3, "low_contrast": False, "mirror": False, "noise_sigma": 1.5, "include_text": False}},
    {"filename": "ind_11_neg_noisy_glare.png", "ground_truth": "", "category": "negative_control", "params": {"barrel_k1": 0.12, "blur_sigma": 0.6, "low_contrast": True, "mirror": False, "noise_sigma": 6.5, "include_text": False}},
    {"filename": "ind_12_neg_dark_no_reflection.png", "ground_truth": "", "category": "negative_control", "dark_only": True, "params": {}},
]


def generate_independent_benchmark(output_dir: Path = INDEP_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for case in INDEPENDENT_CASES:
        if case.get("dark_only"):
            frame = _add_dark_iris_only()
        else:
            frame = make_synthetic_corneal_frame(text=case["ground_truth"], **case["params"])
            if case.get("rotate_deg"):
                frame = _rotate_frame(frame, float(case["rotate_deg"]))

        out_path = output_dir / case["filename"]
        cv2.imwrite(str(out_path), frame)
        manifest.append(
            {
                "filename": case["filename"],
                "ground_truth": case["ground_truth"],
                "category": case["category"],
                "data_source": "SYNTHETIC_SIMULATION",
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "suite_name": "independent_synthetic_stress_v1",
                "data_source": "SYNTHETIC_SIMULATION",
                "disclaimer": (
                    "All frames in this suite are procedurally synthesized test renders, "
                    "not real human eye photographs. Do not interpret these scores as real-world accuracy."
                ),
                "cases": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Generated {len(manifest)} independent synthetic cases in {output_dir}")
    return manifest_path


if __name__ == "__main__":
    generate_independent_benchmark()
