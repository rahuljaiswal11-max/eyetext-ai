"""EyeText AI — Generate Synthetic Corneal Reflection Benchmark Dataset.

Creates varied macro eye images simulating real optical challenges:
  - Clean corneal text reflection
  - Convex barrel distortion
  - Horizontally mirrored reflection
  - Low contrast / dim screen reflection
  - Mild motion/focus blur
  - Sensor noise
  - Negative control (no text on reflection) to verify false-text rejection
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import make_synthetic_corneal_frame  # noqa: E402


DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

CASES = [
    {
        "filename": "01_eyetext_clean.png",
        "ground_truth": "EYETEXT",
        "difficulty": "easy",
        "params": {"barrel_k1": 0.08, "blur_sigma": 0.0, "low_contrast": False, "mirror": False, "noise_sigma": 0.0, "include_text": True},
    },
    {
        "filename": "02_hello_curved.png",
        "ground_truth": "HELLO",
        "difficulty": "easy",
        "params": {"barrel_k1": 0.16, "blur_sigma": 0.4, "low_contrast": False, "mirror": False, "noise_sigma": 1.5, "include_text": True},
    },
    {
        "filename": "03_open_mirrored.png",
        "ground_truth": "OPEN",
        "difficulty": "medium",
        "params": {"barrel_k1": 0.12, "blur_sigma": 0.3, "low_contrast": False, "mirror": True, "noise_sigma": 1.0, "include_text": True},
    },
    {
        "filename": "04_ai_lab_low_contrast.png",
        "ground_truth": "AI LAB",
        "difficulty": "medium",
        "params": {"barrel_k1": 0.12, "blur_sigma": 0.5, "low_contrast": True, "mirror": False, "noise_sigma": 2.0, "include_text": True},
    },
    {
        "filename": "05_code_blur_noise.png",
        "ground_truth": "CODE",
        "difficulty": "hard",
        "params": {"barrel_k1": 0.18, "blur_sigma": 1.1, "low_contrast": False, "mirror": False, "noise_sigma": 4.0, "include_text": True},
    },
    {
        "filename": "06_read_curved_mirror.png",
        "ground_truth": "READ",
        "difficulty": "hard",
        "params": {"barrel_k1": 0.15, "blur_sigma": 0.6, "low_contrast": True, "mirror": True, "noise_sigma": 2.5, "include_text": True},
    },
    {
        "filename": "07_negative_glint_only.png",
        "ground_truth": "",
        "difficulty": "control",
        "params": {"barrel_k1": 0.08, "blur_sigma": 0.4, "low_contrast": False, "mirror": False, "noise_sigma": 2.0, "include_text": False},
    },
]


def generate_dataset(output_dir: Path = DATASET_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for case in CASES:
        frame = make_synthetic_corneal_frame(
            text=case["ground_truth"],
            **case["params"],
        )
        img_path = output_dir / case["filename"]
        cv2.imwrite(str(img_path), frame)
        manifest.append(
            {
                "filename": case["filename"],
                "ground_truth": case["ground_truth"],
                "difficulty": case["difficulty"],
                "params": case["params"],
            }
        )

    manifest_path = output_dir / "ground_truth.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} dataset frames in {output_dir}")
    return manifest_path


if __name__ == "__main__":
    generate_dataset()
