"""Unit and benchmark integration tests for 3D corneal optics, vergence, and burst SNR."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from src.benchmark import run_benchmark
from src.corneal_optics import (
    compute_snr_db,
    estimate_binocular_vergence,
    estimate_corneal_normal,
    inpaint_specular_hotspots,
    stack_burst_frames,
)
from src.ocr_engine import OCREngine


class TestCornealOptics(unittest.TestCase):
    def test_corneal_normal_is_unit_vector(self) -> None:
        n = estimate_corneal_normal(0.3, -0.2, yaw_deg=10.0, pitch_deg=-5.0)
        mag = math.sqrt(sum(c * c for c in n))
        self.assertAlmostEqual(mag, 1.0, places=5)
        self.assertGreater(n[2], 0.0)

    def test_binocular_vergence_distance_inversely_scales_with_ipd(self) -> None:
        near = estimate_binocular_vergence(ipd_px=180.0, frame_width_px=1280.0)
        far = estimate_binocular_vergence(ipd_px=90.0, frame_width_px=1280.0)
        self.assertAlmostEqual(near.distance_cm * 2.0, far.distance_cm, delta=0.5)
        self.assertGreater(near.vergence_angle_deg, far.vergence_angle_deg)

    def test_binocular_vergence_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            estimate_binocular_vergence(ipd_px=0.0, frame_width_px=1280.0)

    def test_inpaint_specular_hotspots_removes_pinpoint_glare(self) -> None:
        frame = np.full((64, 64, 3), 110, dtype=np.uint8)
        frame[30:33, 30:33] = 255  # tiny saturated glint
        cleaned = inpaint_specular_hotspots(frame, sat_threshold=250)
        self.assertLess(float(cleaned[31, 31].mean()), 150.0)

    def test_burst_stack_improves_snr_db(self) -> None:
        rng = np.random.default_rng(42)
        base = np.full((96, 128, 3), 120, dtype=np.uint8)
        base[24:72, 32:96] = 210
        frames = [
            np.clip(base.astype(np.float32) + rng.normal(0.0, 14.0, base.shape), 0, 255).astype(np.uint8)
            for _ in range(6)
        ]
        result = stack_burst_frames(frames, inpaint_glint=False, sharpen_amount=0.0)
        self.assertEqual(result.frame_count, 6)
        self.assertGreater(result.stacked_snr_db, result.single_snr_db)
        self.assertGreater(result.snr_gain_db, 4.0)
        self.assertAlmostEqual(result.stacked_snr_db, compute_snr_db(result.stacked), delta=0.05)


class TestFullBenchmarkSuite(unittest.TestCase):
    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_all_seven_benchmark_cases_pass_zero_fp(self) -> None:
        dataset_dir = Path(__file__).resolve().parent.parent / "data" / "dataset"
        summary = run_benchmark(dataset_dir=dataset_dir)
        self.assertEqual(summary["total_cases"], 7)
        self.assertEqual(summary["reflection_detection_rate"], 1.0)
        self.assertEqual(summary["false_positive_rate"], 0.0)
        self.assertEqual(summary["avg_char_accuracy"], 1.0)
        self.assertEqual(summary["exact_match_rate"], 1.0)
        by_file = {r["filename"]: r for r in summary["results"]}
        self.assertEqual(by_file["04_ai_lab_low_contrast.png"]["prediction"], "AI LAB")
        self.assertEqual(by_file["07_negative_glint_only.png"]["prediction"], "")


if __name__ == "__main__":
    unittest.main()
