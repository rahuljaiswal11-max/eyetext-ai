"""Regression tests for standalone synthetic AI LAB reproduction and independent benchmark."""

from __future__ import annotations

import unittest

from src.independent_benchmark import run_independent_benchmark
from src.ocr_engine import OCREngine
from src.synthetic_ocr_check import run_synthetic_ai_lab_comparison


class TestReliabilityAndIndependentBenchmark(unittest.TestCase):
    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_standalone_synthetic_ai_lab_reproduces_legacy_drop_and_fix(self) -> None:
        report = run_synthetic_ai_lab_comparison()
        self.assertEqual(report["data_source"], "SYNTHETIC_SIMULATION")
        self.assertFalse(report["camera_used"])
        self.assertTrue(report["reflection_found"])

        by_mode = {o["mode"]: o for o in report["outcomes"]}
        self.assertFalse(by_mode["legacy_low_clahe"]["exact_match"])
        self.assertTrue(by_mode["upgraded_glint_inpaint_clahe"]["exact_match"])
        self.assertEqual(by_mode["upgraded_glint_inpaint_clahe"]["prediction"], "AI LAB")

    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_independent_benchmark_labels_simulation_and_zero_false_positives(self) -> None:
        summary = run_independent_benchmark()
        self.assertEqual(summary["data_source"], "SYNTHETIC_SIMULATION")
        self.assertFalse(summary["real_world_validated"])
        self.assertEqual(summary["total_cases"], 12)
        self.assertEqual(summary["negative_control_cases"], 3)
        self.assertEqual(summary["false_positive_rate"], 0.0)
        # Degraded extreme-blur frame should be rejected rather than guessed
        self.assertGreater(summary["failure_or_rejection_rate"], 0.0)
        self.assertGreaterEqual(summary["exact_match_rate"], 0.8)


if __name__ == "__main__":
    unittest.main()
