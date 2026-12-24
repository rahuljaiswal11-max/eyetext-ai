"""Integration and unit tests for EyeText AI Phases 2 through 8."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.desktop_app import create_pipeline_from_params
from src.eye_detector import EyeDetector
from src.image_reconstructor import ReconstructionConfig, apply_radial_unwarp, reconstruct_reflection
from src.metrics import evaluate_ocr, levenshtein_distance, normalize_text
from src.ocr_engine import OCREngine
from src.pipeline import EyeTextPipeline, make_synthetic_corneal_frame
from src.reflection_extractor import ReflectionExtractor


class TestMetrics(unittest.TestCase):
    def test_levenshtein_distance(self) -> None:
        self.assertEqual(levenshtein_distance("HELLO", "HELLO"), 0)
        self.assertEqual(levenshtein_distance("KITTEN", "SITTING"), 3)
        self.assertEqual(levenshtein_distance("", "ABC"), 3)

    def test_evaluate_ocr_exact_and_partial(self) -> None:
        exact = evaluate_ocr("  eye text ", "EYE TEXT")
        self.assertTrue(exact.exact_match)
        self.assertEqual(exact.cer, 0.0)
        self.assertEqual(exact.char_accuracy, 1.0)

        partial = evaluate_ocr("HELLO", "HELO")
        self.assertFalse(partial.exact_match)
        self.assertAlmostEqual(partial.cer, 0.2, places=3)
        self.assertAlmostEqual(partial.char_accuracy, 0.8, places=3)

        self.assertEqual(normalize_text("  ai   lab\n"), "AI LAB")


class TestVisionStages(unittest.TestCase):
    def test_eye_detection_and_reflection_extraction(self) -> None:
        frame = make_synthetic_corneal_frame("EYETEXT", barrel_k1=0.10)
        eye = EyeDetector().detect(frame)
        self.assertGreater(eye.iris_radius, 30)
        self.assertGreater(eye.confidence, 0.4)

        ext = ReflectionExtractor().extract(frame, eye)
        self.assertTrue(ext.found)
        self.assertGreater(ext.patch.size, 0)
        self.assertGreater(ext.confidence, 0.4)

    def test_radial_unwarp_preserves_shape(self) -> None:
        sample = np.full((120, 200, 3), 200, dtype=np.uint8)
        out = apply_radial_unwarp(sample, -0.12)
        self.assertEqual(out.shape, sample.shape)

    def test_blank_glint_produces_clean_white_binary(self) -> None:
        patch = np.full((120, 200, 3), 238, dtype=np.uint8)
        mask = np.zeros((120, 200), dtype=np.uint8)
        cv2.ellipse(mask, (100, 60), (80, 42), 0, 0, 360, 255, -1)
        recon = reconstruct_reflection(patch, mask, ReconstructionConfig())
        # Blank uniform highlight must not trigger black-oval Otsu noise.
        self.assertGreater(float(np.mean(recon.binary_ocr == 255)), 0.99)


class TestEndToEndPipeline(unittest.TestCase):
    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_end_to_end_reads_corneal_text_and_saves_artifacts(self) -> None:
        frame = make_synthetic_corneal_frame("HELLO", barrel_k1=0.14)
        pipeline = EyeTextPipeline(
            recon_config=ReconstructionConfig(unwarp_k1=-0.10, clahe_clip=2.2),
            min_ocr_confidence=45.0,
        )
        output = pipeline.process_frame(frame, ground_truth="HELLO")
        self.assertTrue(output.reflection.found)
        self.assertTrue(output.ocr.accepted)
        self.assertEqual(output.ocr.text.upper(), "HELLO")
        self.assertIsNotNone(output.evaluation)
        assert output.evaluation is not None
        self.assertTrue(output.evaluation.exact_match)

        with tempfile.TemporaryDirectory() as tmp:
            saved = pipeline.save_artifacts(output, Path(tmp), source="unit_test")
            self.assertEqual(len(saved), 8)
            for p in saved.values():
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 0)

    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_mirrored_reflection_auto_corrected(self) -> None:
        frame = make_synthetic_corneal_frame("OPEN", mirror=True, barrel_k1=0.10)
        pipeline = create_pipeline_from_params(
            unwarp_k1=-0.10,
            clahe_clip=2.2,
            mirror_flip=False,
            min_ocr_conf=45.0,
            manual_threshold=0,
        )
        out = pipeline.process_frame(frame, ground_truth="OPEN")
        self.assertTrue(out.ocr.accepted)
        self.assertEqual(out.ocr.text.upper(), "OPEN")

    @unittest.skipUnless(OCREngine.is_available(), "Tesseract not installed")
    def test_negative_control_rejects_blank_glint(self) -> None:
        frame = make_synthetic_corneal_frame("", include_text=False, noise_sigma=2.0)
        pipeline = EyeTextPipeline(min_ocr_confidence=45.0)
        out = pipeline.process_frame(frame, ground_truth="")
        self.assertFalse(out.ocr.accepted)
        self.assertEqual(out.ocr.text, "")


if __name__ == "__main__":
    unittest.main()
