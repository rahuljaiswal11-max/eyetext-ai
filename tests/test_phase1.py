"""Lightweight verification tests for EyeText AI Phase 1."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.phase1_camera_capture import (
    compute_brightness,
    compute_sharpness,
    make_synthetic_frame,
    parse_args,
    run_capture,
    save_snapshot,
)


class TestPhase1CameraCapture(unittest.TestCase):
    def test_sharpness_distinguishes_blur_from_sharp(self) -> None:
        sharp = make_synthetic_frame(640, 360, frame_index=0)
        blurred = cv2.GaussianBlur(sharp, (21, 21), 0)
        self.assertGreater(compute_sharpness(sharp), compute_sharpness(blurred))

    def test_brightness_range(self) -> None:
        black = np.zeros((32, 32, 3), dtype=np.uint8)
        white = np.full((32, 32, 3), 255, dtype=np.uint8)
        self.assertAlmostEqual(compute_brightness(black), 0.0, places=3)
        self.assertAlmostEqual(compute_brightness(white), 255.0, places=3)

    def test_synthetic_headless_capture_saves_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "captures"
            args = parse_args(
                [
                    "--synthetic",
                    "--headless",
                    "--width",
                    "640",
                    "--height",
                    "360",
                    "--frames",
                    "4",
                    "--save-every",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            stats = run_capture(args)
            self.assertEqual(stats["frames"], 4)
            self.assertEqual(stats["resolution"], "640x360")
            self.assertEqual(len(stats["saved_files"]), 2)
            for saved in stats["saved_files"]:
                p = Path(saved)
                self.assertTrue(p.exists())
                self.assertEqual(p.suffix, ".png")
                img = cv2.imread(str(p))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape[:2], (360, 640))

    def test_static_image_source_exits_after_one_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.png"
            out_dir = Path(tmp) / "out"
            save_snapshot(make_synthetic_frame(320, 240), Path(tmp), prefix="seed")
            seed_file = next(Path(tmp).glob("seed_*.png"))
            seed_file.rename(sample)

            args = parse_args(
                [
                    "--source",
                    str(sample),
                    "--headless",
                    "--save-on-exit",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            stats = run_capture(args)
            self.assertEqual(stats["frames"], 1)
            self.assertEqual(len(stats["saved_files"]), 1)

    def test_conflicting_source_and_synthetic_raises(self) -> None:
        args = parse_args(["--source", "foo.png", "--synthetic", "--headless"])
        with self.assertRaises(ValueError):
            run_capture(args)


if __name__ == "__main__":
    unittest.main()
