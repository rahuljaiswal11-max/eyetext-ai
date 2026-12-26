"""Unit tests for the local-only desktop_eye_control package (no webcam/GUI required)."""

import math
import unittest

import numpy as np

from desktop_eye_control.calibration import (
    GazeCalibrator,
    get_calibration_targets,
    render_error_vector_map,
)
from desktop_eye_control.config import EyeControlConfig
from desktop_eye_control.filters import (
    AdaptiveEMASmoother2D,
    KalmanGazeFilter2D,
    trimmed_median,
)
from desktop_eye_control.gaze_tracker import (
    compute_binocular_iris_ratio,
    compute_ear,
    fuse_gaze,
)
from desktop_eye_control.os_actions import SafeOSActionController
from desktop_eye_control.triggers import (
    BlinkGestureDetector,
    DwellClickTrigger,
    EdgeScrollController,
)


class TestFilters(unittest.TestCase):
    def test_trimmed_median_ignores_outliers(self):
        val = trimmed_median([0.50, 0.49, 0.51, 0.50, 0.99, 0.01, 0.50, 0.50])
        self.assertAlmostEqual(val, 0.50, delta=0.01)

    def test_kalman_filter_smooths_jitter_and_tracks_step(self):
        kf = KalmanGazeFilter2D(process_noise=0.02, measurement_noise=0.08, dead_zone=0.002)
        p0 = kf.update(0.5, 0.5)
        self.assertAlmostEqual(p0[0], 0.5, places=4)
        noisy = kf.update(0.54, 0.5)
        self.assertTrue(0.5 < noisy[0] < 0.54)
        for _ in range(18):
            last = kf.update(0.9, 0.2)
        self.assertGreater(last[0], 0.80)
        self.assertLess(last[1], 0.30)

    def test_adaptive_ema_dampens_jitter_and_tracks_saccade(self):
        ema = AdaptiveEMASmoother2D(min_alpha=0.10, max_alpha=0.60, speed_scale=6.5, dead_zone=0.003)
        ema.update(0.5, 0.5)
        small = ema.update(0.52, 0.5)
        self.assertTrue(0.5 < small[0] < 0.51)
        jump = ema.update(0.9, 0.5)
        self.assertGreater(jump[0], 0.65)


class TestCalibration(unittest.TestCase):
    def test_5_and_9_point_targets_in_bounds(self):
        t5 = get_calibration_targets(5)
        t9 = get_calibration_targets(9)
        self.assertEqual(len(t5), 5)
        self.assertEqual(len(t9), 9)
        for tx, ty in t5 + t9:
            self.assertTrue(0.0 <= tx <= 1.0 and 0.0 <= ty <= 1.0)

    def test_narrow_span_zscore_calibration_and_error_map(self):
        cal = GazeCalibrator()
        for tx, ty in get_calibration_targets(9):
            cal.add_sample(0.44 + 0.12 * tx, 0.45 + 0.10 * ty, tx, ty)
        report = cal.fit(screen_w=1920, screen_h=1080)
        self.assertTrue(cal.is_calibrated)
        self.assertEqual(report.sample_count, 9)
        self.assertEqual(len(report.point_errors), 9)
        self.assertFalse(report.spread_warning)
        self.assertLess(report.mean_error_norm, 0.05)

        rx, ry = cal.predict_screen_px(0.56, 0.45, 1920, 1080)
        self.assertGreater(rx, 1650)
        self.assertLess(ry, 220)

        img = render_error_vector_map(report, width=640, height=400)
        self.assertEqual(img.shape, (400, 640, 3))
        self.assertEqual(img.dtype, np.uint8)

    def test_uncalibrated_baseline_centering(self):
        cal = GazeCalibrator()
        self.assertEqual(cal.predict_norm(0.47, 0.52, baseline=(0.47, 0.52)), (0.5, 0.5))
        sx, _ = cal.predict_norm(0.57, 0.52, baseline=(0.47, 0.52), uncalibrated_gain=4.0)
        self.assertGreater(sx, 0.85)


class TestTriggers(unittest.TestCase):
    def test_dwell_click_tolerance_and_cooldown(self):
        d = DwellClickTrigger(dwell_seconds=1.0, radius_px=40.0, cooldown_seconds=0.8)
        self.assertFalse(d.update(500, 500, 0.0).triggered)
        mid = d.update(510, 495, 0.5)
        self.assertAlmostEqual(mid.progress, 0.5, delta=0.02)
        self.assertTrue(d.update(505, 505, 1.05).triggered)
        # Cooldown blocks repeat trigger
        self.assertFalse(d.update(505, 505, 1.3).triggered)

    def test_edge_scroll_throttling(self):
        s = EdgeScrollController(zone_ratio=0.10, interval_seconds=0.10, scroll_step=120)
        self.assertEqual(s.update(0.5, 1.0), ("none", 0))
        self.assertEqual(s.update(0.04, 1.1), ("up", 120))
        self.assertEqual(s.update(0.04, 1.12), ("up", 0))  # throttled
        self.assertEqual(s.update(0.96, 1.3), ("down", -120))

    def test_blink_gestures_prolonged_and_double(self):
        b = BlinkGestureDetector(
            ear_threshold=0.21,
            blink_min_ms=90.0,
            prolonged_min_ms=340.0,
            prolonged_max_ms=980.0,
            double_window_ms=700.0,
            cooldown_ms=1000.0,
        )
        # Single short blink -> ignored
        b.update(0.12, 100.0)
        self.assertEqual(b.update(0.30, 240.0).gesture, "none")
        # Second short blink within 700ms -> double_blink
        b.update(0.12, 460.0)
        self.assertEqual(b.update(0.30, 600.0).gesture, "double_blink")
        # Prolonged blink after cooldown -> prolonged_blink
        b.update(0.12, 1800.0)
        self.assertEqual(b.update(0.30, 2320.0).gesture, "prolonged_blink")
        # Very long closure (>980ms) -> ignored
        b.update(0.12, 4000.0)
        self.assertEqual(b.update(0.30, 5600.0).gesture, "none")


class TestGazeMathAndOSDryRun(unittest.TestCase):
    def test_fuse_gaze_hybrid_vs_iris(self):
        cfg_iris = EyeControlConfig(tracking_mode="iris")
        cfg_hybrid = EyeControlConfig(tracking_mode="hybrid")
        self.assertEqual(fuse_gaze(0.3, 0.4, 12.0, -5.0, cfg_iris), (0.3, 0.4))
        hx, _ = fuse_gaze(0.55, 0.5, 10.0, 0.0, cfg_hybrid)
        self.assertGreater(hx, 0.65)

    def test_ear_and_iris_ratio(self):
        lm = [(0.0, 0.0)] * 478
        # Left eye EAR points (open eye)
        lm[33], lm[133] = (100.0, 100.0), (140.0, 100.0)
        lm[160], lm[158] = (112.0, 92.0), (128.0, 92.0)
        lm[144], lm[153] = (112.0, 108.0), (128.0, 108.0)
        lm[159], lm[145] = (120.0, 92.0), (120.0, 108.0)
        lm[468] = (120.0, 100.0)
        # Right eye
        lm[362], lm[263] = (200.0, 100.0), (240.0, 100.0)
        lm[386], lm[374] = (220.0, 92.0), (220.0, 108.0)
        lm[473] = (220.0, 100.0)

        ear = compute_ear(lm, (33, 160, 158, 133, 153, 144))
        self.assertTrue(math.isclose(ear, 0.4, rel_tol=1e-3))
        ix, iy = compute_binocular_iris_ratio(lm)
        self.assertAlmostEqual(ix, 0.5, places=3)
        self.assertAlmostEqual(iy, 0.5, places=3)

    def test_os_action_controller_dry_run_safe(self):
        ctrl = SafeOSActionController(dry_run=True)
        w, h = ctrl.screen_size()
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)
        ctrl.move_to(500, 300)
        ctrl.left_click(500, 300)
        ctrl.scroll(-110)
        ctrl.execute_named_action("enter")
        ctrl.execute_named_action("speak", "Test message")


if __name__ == "__main__":
    unittest.main()
