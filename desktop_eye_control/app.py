"""Runnable local-only Python Eye-Gaze & Head-Pose OS Automation App.

Usage:
    python -m desktop_eye_control.app --mode hybrid --points 5 --filter kalman
    python -m desktop_eye_control.app --dry-run --accept-local-consent
    python -m desktop_eye_control.app --self-test
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Tuple

import cv2
import numpy as np

from .calibration import (
    CalibrationReport,
    GazeCalibrator,
    get_calibration_targets,
    render_error_vector_map,
)
from .config import EyeControlConfig
from .filters import AdaptiveEMASmoother2D, KalmanGazeFilter2D, trimmed_median
from .gaze_tracker import GazeSample, MediaPipeHybridTracker
from .os_actions import SafeOSActionController
from .triggers import BlinkGestureDetector, DwellClickTrigger, EdgeScrollController

log = logging.getLogger("desktop_eye_control")


def _make_smoother(cfg: EyeControlConfig):
    if cfg.filter_type == "ema":
        return AdaptiveEMASmoother2D(
            min_alpha=cfg.ema_min_alpha,
            max_alpha=cfg.ema_max_alpha,
            speed_scale=cfg.ema_speed_scale,
            dead_zone=cfg.dead_zone_norm,
        )
    return KalmanGazeFilter2D(
        process_noise=cfg.kalman_process_noise,
        measurement_noise=cfg.kalman_measurement_noise,
        dead_zone=cfg.dead_zone_norm,
    )


def run_calibration_routine(
    cap: cv2.VideoCapture,
    tracker: MediaPipeHybridTracker,
    calibrator: GazeCalibrator,
    cfg: EyeControlConfig,
    screen_size: Tuple[int, int],
) -> CalibrationReport | None:
    """Fullscreen 5-point or 9-point calibration routine with progress ring."""
    sw, sh = screen_size
    win_name = "Eye Control Calibration"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    targets = get_calibration_targets(cfg.calibration_points)
    calibrator.reset()

    try:
        for idx, (tx, ty) in enumerate(targets):
            gx_buf: list[float] = []
            gy_buf: list[float] = []
            need_total = cfg.cal_settle_frames + cfg.cal_collect_frames

            while len(gx_buf) < need_total:
                ok, frame = cap.read()
                if not ok:
                    continue
                if cfg.mirror:
                    frame = cv2.flip(frame, 1)
                sample = tracker.process_frame(frame)

                canvas = np.full((sh, sw, 3), (12, 16, 24), dtype=np.uint8)
                px = int(tx * (sw - 1))
                py = int(ty * (sh - 1))

                if sample.face_present and sample.avg_ear >= cfg.blink_ear_threshold:
                    gx_buf.append(sample.fused_x)
                    gy_buf.append(sample.fused_y)
                    status_text = f"Target {idx + 1}/{len(targets)} — hold gaze steady"
                elif not sample.face_present:
                    status_text = "Face lost — look back at the webcam"
                else:
                    status_text = "Blink detected — keep eyes open"

                collected = max(0, len(gx_buf) - cfg.cal_settle_frames)
                progress = collected / max(1, cfg.cal_collect_frames)

                # Progress arc around glowing target dot (never hidden behind HUD)
                cv2.circle(canvas, (px, py), 34, (45, 58, 78), 4)
                if progress > 0:
                    cv2.ellipse(
                        canvas,
                        (px, py),
                        (34, 34),
                        -90,
                        0,
                        int(360 * progress),
                        (244, 198, 56),
                        5,
                    )
                cv2.circle(canvas, (px, py), 14, (68, 23, 255), -1)
                cv2.circle(canvas, (px, py), 14, (255, 255, 255), 2)

                hud_y = 60 if ty > 0.62 else sh - 56
                cv2.putText(
                    canvas,
                    f"{status_text} ({int(progress * 100)}%)   [ESC cancels]",
                    (max(24, sw // 2 - 280), hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (230, 238, 248),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, canvas)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    return None

            calibrator.add_sample(
                trimmed_median(gx_buf[cfg.cal_settle_frames :]),
                trimmed_median(gy_buf[cfg.cal_settle_frames :]),
                tx,
                ty,
            )

        report = calibrator.fit(screen_w=sw, screen_h=sh)
        err_map = render_error_vector_map(report)
        cv2.destroyWindow(win_name)
        cv2.imshow("Calibration Error Vectors", err_map)
        cv2.waitKey(2500)
        cv2.destroyWindow("Calibration Error Vectors")
        return report
    finally:
        try:
            cv2.destroyWindow(win_name)
        except Exception:
            pass


def _draw_hud(
    frame: np.ndarray,
    sample: GazeSample,
    cfg: EyeControlConfig,
    fps: float,
    paused: bool,
    dry_run: bool,
    dwell_progress: float,
    last_event: str,
    gaze_norm: Tuple[float, float],
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    if sample.landmarks_px and len(sample.landmarks_px) >= 478:
        pts = sample.landmarks_px
        # Auto-zoom face framing when sitting far away
        if cfg.auto_zoom_preview:
            xs = [p[0] for p in pts[:468]]
            ys = [p[1] for p in pts[:468]]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            span = max(max(xs) - min(xs), max(ys) - min(ys)) * 2.1
            crop_h = int(min(h, max(160, span)))
            crop_w = int(min(w, crop_h * (w / h)))
            x1 = int(max(0, min(w - crop_w, cx - crop_w / 2)))
            y1 = int(max(0, min(h - crop_h, cy - crop_h / 2)))
            out = cv2.resize(out[y1 : y1 + crop_h, x1 : x1 + crop_w], (w, h))
            sx, sy = w / crop_w, h / crop_h

            def _map(pt: Tuple[float, float]) -> Tuple[int, int]:
                return int((pt[0] - x1) * sx), int((pt[1] - y1) * sy)
        else:
            def _map(pt: Tuple[float, float]) -> Tuple[int, int]:
                return int(pt[0]), int(pt[1])

        # Draw dual iris reticles
        for idx in (468, 473):
            ix, iy = _map(pts[idx])
            cv2.circle(out, (ix, iy), 8, (68, 23, 255), 2)
            cv2.line(out, (ix - 14, iy), (ix + 14, iy), (68, 23, 255), 1)
            cv2.line(out, (ix, iy - 14), (ix, iy + 14), (68, 23, 255), 1)

        # Draw live gaze direction vector arrow
        lx, ly = _map(pts[468])
        rx, ry = _map(pts[473])
        mx, my = (lx + rx) // 2, (ly + ry) // 2
        ex = int(mx + (gaze_norm[0] - 0.5) * 2.0 * 95)
        ey = int(my + (gaze_norm[1] - 0.5) * 2.0 * 75)
        cv2.arrowedLine(out, (mx, my), (ex, ey), (244, 198, 56), 3, tipLength=0.25)

    # Top status banner
    state = "PAUSED" if paused else ("DRY-RUN" if dry_run else "ACTIVE")
    color = (0, 175, 255) if paused else ((244, 198, 56) if dry_run else (80, 220, 120))
    cv2.rectangle(out, (0, 0), (w, 56), (12, 16, 24), -1)
    cv2.putText(
        out,
        f"{state} | {cfg.tracking_mode.upper()} | {cfg.filter_type.upper()} | "
        f"{fps:.1f} FPS | YAW {sample.yaw_deg:.1f} PITCH {sample.pitch_deg:.1f} | EAR {sample.avg_ear:.2f}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "Keys: [ESC/Q] Quit  [SPACE] Pause/Resume  [C] Calibrate  [R] Quick Center  [D] Dry-Run",
        (14, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 198, 215),
        1,
        cv2.LINE_AA,
    )

    # Dwell progress bar
    if dwell_progress > 0:
        cv2.rectangle(out, (14, h - 28), (264, h - 12), (40, 48, 60), -1)
        cv2.rectangle(out, (14, h - 28), (14 + int(250 * dwell_progress), h - 12), (244, 198, 56), -1)

    if last_event:
        cv2.putText(
            out,
            last_event,
            (280, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
    return out


def run_self_test() -> int:
    """Headless mathematical smoke test requiring no webcam or GUI display."""
    cfg = EyeControlConfig(dry_run=True, calibration_points=5)
    cal = GazeCalibrator()
    for tx, ty in get_calibration_targets(5):
        cal.add_sample(0.44 + 0.12 * tx, 0.45 + 0.10 * ty, tx, ty)
    report = cal.fit(1920, 1080)
    kf = KalmanGazeFilter2D()
    x, y = kf.update(0.5, 0.5)
    dwell = DwellClickTrigger(dwell_seconds=1.0)
    dwell.update(500, 500, 0.0)
    fired = dwell.update(504, 498, 1.05).triggered
    assert report.mean_error_norm < 0.05, f"Unexpected error: {report.mean_error_norm}"
    assert fired is True
    print(
        f"[SELF-TEST OK] quality={report.quality_label} "
        f"mean_err_px={report.mean_error_px:.1f} kalman=({x:.2f},{y:.2f}) dwell_fired={fired}"
    )
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local-only Eye Gaze & Head Pose OS Control")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    p.add_argument("--mode", choices=("hybrid", "iris"), default="hybrid")
    p.add_argument("--filter", choices=("kalman", "ema"), default="kalman")
    p.add_argument("--points", type=int, choices=(5, 9), default=5)
    p.add_argument("--dwell", type=float, default=1.25, help="Dwell-to-click duration in seconds")
    p.add_argument("--dry-run", action="store_true", help="Log OS actions without moving mouse")
    p.add_argument("--no-zoom", action="store_true", help="Disable auto-zoom face crop HUD")
    p.add_argument("--accept-local-consent", action="store_true", help="Confirm local-only opt-in consent")
    p.add_argument("--self-test", action="store_true", help="Run headless math smoke test and exit")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.accept_local_consent:
        print(
            "\n=== Eye Control Privacy & Safety Notice ===\n"
            "• All webcam frames stay 100% local on this computer (zero upload/storage).\n"
            "• Emergency stop: press ESC or Q anytime (or slam mouse to top-left corner).\n"
            "• Space pauses/resumes; auto-pause activates if tracking is lost > 1.2s.\n"
        )
        ans = input("Enable local eye-tracking OS control for your own computer? [y/N]: ").strip().lower()
        if ans != "y":
            print("Aborted — consent not granted.")
            return 0

    cfg = EyeControlConfig(
        camera_index=args.camera,
        tracking_mode=args.mode,
        filter_type=args.filter,
        calibration_points=args.points,
        dwell_seconds=args.dwell,
        dry_run=args.dry_run,
        auto_zoom_preview=not args.no_zoom,
    )

    os_ctrl = SafeOSActionController(dry_run=cfg.dry_run)
    screen_w, screen_h = os_ctrl.screen_size()
    tracker = MediaPipeHybridTracker(cfg)
    calibrator = GazeCalibrator()
    smoother = _make_smoother(cfg)
    dwell = DwellClickTrigger(
        dwell_seconds=cfg.dwell_seconds,
        radius_px=cfg.dwell_radius_px,
        cooldown_seconds=cfg.dwell_cooldown_seconds,
    )
    scroller = EdgeScrollController(
        zone_ratio=cfg.scroll_zone_ratio,
        interval_seconds=cfg.scroll_interval_seconds,
        scroll_step=cfg.scroll_step,
    )
    blink_detector = BlinkGestureDetector(
        ear_threshold=cfg.blink_ear_threshold,
        blink_min_ms=cfg.blink_min_ms,
        prolonged_min_ms=cfg.prolonged_blink_min_ms,
        prolonged_max_ms=cfg.prolonged_blink_max_ms,
        double_window_ms=cfg.double_blink_window_ms,
        cooldown_ms=cfg.blink_cooldown_ms,
    )

    cap = cv2.VideoCapture(cfg.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    cap.set(cv2.CAP_PROP_FPS, cfg.target_fps)

    if not cap.isOpened():
        log.error("Could not open webcam index %d.", cfg.camera_index)
        return 1

    baseline = (0.5, 0.5)
    baseline_set = False
    paused = False
    lost_since: float | None = None
    last_ts = time.perf_counter()
    fps_smooth = 0.0
    last_norm = (0.5, 0.5)
    last_event = "Press [C] to run calibration"

    try:
        report = run_calibration_routine(cap, tracker, calibrator, cfg, (screen_w, screen_h))
        if report is not None:
            last_event = f"Calibrated: {report.quality_label} ({report.mean_error_px:.0f}px)"

        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if cfg.mirror:
                frame = cv2.flip(frame, 1)

            now_s = time.perf_counter()
            dt = max(1e-3, now_s - last_ts)
            last_ts = now_s
            fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15 if fps_smooth else 1.0 / dt

            sample = tracker.process_frame(frame)
            dwell_progress = 0.0

            if not sample.face_present:
                if lost_since is None:
                    lost_since = now_s
                elif not paused and (now_s - lost_since) > cfg.tracking_loss_pause_seconds:
                    paused = True
                    dwell.reset()
                    last_event = "Auto-paused: tracking lost"
            else:
                lost_since = None
                if not baseline_set:
                    baseline = (sample.fused_x, sample.fused_y)
                    baseline_set = True

                # Blink gestures (secondary actions)
                blink_event = blink_detector.update(sample.avg_ear, now_s * 1000.0)
                if not paused and cfg.blink_gestures_enabled and blink_event.gesture != "none":
                    action = (
                        cfg.prolonged_blink_action
                        if blink_event.gesture == "prolonged_blink"
                        else cfg.double_blink_action
                    )
                    os_ctrl.execute_named_action(action, cfg.speak_message)
                    last_event = f"{blink_event.gesture} -> {action}"

                # Freeze gaze coordinate during blinks so closing eyes never drags off-target
                if not blink_detector.is_blinking:
                    raw_nx, raw_ny = calibrator.predict_norm(
                        sample.fused_x,
                        sample.fused_y,
                        sensitivity=cfg.sensitivity,
                        baseline=baseline,
                    )
                    sx, sy = smoother.update(raw_nx, raw_ny, dt=dt)
                    last_norm = (max(0.0, min(1.0, sx)), max(0.0, min(1.0, sy)))

                if not paused:
                    px = int(round(max(1, min(screen_w - 2, last_norm[0] * (screen_w - 1)))))
                    py = int(round(max(1, min(screen_h - 2, last_norm[1] * (screen_h - 1)))))
                    os_ctrl.move_to(px, py)

                    if cfg.dwell_enabled and not blink_detector.is_blinking:
                        d_state = dwell.update(px, py, now_s)
                        dwell_progress = d_state.progress
                        if d_state.triggered:
                            os_ctrl.left_click(px, py)
                            last_event = f"Dwell click ({px}, {py})"

                    if cfg.scroll_enabled:
                        direction, delta = scroller.update(last_norm[1], now_s)
                        if delta != 0:
                            os_ctrl.scroll(delta)
                            last_event = f"Scroll {direction}"

            hud = _draw_hud(
                frame,
                sample,
                cfg,
                fps_smooth,
                paused,
                os_ctrl.dry_run,
                dwell_progress,
                last_event,
                last_norm,
            )
            cv2.imshow("EyeText Desktop Eye Control", hud)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key == ord(" "):
                paused = not paused
                dwell.reset()
                smoother.reset()
                last_event = "Paused" if paused else "Resumed"
            elif key in (ord("r"), ord("R")) and sample.face_present:
                baseline = (sample.fused_x, sample.fused_y)
                smoother.reset()
                last_event = "Quick-centered baseline"
            elif key in (ord("d"), ord("D")):
                os_ctrl.dry_run = not os_ctrl.dry_run
                last_event = f"Dry-run: {'ON' if os_ctrl.dry_run else 'OFF'}"
            elif key in (ord("c"), ord("C")):
                report = run_calibration_routine(cap, tracker, calibrator, cfg, (screen_w, screen_h))
                if report is not None:
                    last_event = f"Recalibrated: {report.quality_label} ({report.mean_error_px:.0f}px)"
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
