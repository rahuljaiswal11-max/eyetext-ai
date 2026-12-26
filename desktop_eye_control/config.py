"""Typed configuration for local desktop eye-control automation."""

from dataclasses import dataclass
from typing import Literal

TrackingMode = Literal["hybrid", "iris"]
FilterType = Literal["kalman", "ema"]


@dataclass
class EyeControlConfig:
    """Central tuning knobs for gaze tracking, smoothing, triggers, and safety."""

    # Camera capture
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    mirror: bool = True

    # Tracking fusion (hybrid combines iris ratio + head pose for stability)
    tracking_mode: TrackingMode = "hybrid"
    hybrid_eye_weight: float = 0.48
    hybrid_head_weight: float = 0.52
    yaw_full_range_deg: float = 26.0
    pitch_full_range_deg: float = 20.0
    sensitivity: float = 1.0

    # Smoothing filter ("kalman" or "ema")
    filter_type: FilterType = "kalman"
    kalman_process_noise: float = 0.015
    kalman_measurement_noise: float = 0.08
    ema_min_alpha: float = 0.10
    ema_max_alpha: float = 0.62
    ema_speed_scale: float = 6.5
    dead_zone_norm: float = 0.004

    # Calibration
    calibration_points: int = 5  # 5 or 9
    cal_settle_frames: int = 6
    cal_collect_frames: int = 18

    # Gaze dwell-to-click
    dwell_enabled: bool = True
    dwell_seconds: float = 1.25
    dwell_radius_px: float = 48.0
    dwell_cooldown_seconds: float = 0.9

    # Edge scrolling
    scroll_enabled: bool = True
    scroll_zone_ratio: float = 0.09
    scroll_interval_seconds: float = 0.08
    scroll_step: int = 110

    # Blink gestures (secondary commands)
    blink_gestures_enabled: bool = True
    blink_ear_threshold: float = 0.21
    blink_min_ms: float = 90.0
    prolonged_blink_min_ms: float = 340.0
    prolonged_blink_max_ms: float = 980.0
    double_blink_window_ms: float = 700.0
    blink_cooldown_ms: float = 1100.0
    prolonged_blink_action: str = "enter"   # "enter" | "right_click" | "speak" | "none"
    double_blink_action: str = "speak"      # "speak" | "enter" | "right_click" | "none"

    # Safety
    tracking_loss_pause_seconds: float = 1.2
    dry_run: bool = False
    auto_zoom_preview: bool = True
    speak_message: str = "Hello, eye control is active."
