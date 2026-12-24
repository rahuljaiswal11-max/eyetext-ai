"""EyeText AI — 3D Corneal Ray-Tracing, Binocular Vergence & Burst SNR Engine.

Provides physics-grounded geometry and signal-processing primitives shared
between the Python inference backend and unit tests:
  - 3D corneal surface normal estimation from iris displacement & head pose
  - Binocular vergence angle (°) & pinhole eye-to-screen distance (cm)
  - High-frequency noise floor estimation & Signal-to-Noise Ratio (dB)
  - Specular glint masking/inpainting + adaptive CLAHE multi-frame burst stacking
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class VergenceEstimate:
    """3D binocular vergence & corneal ray-intersection estimate."""

    distance_cm: float
    vergence_angle_deg: float
    left_normal: tuple[float, float, float]
    right_normal: tuple[float, float, float]
    intersection_cm: tuple[float, float, float]


@dataclass(frozen=True)
class BurstStackResult:
    """Output of multi-frame corneal burst stacking with SNR telemetry."""

    stacked: np.ndarray
    enhanced: np.ndarray
    single_snr_db: float
    stacked_snr_db: float
    snr_gain_db: float
    frame_count: int


def _normalize_vec3(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (vx / mag, vy / mag, vz / mag)


def estimate_corneal_normal(
    gaze_offset_x: float,
    gaze_offset_y: float,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Estimate unit 3D corneal surface normal (x=right, y=up, z=forward toward camera).

    Combines horizontal/vertical iris displacement relative to eye socket
    bounds (`[-1, 1]`) with global head orientation Euler angles.
    """
    yaw_rad = math.radians(yaw_deg) + gaze_offset_x * math.radians(28.0)
    pitch_rad = math.radians(pitch_deg) + gaze_offset_y * math.radians(22.0)
    nx = math.sin(yaw_rad) * math.cos(pitch_rad)
    ny = math.sin(pitch_rad)
    nz = math.cos(yaw_rad) * math.cos(pitch_rad)
    return _normalize_vec3(nx, ny, nz)


def estimate_binocular_vergence(
    ipd_px: float,
    frame_width_px: float,
    *,
    horizontal_fov_deg: float = 60.0,
    physical_ipd_cm: float = 6.3,
    left_gaze_offset_x: float = 0.0,
    right_gaze_offset_x: float = 0.0,
    gaze_offset_y: float = 0.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> VergenceEstimate:
    """Compute eye-to-screen distance (cm), binocular vergence angle (°), and 3D rays.

    Uses pinhole camera geometry:
        f_px = (W / 2) / tan(HFOV / 2)
        Z_cm = (physical_IPD_cm * f_px) / IPD_px
    And computes the convergence angle between left and right gaze vectors:
        theta = 2 * atan((physical_IPD_cm / 2) / Z_cm)
    """
    if ipd_px <= 1e-3 or frame_width_px <= 1e-3:
        raise ValueError("ipd_px and frame_width_px must be positive.")
    if horizontal_fov_deg <= 1.0 or horizontal_fov_deg >= 179.0:
        raise ValueError("horizontal_fov_deg must be in (1, 179).")

    half_fov_rad = math.radians(horizontal_fov_deg / 2.0)
    focal_px = (frame_width_px / 2.0) / math.tan(half_fov_rad)
    distance_cm = max(8.0, min(250.0, (physical_ipd_cm * focal_px) / ipd_px))

    # Binocular vergence angle from baseline + any subtle inward eye convergence.
    geom_vergence_rad = 2.0 * math.atan((physical_ipd_cm / 2.0) / distance_cm)
    gaze_conv_deg = max(0.0, (left_gaze_offset_x - right_gaze_offset_x) * 14.0)
    vergence_angle_deg = max(0.5, math.degrees(geom_vergence_rad) + gaze_conv_deg)

    # Corneal surface normals pointing toward camera / display plane.
    half_v = math.radians(vergence_angle_deg / 2.0)
    left_n = estimate_corneal_normal(
        left_gaze_offset_x + math.sin(half_v) * 0.35,
        gaze_offset_y,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
    )
    right_n = estimate_corneal_normal(
        right_gaze_offset_x - math.sin(half_v) * 0.35,
        gaze_offset_y,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
    )

    # Midpoint intersection estimate along the forward ray at depth Z.
    avg_x = (left_n[0] + right_n[0]) * 0.5
    avg_y = (left_n[1] + right_n[1]) * 0.5
    intersection = (
        round(avg_x * distance_cm, 2),
        round(avg_y * distance_cm, 2),
        round(distance_cm, 2),
    )

    return VergenceEstimate(
        distance_cm=round(distance_cm, 1),
        vergence_angle_deg=round(vergence_angle_deg, 2),
        left_normal=left_n,
        right_normal=right_n,
        intersection_cm=intersection,
    )


def estimate_noise_std(gray: np.ndarray) -> float:
    """Robustly estimate additive sensor noise std via Immerkaer's 3x3 Laplacian kernel."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    arr = gray.astype(np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 1.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    resp = cv2.filter2D(arr, cv2.CV_64F, kernel)
    # Trim outermost border affected by convolution padding.
    inner = resp[1:-1, 1:-1] if resp.shape[0] > 4 and resp.shape[1] > 4 else resp
    sigma = float(np.mean(np.abs(inner)) * math.sqrt(math.pi / 2.0) / 6.0)
    return max(sigma, 1e-3)


def compute_snr_db(frame: np.ndarray) -> float:
    """Compute image Signal-to-Noise Ratio in decibels (dB)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    signal_std = max(float(np.std(gray.astype(np.float64))), 1e-3)
    noise_std = estimate_noise_std(gray)
    return float(20.0 * math.log10(signal_std / noise_std))


def inpaint_specular_hotspots(frame: np.ndarray, sat_threshold: int = 252, max_area_ratio: float = 0.04) -> np.ndarray:
    """Mask & inpaint tiny saturated specular pinpoints while preserving large text patches."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape[:2]
    max_area = max(12.0, h * w * max_area_ratio)

    _, sat_mask = cv2.threshold(gray, sat_threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    glint_mask = np.zeros_like(sat_mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 1.0 <= area <= max_area:
            cv2.drawContours(glint_mask, [cnt], -1, 255, -1)

    if not np.any(glint_mask > 0):
        return frame.copy()
    glint_mask = cv2.dilate(glint_mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(frame, glint_mask, 3, cv2.INPAINT_TELEA)


def stack_burst_frames(
    frames: Sequence[np.ndarray],
    *,
    clahe_clip: float = 3.0,
    sharpen_amount: float = 1.35,
    inpaint_glint: bool = True,
) -> BurstStackResult:
    """Average a burst of eye frames, suppress specular pinpoints, and measure SNR gain (+dB)."""
    if not frames:
        raise ValueError("frames must be non-empty.")

    ref_h, ref_w = frames[0].shape[:2]
    aligned = []
    for f in frames:
        if f.shape[:2] != (ref_h, ref_w):
            f = cv2.resize(f, (ref_w, ref_h), interpolation=cv2.INTER_CUBIC)
        aligned.append(f.astype(np.float32))

    stacked_raw = np.clip(np.mean(aligned, axis=0), 0, 255).astype(np.uint8)
    single_snr = compute_snr_db(frames[0])
    stacked_snr = compute_snr_db(stacked_raw)
    gain_db = stacked_snr - single_snr

    cleaned = inpaint_specular_hotspots(stacked_raw) if inpaint_glint else stacked_raw.copy()
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) if cleaned.ndim == 3 else cleaned
    clahe = cv2.createCLAHE(clipLimit=max(0.5, clahe_clip), tileGridSize=(6, 6))
    enhanced = clahe.apply(gray)
    if sharpen_amount > 0:
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.4)
        enhanced = cv2.addWeighted(enhanced, 1.0 + sharpen_amount, blur, -sharpen_amount, 0)

    return BurstStackResult(
        stacked=stacked_raw,
        enhanced=enhanced,
        single_snr_db=round(single_snr, 2),
        stacked_snr_db=round(stacked_snr, 2),
        snr_gain_db=round(gain_db, 2),
        frame_count=len(frames),
    )
