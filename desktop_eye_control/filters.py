"""Coordinate smoothing filters (2D Kalman, Adaptive EMA) and outlier helpers."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


def trimmed_median(values: Iterable[float], trim_ratio: float = 0.2) -> float:
    """Return a robust trimmed median that resists blink/saccade spikes."""
    arr = sorted(float(v) for v in values)
    if not arr:
        return 0.0
    trim = int(len(arr) * trim_ratio) if len(arr) >= 6 else 0
    sliced = arr[trim : len(arr) - trim] if trim > 0 else arr
    mid = len(sliced) // 2
    if len(sliced) % 2 == 1:
        return sliced[mid]
    return (sliced[mid - 1] + sliced[mid]) / 2.0


class KalmanGazeFilter2D:
    """Constant-velocity 2D Kalman filter for smooth, low-latency gaze cursor tracking.

    State vector: [x, y, vx, vy]^T
    Measurement:  [x, y]^T
    """

    def __init__(
        self,
        process_noise: float = 0.015,
        measurement_noise: float = 0.08,
        dead_zone: float = 0.003,
    ) -> None:
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self.dead_zone = float(dead_zone)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self._last_output: Tuple[float, float] | None = None

        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.R = np.eye(2, dtype=np.float64) * self.measurement_noise
        self.I = np.eye(4, dtype=np.float64)

    def reset(self) -> None:
        self.x = None
        self.P = None
        self._last_output = None

    def update(self, meas_x: float, meas_y: float, dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        dt = max(1e-3, min(0.25, float(dt)))
        z = np.array([[float(meas_x)], [float(meas_y)]], dtype=np.float64)

        if self.x is None or self.P is None:
            self.x = np.array([[z[0, 0]], [z[1, 0]], [0.0], [0.0]], dtype=np.float64)
            self.P = np.eye(4, dtype=np.float64) * 0.5
            self._last_output = (float(z[0, 0]), float(z[1, 0]))
            return self._last_output

        # Predict step
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = np.eye(4, dtype=np.float64) * (self.process_noise * max(dt * 30.0, 0.25))
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        # Update step
        y = z - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        self.P = (self.I - K @ self.H) @ P_pred

        fx, fy = float(self.x[0, 0]), float(self.x[1, 0])
        if self._last_output is not None:
            if math.hypot(fx - self._last_output[0], fy - self._last_output[1]) < self.dead_zone:
                return self._last_output

        self._last_output = (fx, fy)
        return self._last_output


class AdaptiveEMASmoother2D:
    """Velocity-adaptive Exponential Moving Average smoother with jitter dead-zone."""

    def __init__(
        self,
        min_alpha: float = 0.10,
        max_alpha: float = 0.62,
        speed_scale: float = 6.5,
        dead_zone: float = 0.004,
    ) -> None:
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.speed_scale = float(speed_scale)
        self.dead_zone = float(dead_zone)
        self._x: float | None = None
        self._y: float | None = None

    def reset(self) -> None:
        self._x = None
        self._y = None

    def update(self, raw_x: float, raw_y: float, dt: float = 1.0 / 30.0) -> Tuple[float, float]:
        del dt  # velocity measured per update step
        if self._x is None or self._y is None:
            self._x = float(raw_x)
            self._y = float(raw_y)
            return self._x, self._y

        speed = math.hypot(raw_x - self._x, raw_y - self._y)
        if speed < self.dead_zone:
            return self._x, self._y

        adaptive = min(1.0, speed * self.speed_scale)
        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * adaptive
        self._x = self._x + alpha * (raw_x - self._x)
        self._y = self._y + alpha * (raw_y - self._y)
        return self._x, self._y
