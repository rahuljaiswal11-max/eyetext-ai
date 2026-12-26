"""5-point and 9-point Z-score standardized gaze calibrator with error vectors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np


def get_calibration_targets(count: int = 5) -> List[Tuple[float, float]]:
    """Return normalized viewport targets (x, y in [0..1])."""
    if count == 9:
        return [
            (0.10, 0.12), (0.50, 0.12), (0.90, 0.12),
            (0.10, 0.50), (0.50, 0.50), (0.90, 0.50),
            (0.10, 0.88), (0.50, 0.88), (0.90, 0.88),
        ]
    return [
        (0.12, 0.14),
        (0.88, 0.14),
        (0.50, 0.50),
        (0.12, 0.86),
        (0.88, 0.86),
    ]


@dataclass
class CalibrationPointError:
    """Error vector between intended calibration target and fitted prediction."""

    target_norm: Tuple[float, float]
    pred_norm: Tuple[float, float]
    error_norm: float
    error_px: float


@dataclass
class CalibrationReport:
    """Summary accuracy diagnostics produced after fitting calibration."""

    sample_count: int
    mean_error_norm: float
    mean_error_px: float
    quality_label: str
    spread_warning: bool
    point_errors: List[CalibrationPointError] = field(default_factory=list)


class GazeCalibrator:
    """Maps raw normalized gaze (gx, gy) -> screen (sx, sy) via standardized ridge regression.

    Z-score standardization prevents narrow webcam iris sweeps (±0.06) from
    being shrunk back toward the center by ridge regularization.
    """

    def __init__(self) -> None:
        self.samples: List[Tuple[float, float, float, float]] = []
        self.wx: np.ndarray | None = None
        self.wy: np.ndarray | None = None
        self.mean_gx: float = 0.5
        self.mean_gy: float = 0.5
        self.std_gx: float = 1.0
        self.std_gy: float = 1.0
        self.last_report: CalibrationReport | None = None

    def reset(self) -> None:
        self.samples.clear()
        self.wx = None
        self.wy = None
        self.mean_gx = 0.5
        self.mean_gy = 0.5
        self.std_gx = 1.0
        self.std_gy = 1.0
        self.last_report = None

    @property
    def is_calibrated(self) -> bool:
        return self.wx is not None and self.wy is not None

    def add_sample(self, gx: float, gy: float, target_x: float, target_y: float) -> None:
        self.samples.append((float(gx), float(gy), float(target_x), float(target_y)))

    def _basis(self, gx: float, gy: float) -> np.ndarray:
        zx = (gx - self.mean_gx) / self.std_gx
        zy = (gy - self.mean_gy) / self.std_gy
        return np.array([1.0, zx, zy, zx * zy], dtype=np.float64)

    def fit(self, screen_w: int = 1920, screen_h: int = 1080) -> CalibrationReport:
        if len(self.samples) < 4:
            raise ValueError("Need at least 4 calibration samples to fit gaze model.")

        arr = np.asarray(self.samples, dtype=np.float64)
        gxs, gys, txs, tys = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

        self.mean_gx = float(np.mean(gxs))
        self.mean_gy = float(np.mean(gys))
        raw_std_x = float(np.std(gxs))
        raw_std_y = float(np.std(gys))
        self.std_gx = max(raw_std_x, 0.008)
        self.std_gy = max(raw_std_y, 0.008)

        X = np.vstack([self._basis(gx, gy) for gx, gy in zip(gxs, gys)])
        lam = 0.035 if len(self.samples) <= 5 else 0.015
        reg = np.eye(X.shape[1], dtype=np.float64) * lam
        reg[0, 0] = 0.0  # Do not regularize intercept

        xtx = X.T @ X + reg
        self.wx = np.linalg.solve(xtx, X.T @ txs)
        self.wy = np.linalg.solve(xtx, X.T @ tys)

        point_errors: List[CalibrationPointError] = []
        for gx, gy, tx, ty in self.samples:
            px, py = self.predict_norm(gx, gy)
            err_norm = math.hypot(px - tx, py - ty)
            err_px = math.hypot((px - tx) * screen_w, (py - ty) * screen_h)
            point_errors.append(
                CalibrationPointError(
                    target_norm=(float(tx), float(ty)),
                    pred_norm=(round(px, 4), round(py, 4)),
                    error_norm=round(err_norm, 4),
                    error_px=round(err_px, 1),
                )
            )

        mean_err_norm = float(np.mean([p.error_norm for p in point_errors]))
        mean_err_px = float(np.mean([p.error_px for p in point_errors]))
        if mean_err_norm <= 0.07:
            quality = "Excellent"
        elif mean_err_norm <= 0.13:
            quality = "Good"
        elif mean_err_norm <= 0.21:
            quality = "Fair"
        else:
            quality = "Needs Recalibration"

        report = CalibrationReport(
            sample_count=len(self.samples),
            mean_error_norm=round(mean_err_norm, 4),
            mean_error_px=round(mean_err_px, 1),
            quality_label=quality,
            spread_warning=(raw_std_x < 0.012 or raw_std_y < 0.012),
            point_errors=point_errors,
        )
        self.last_report = report
        return report

    def predict_norm(
        self,
        gx: float,
        gy: float,
        sensitivity: float = 1.0,
        baseline: Tuple[float, float] = (0.5, 0.5),
        uncalibrated_gain: float = 3.4,
    ) -> Tuple[float, float]:
        if not self.is_calibrated:
            sx = 0.5 + (gx - baseline[0]) * uncalibrated_gain * sensitivity
            sy = 0.5 + (gy - baseline[1]) * uncalibrated_gain * sensitivity
        else:
            f = self._basis(gx, gy)
            px = float(f @ self.wx)
            py = float(f @ self.wy)
            sx = 0.5 + (px - 0.5) * sensitivity
            sy = 0.5 + (py - 0.5) * sensitivity
        return max(0.0, min(1.0, sx)), max(0.0, min(1.0, sy))

    def predict_screen_px(
        self,
        gx: float,
        gy: float,
        screen_w: int,
        screen_h: int,
        sensitivity: float = 1.0,
        baseline: Tuple[float, float] = (0.5, 0.5),
    ) -> Tuple[int, int]:
        nx, ny = self.predict_norm(gx, gy, sensitivity=sensitivity, baseline=baseline)
        x = int(round(max(1, min(screen_w - 2, nx * (screen_w - 1)))))
        y = int(round(max(1, min(screen_h - 2, ny * (screen_h - 1)))))
        return x, y


def render_error_vector_map(
    report: CalibrationReport,
    width: int = 720,
    height: int = 440,
) -> np.ndarray:
    """Render calibration target rings, fitted points, and connecting error vectors."""
    canvas = np.full((height, width, 3), (18, 22, 30), dtype=np.uint8)
    for i in range(1, 4):
        cv2.line(canvas, (width * i // 4, 0), (width * i // 4, height), (36, 44, 58), 1)
        cv2.line(canvas, (0, height * i // 4), (width, height * i // 4), (36, 44, 58), 1)

    for pe in report.point_errors:
        tx = int(pe.target_norm[0] * (width - 1))
        ty = int(pe.target_norm[1] * (height - 1))
        px = int(pe.pred_norm[0] * (width - 1))
        py = int(pe.pred_norm[1] * (height - 1))
        cv2.arrowedLine(canvas, (tx, ty), (px, py), (60, 190, 255), 2, tipLength=0.28)
        cv2.circle(canvas, (tx, ty), 9, (255, 190, 0), 2)
        cv2.circle(canvas, (px, py), 5, (80, 220, 120), -1)
        cv2.putText(
            canvas,
            f"{pe.error_px:.0f}px",
            (tx + 12, max(18, ty - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (215, 225, 238),
            1,
            cv2.LINE_AA,
        )

    header = (
        f"Calibration: {report.quality_label} | Mean Error: {report.mean_error_px:.1f} px "
        f"({report.mean_error_norm * 100:.1f}% screen)"
    )
    cv2.putText(canvas, header, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Ring=Target  Dot=Fitted  Arrow=Error Vector  (Press any key to continue)",
        (16, height - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 178, 200),
        1,
        cv2.LINE_AA,
    )
    if report.spread_warning:
        cv2.putText(
            canvas,
            "WARNING: Low gaze span detected — follow each dot with eyes + slight head turn.",
            (16, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (80, 170, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
