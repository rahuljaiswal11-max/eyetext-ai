"""EyeText AI — Phases 3 & 4: Corneal Reflection Detection & Extraction.

Isolates bright specular reflection patch(es) lying on the cornea/iris surface
while suppressing background sclera highlights and tiny sensor hot-pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .eye_detector import EyeDetection


@dataclass(frozen=True)
class ReflectionExtraction:
    """Result of detecting and cropping the best corneal reflection patch."""

    found: bool
    bbox: tuple[int, int, int, int]    # (x, y, w, h) in full frame coordinates
    patch: np.ndarray                  # Cropped BGR reflection patch (padded)
    mask: np.ndarray                   # Binary mask (full frame size, 0/255)
    patch_mask: np.ndarray             # Binary mask cropped to `patch`
    confidence: float                  # 0.0 - 1.0 heuristic score
    candidate_count: int               # Number of valid candidates evaluated


class ReflectionExtractor:
    """Detects and extracts the corneal reflection ROI from an eye frame."""

    def __init__(
        self,
        threshold_percentile: float = 92.0,
        min_area_px: int = 120,
        crop_pad_ratio: float = 0.16,
    ) -> None:
        self.threshold_percentile = threshold_percentile
        self.min_area_px = min_area_px
        self.crop_pad_ratio = crop_pad_ratio

    def extract(
        self,
        frame: np.ndarray,
        eye: EyeDetection,
        *,
        manual_threshold: Optional[int] = None,
    ) -> ReflectionExtraction:
        """Locate and extract the strongest corneal reflection inside the iris."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        # Constrain search strictly inside the inner corneal disc (avoids bright sclera rim).
        cornea_mask = np.zeros((h, w), dtype=np.uint8)
        search_r = max(14, int(eye.iris_radius * 0.86))
        cv2.circle(cornea_mask, eye.iris_center, search_r, 255, -1)

        cornea_pixels = gray[cornea_mask > 0]
        if cornea_pixels.size == 0:
            return self._empty_result(frame, eye)

        if manual_threshold is not None:
            thresh_val = int(np.clip(manual_threshold, 80, 250))
        else:
            # Blend Otsu with percentile midpoint so low-contrast reflections stay intact
            # while dark iris pixels stay suppressed.
            p_low = float(np.percentile(cornea_pixels, 55))
            p_high = float(np.percentile(cornea_pixels, self.threshold_percentile))
            otsu_val, _ = cv2.threshold(cornea_pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh_val = int(np.clip(max(float(otsu_val), (p_low + p_high) * 0.56), 115, 240))

        _, raw_mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        raw_mask = cv2.bitwise_and(raw_mask, cornea_mask)

        # Fill dark character strokes inside the bright reflection patch without
        # bridging large iris gaps to the sclera edge.
        close_k = int(np.clip(int(search_r * 0.09) | 1, 5, 13))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        clean_mask = cv2.bitwise_and(clean_mask, cornea_mask)

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cornea_area = max(float(np.pi * search_r * search_r), 1.0)
        min_area = max(self.min_area_px, int(cornea_area * 0.012))
        max_area = int(cornea_area * 0.72)

        scored: list[tuple[float, np.ndarray, tuple[int, int, int, int]]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cnt_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)

            mean_lum = float(gray[cnt_mask > 0].mean())
            contrast = mean_lum - float(np.median(cornea_pixels))
            hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            solidity = area / hull_area
            dist = np.hypot(
                (x + bw / 2.0) - eye.iris_center[0],
                (y + bh / 2.0) - eye.iris_center[1],
            ) / max(float(search_r), 1.0)
            center_bonus = max(0.0, 1.0 - dist * 0.5)
            # Prefer moderately sized, solid, bright patches (typical of screen reflections).
            size_score = min(1.0, area / (cornea_area * 0.22))
            lum_score = np.clip(contrast / 130.0, 0.0, 1.0)
            score = 0.40 * lum_score + 0.25 * solidity + 0.20 * size_score + 0.15 * center_bonus
            scored.append((float(score), cnt_mask, (x, y, bw, bh)))

        if not scored:
            return self._empty_result(frame, eye)

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_mask, (bx, by, bw, bh) = scored[0]

        # Pad the cropped reflection so outer character edges aren't clipped.
        pad = max(6, int(max(bw, bh) * self.crop_pad_ratio))
        x1 = max(0, bx - pad)
        y1 = max(0, by - pad)
        x2 = min(w, bx + bw + pad)
        y2 = min(h, by + bh + pad)

        patch = frame[y1:y2, x1:x2].copy()
        patch_mask = best_mask[y1:y2, x1:x2].copy()

        return ReflectionExtraction(
            found=True,
            bbox=(x1, y1, x2 - x1, y2 - y1),
            patch=patch,
            mask=best_mask,
            patch_mask=patch_mask,
            confidence=float(np.clip(best_score, 0.0, 0.99)),
            candidate_count=len(scored),
        )

    def _empty_result(self, frame: np.ndarray, eye: EyeDetection) -> ReflectionExtraction:
        h, w = frame.shape[:2]
        r = max(12, int(eye.iris_radius * 0.6))
        x1 = max(0, eye.iris_center[0] - r)
        y1 = max(0, eye.iris_center[1] - r)
        x2 = min(w, eye.iris_center[0] + r)
        y2 = min(h, eye.iris_center[1] + r)
        return ReflectionExtraction(
            found=False,
            bbox=(x1, y1, x2 - x1, y2 - y1),
            patch=frame[y1:y2, x1:x2].copy(),
            mask=np.zeros((h, w), dtype=np.uint8),
            patch_mask=np.zeros((y2 - y1, x2 - x1), dtype=np.uint8),
            confidence=0.0,
            candidate_count=0,
        )

    @staticmethod
    def draw_extraction(
        frame: np.ndarray,
        eye: EyeDetection,
        ext: ReflectionExtraction,
    ) -> np.ndarray:
        """Render the extracted reflection overlay on the frame."""
        vis = frame.copy()
        if ext.found:
            tint = np.zeros_like(vis)
            tint[ext.mask > 0] = (0, 215, 255)
            vis = cv2.addWeighted(vis, 0.85, tint, 0.35, 0)
            x, y, w, h = ext.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 215, 255), 2)
            cv2.putText(
                vis,
                f"Reflection conf={ext.confidence:.2f}",
                (x, max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(vis, eye.iris_center, eye.iris_radius, (0, 90, 255), 2)
            cv2.putText(
                vis,
                "No reflection found",
                (max(12, eye.bbox[0]), max(22, eye.bbox[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 90, 255),
                2,
                cv2.LINE_AA,
            )
        return vis
