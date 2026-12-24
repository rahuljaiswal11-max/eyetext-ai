"""EyeText AI — Phase 2: Eye & Iris Region Detection.

Uses a two-stage strategy so the detector works on both:
  1. Full-face / webcam shots (OpenCV Haar cascade eye detector).
  2. Macro close-up single-eye frames (contrast/sclera-iris contour fallback),
     where Haar cascades often fail because surrounding facial landmarks are
     cropped out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class EyeDetection:
    """Detected eye region and estimated iris/cornea geometry."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h) in full frame coordinates
    iris_center: tuple[int, int]     # (cx, cy) in full frame coordinates
    iris_radius: int
    method: str                      # "haar", "contour_iris", or "fallback_center"
    confidence: float                # 0.0 - 1.0 heuristic confidence


class EyeDetector:
    """Detects the eye bounding box and estimates iris/cornea bounds."""

    def __init__(self, min_eye_size: int = 40) -> None:
        self.min_eye_size = min_eye_size
        self._eye_cascade = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        cv_data = getattr(cv2, "data", None)
        if cascade_cls is not None and cv_data is not None and hasattr(cv_data, "haarcascades"):
            cascade_path = cv_data.haarcascades + "haarcascade_eye.xml"
            clf = cascade_cls(cascade_path)
            if not clf.empty():
                self._eye_cascade = clf

    def detect(self, frame: np.ndarray) -> EyeDetection:
        """Return the highest-confidence eye detection for `frame`."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]

        # Strategy 1: OpenCV Haar cascade (best for standard webcam face/eye shots).
        haar_det = self._detect_haar(gray)
        if haar_det is not None:
            # Refine iris center & radius inside the Haar box using dark-region contour.
            x, y, bw, bh = haar_det
            roi = gray[y : y + bh, x : x + bw]
            iris = self._estimate_iris_in_roi(roi)
            if iris is not None:
                icx, icy, ir, iconf = iris
                return EyeDetection(
                    bbox=haar_det,
                    iris_center=(x + icx, y + icy),
                    iris_radius=ir,
                    method="haar",
                    confidence=min(0.98, 0.55 + 0.43 * iconf),
                )
            return EyeDetection(
                bbox=haar_det,
                iris_center=(x + bw // 2, y + bh // 2),
                iris_radius=max(12, int(min(bw, bh) * 0.36)),
                method="haar",
                confidence=0.65,
            )

        # Strategy 2: Macro sclera/iris contour detection (best for close-ups).
        macro_det = self._detect_macro_iris(gray)
        if macro_det is not None:
            return macro_det

        # Strategy 3: Safe center-ROI fallback so downstream stages never crash.
        rw, rh = int(w * 0.46), int(h * 0.34)
        x = (w - rw) // 2
        y = (h - rh) // 2
        return EyeDetection(
            bbox=(x, y, rw, rh),
            iris_center=(w // 2, h // 2),
            iris_radius=max(16, int(min(rw, rh) * 0.36)),
            method="fallback_center",
            confidence=0.25,
        )

    def _detect_haar(self, gray: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        if self._eye_cascade is None or self._eye_cascade.empty():
            return None
        eq = cv2.equalizeHist(gray)
        boxes = self._eye_cascade.detectMultiScale(
            eq,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(self.min_eye_size, self.min_eye_size),
        )
        if len(boxes) == 0:
            return None

        h, w = gray.shape[:2]
        cx_frame, cy_frame = w / 2.0, h / 2.0

        def score_box(box: tuple[int, int, int, int]) -> float:
            bx, by, bw, bh = box
            area_score = (bw * bh) / float(w * h)
            bx_c, by_c = bx + bw / 2.0, by + bh / 2.0
            dist = np.hypot(bx_c - cx_frame, by_c - cy_frame) / np.hypot(w, h)
            return area_score * 2.0 + (1.0 - dist)

        best = max((tuple(int(v) for v in b) for b in boxes), key=score_box)
        return best

    def _detect_macro_iris(self, gray: np.ndarray) -> Optional[EyeDetection]:
        """Locate the bright sclera oval and the darker circular iris inside it."""
        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # Find bright sclera-like region relative to frame statistics.
        # Compute percentile above dark frame border so skin blur doesn't swallow the sclera.
        thresh_val = float(np.clip(np.percentile(blurred, 90), 145, 225))
        _, sclera_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        sclera_mask = cv2.morphologyEx(sclera_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        sclera_mask = cv2.morphologyEx(sclera_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(sclera_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bbox: Optional[tuple[int, int, int, int]] = None
        best_cnt: Optional[np.ndarray] = None
        best_score = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < (w * h * 0.015) or area > (w * h * 0.85):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / float(max(bh, 1))
            if aspect < 0.7 or aspect > 3.6:
                continue
            hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            solidity = area / hull_area
            score = (area / float(w * h)) * solidity
            if score > best_score:
                best_score = score
                best_bbox = (x, y, bw, bh)
                best_cnt = cnt

        if best_bbox is None or best_cnt is None:
            return None

        x, y, bw, bh = best_bbox
        # Pad bbox slightly so eyelids / full cornea edge remain inside ROI.
        pad_x = int(bw * 0.08)
        pad_y = int(bh * 0.14)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        roi = gray[y1:y2, x1:x2]

        # Build a filled sclera mask (convex hull closes the dark iris opening inside it).
        hull = cv2.convexHull(best_cnt)
        full_sclera_hull = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(full_sclera_hull, [hull], -1, 255, -1)
        roi_sclera_mask = full_sclera_hull[y1:y2, x1:x2]

        iris = self._estimate_iris_in_roi(roi, valid_mask=roi_sclera_mask)
        if iris is not None:
            icx, icy, ir, iconf = iris
            return EyeDetection(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                iris_center=(x1 + icx, y1 + icy),
                iris_radius=ir,
                method="contour_iris",
                confidence=float(np.clip(0.55 + 0.4 * iconf, 0.0, 0.96)),
            )

        return EyeDetection(
            bbox=(x1, y1, x2 - x1, y2 - y1),
            iris_center=(x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2),
            iris_radius=max(16, int(min(x2 - x1, y2 - y1) * 0.36)),
            method="contour_iris",
            confidence=0.62,
        )

    def _estimate_iris_in_roi(
        self,
        roi_gray: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Optional[tuple[int, int, int, float]]:
        """Estimate circular iris center, radius, and circularity inside an eye ROI."""
        rh, rw = roi_gray.shape[:2]
        if rh < 24 or rw < 24:
            return None

        blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        # Fill bright specular highlights slightly so the cornea glint doesn't split the iris.
        glint_thresh = float(np.clip(np.percentile(blurred, 94), 195, 250))
        _, glint_mask = cv2.threshold(blurred, glint_thresh, 255, cv2.THRESH_BINARY)
        glint_mask = cv2.dilate(glint_mask, np.ones((5, 5), np.uint8), iterations=1)
        inpainted = cv2.inpaint(blurred, glint_mask, 5, cv2.INPAINT_TELEA)

        sample_px = inpainted[valid_mask > 0] if (valid_mask is not None and np.any(valid_mask > 0)) else inpainted.ravel()
        # Isolate darker iris+pupil against the lighter sclera.
        low_thresh = float(np.clip(np.percentile(sample_px, 32), 25, 145))
        _, dark_mask = cv2.threshold(inpainted, low_thresh, 255, cv2.THRESH_BINARY_INV)
        if valid_mask is not None:
            dark_mask = cv2.bitwise_and(dark_mask, valid_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[tuple[int, int, int, float]] = None
        best_score = 0.0

        roi_cx, roi_cy = rw / 2.0, rh / 2.0
        # An iris sits inside the sclera opening, so its radius cannot exceed ~48% of eye height.
        max_r = min(rw, rh) * 0.48
        min_r = max(10.0, min(rw, rh) * 0.14)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < np.pi * (min_r * 0.7) ** 2:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < min_r or radius > max_r:
                continue
            circle_area = max(np.pi * radius * radius, 1.0)
            fill_ratio = min(1.0, area / circle_area)
            center_dist = np.hypot(cx - roi_cx, cy - roi_cy) / max(np.hypot(rw, rh), 1.0)
            center_score = max(0.0, 1.0 - center_dist * 1.8)
            score = fill_ratio * 0.65 + center_score * 0.35
            if score > best_score and fill_ratio > 0.35:
                best_score = score
                best = (int(round(cx)), int(round(cy)), int(round(radius)), float(score))

        return best

    @staticmethod
    def draw_detection(frame: np.ndarray, det: EyeDetection) -> np.ndarray:
        """Return an annotated visualization of the detected eye and iris."""
        vis = frame.copy()
        x, y, w, h = det.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 160), 2)
        cv2.circle(vis, det.iris_center, det.iris_radius, (255, 190, 40), 2, cv2.LINE_AA)
        cv2.circle(vis, det.iris_center, 3, (0, 120, 255), -1, cv2.LINE_AA)
        label = f"Eye ({det.method}) conf={det.confidence:.2f}"
        cv2.putText(
            vis,
            label,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 220, 160),
            2,
            cv2.LINE_AA,
        )
        return vis
