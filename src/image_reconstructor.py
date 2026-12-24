"""EyeText AI — Phase 5: Corneal Reflection Image Reconstruction.

Transforms a tiny, curved, low-contrast corneal reflection patch into a crisp,
high-resolution, binarized image ready for OCR.

Steps performed:
  1. White-canvas isolation using the reflection mask (suppresses iris noise).
  2. Optional horizontal un-mirroring (corrects optical reflection inversion).
  3. Radial spherical/barrel distortion correction (`unwarp_k1`) to flatten
     curvature introduced by the convex cornea.
  4. High-order upscaling (cubic / Lanczos-4) to reach OCR-friendly pixel height.
  5. Illumination flattening + CLAHE local contrast enhancement.
  6. Unsharp mask sharpening.
  7. Adaptive / Otsu binarization with quiet white border padding for Tesseract.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ReconstructionConfig:
    """Tunable parameters for corneal reflection reconstruction."""

    unwarp_k1: float = 0.0         # Negative corrects barrel distortion (typical: -0.18 to 0.0)
    mirror_flip: bool = False      # Set True if reflection text is horizontally mirrored
    target_min_height: int = 220   # Upscale small patches to at least this pixel height
    clahe_clip: float = 3.0        # Adaptive local contrast strength for dim reflections
    sharpen_amount: float = 1.45   # Unsharp mask strength for thin strokes (e.g. "I", "L")
    border_pad: int = 28           # Quiet white margin around final OCR input
    denoise_strength: int = 5      # Gentle bilateral/median smoothing
    inpaint_glint: bool = True     # Mask & inpaint tiny saturated specular pinpoints


@dataclass(frozen=True)
class ReconstructionResult:
    """Intermediate and final reconstructed images for inspection and OCR."""

    unwarped_color: np.ndarray     # BGR image after mask isolation + un-mirror + unwarp
    enhanced_gray: np.ndarray      # Upscaled, flattened, contrast-enhanced grayscale image
    binary_ocr: np.ndarray         # Clean dark-text-on-white binary image for OCR
    binary_inverted: np.ndarray    # Light-text-on-dark polarity swapped copy


def apply_radial_unwarp(image: np.ndarray, k1: float) -> np.ndarray:
    """Apply inverse radial distortion (barrel/pincushion) centered on `image`."""
    if abs(k1) < 1e-4:
        return image.copy()

    h, w = image.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    norm = max(cx, cy, 1.0)

    ys, xs = np.indices((h, w), dtype=np.float32)
    nx = (xs - cx) / norm
    ny = (ys - cy) / norm
    r2 = nx * nx + ny * ny

    # Forward mapping for remap: sample distorted input pixel for each output pixel.
    factor = 1.0 + k1 * r2
    map_x = (nx * factor * norm + cx).astype(np.float32)
    map_y = (ny * factor * norm + cy).astype(np.float32)

    border_val = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _isolate_on_white(patch: np.ndarray, patch_mask: np.ndarray) -> np.ndarray:
    """Replace pixels outside the reflection mask with white to drop iris clutter."""
    if patch_mask is None or patch_mask.shape[:2] != patch.shape[:2] or not np.any(patch_mask > 0):
        return patch.copy()

    out = np.full_like(patch, 255)
    # Slightly erode mask edge to remove dark iris rim halo around the reflection.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(patch_mask, kernel, iterations=1)
    active = eroded if np.any(eroded > 0) else patch_mask
    out[active > 0] = patch[active > 0]
    return out


def reconstruct_reflection(
    patch: np.ndarray,
    patch_mask: np.ndarray | None = None,
    config: ReconstructionConfig | None = None,
) -> ReconstructionResult:
    """Reconstruct a corneal reflection patch into OCR-ready images."""
    if patch is None or patch.size == 0:
        raise ValueError("Reflection patch is empty.")
    cfg = config or ReconstructionConfig()

    isolated = (
        _isolate_on_white(patch, patch_mask)
        if patch_mask is not None
        else patch.copy()
    )

    if cfg.inpaint_glint:
        from .corneal_optics import inpaint_specular_hotspots
        isolated = inpaint_specular_hotspots(isolated)

    # Un-mirror if needed before unwarping & OCR.
    oriented = cv2.flip(isolated, 1) if cfg.mirror_flip else isolated

    # Flatten convex corneal curvature.
    unwarped = apply_radial_unwarp(oriented, cfg.unwarp_k1)

    # Upscale tiny corneal crops with Lanczos4 so OCR strokes have sufficient resolution.
    h, w = unwarped.shape[:2]
    scale = max(1.0, cfg.target_min_height / float(max(h, 1)))
    if w * scale < 320:
        scale = max(scale, 320.0 / float(max(w, 1)))
    scale = min(scale, 10.0)
    up_w = max(1, int(round(w * scale)))
    up_h = max(1, int(round(h * scale)))
    upscaled = cv2.resize(unwarped, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if upscaled.ndim == 3 else upscaled.copy()

    # Smooth sensor noise while keeping character edges intact.
    if cfg.denoise_strength > 0:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25 + cfg.denoise_strength * 4, sigmaSpace=25)

    # Local contrast enhancement (CLAHE) to boost dim reflection characters.
    clahe = cv2.createCLAHE(clipLimit=max(0.5, cfg.clahe_clip), tileGridSize=(6, 6))
    enhanced = clahe.apply(gray)

    # Unsharp masking to crisp soft reflection strokes.
    if cfg.sharpen_amount > 0:
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.6)
        enhanced = cv2.addWeighted(
            enhanced, 1.0 + cfg.sharpen_amount, blur, -cfg.sharpen_amount, 0
        )

    # Track which pixels belong to the actual reflection (ignoring padded white canvas).
    if patch_mask is not None and patch_mask.shape[:2] == patch.shape[:2] and np.any(patch_mask > 0):
        eroded_m = cv2.erode(patch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        active_src = eroded_m if np.any(eroded_m > 0) else patch_mask
        active_oriented = cv2.flip(active_src, 1) if cfg.mirror_flip else active_src
        active_unwarped = apply_radial_unwarp(active_oriented, cfg.unwarp_k1)
        active_up = cv2.resize(active_unwarped, (up_w, up_h), interpolation=cv2.INTER_NEAREST)
        # Ensure we only measure pixels genuinely inside the eroded highlight.
        active_bool = active_up > 127
    else:
        active_bool = np.ones_like(enhanced, dtype=bool)

    active_vals = enhanced[active_bool]
    contrast_span = (
        float(np.percentile(active_vals, 96) - np.percentile(active_vals, 4))
        if active_vals.size > 32
        else 0.0
    )

    # Blank-glint guard: if the reflection patch has very low internal contrast
    # (just uniform glare + sensor noise), skip Otsu so noise never becomes fake text.
    if contrast_span < 35.0:
        binary = np.full_like(enhanced, 255)
    else:
        otsu_t, _ = cv2.threshold(
            active_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        binary = np.full_like(enhanced, 255)
        binary[active_bool & (enhanced <= otsu_t)] = 0

        # Ensure dark ink on white background polarity inside the active highlight.
        dark_ratio = float(np.mean(binary[active_bool] == 0)) if active_bool.any() else 0.0
        if dark_ratio > 0.62:
            inverted_active = np.where(binary[active_bool] == 0, 255, 0).astype(np.uint8)
            binary[active_bool] = inverted_active

        # Remove tiny isolated speckle noise pixels via light morphological opening.
        clean_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_k, iterations=1)

    # Add quiet white border so Tesseract never clips edge glyphs.
    pad = max(0, cfg.border_pad)
    if pad > 0:
        enhanced = cv2.copyMakeBorder(enhanced, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        binary = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

    return ReconstructionResult(
        unwarped_color=unwarped,
        enhanced_gray=enhanced,
        binary_ocr=binary,
        binary_inverted=cv2.bitwise_not(binary),
    )
