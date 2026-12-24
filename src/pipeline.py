"""EyeText AI — Phase 7: Complete End-to-End AI Prototype Pipeline.

Runs all stages in order:
  Phase 1: Frame capture / loading (webcam, image, video, or synthetic eye)
  Phase 2: Eye & iris region detection
  Phase 3–4: Corneal reflection detection & extraction
  Phase 5: Image reconstruction (un-mirror, radial unwarp, upscale, CLAHE, Otsu)
  Phase 6: Multi-pass Tesseract OCR recognition with confidence gating
  Optional: Ground truth evaluation (CER, WER, Character Accuracy)

Usage examples:
    # Run on an eye image with ground truth check and save visual strip
    python src/pipeline.py --image data/dataset/01_hello_clean.png --ground-truth "HELLO" --save-stages

    # Run on a live webcam and press 'q' to quit
    python src/pipeline.py --camera 0 --mirror --unwarp-k1 -0.10

    # Quick synthetic end-to-end verification
    python src/pipeline.py --synthetic-text "EYETEXT" --save-stages
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

from .eye_detector import EyeDetection, EyeDetector
from .image_reconstructor import (
    ReconstructionConfig,
    ReconstructionResult,
    reconstruct_reflection,
)
from .metrics import EvaluationMetrics, evaluate_ocr
from .ocr_engine import OCREngine, OCRResult
from .phase1_camera_capture import compute_brightness, compute_sharpness, open_camera
from .reflection_extractor import ReflectionExtraction, ReflectionExtractor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = PROJECT_ROOT / "data" / "runs"


@dataclass
class PipelineOutput:
    """Complete outputs and diagnostics from one pipeline execution."""

    input_frame: np.ndarray
    eye: EyeDetection
    reflection: ReflectionExtraction
    reconstruction: ReconstructionResult
    ocr: OCRResult
    evaluation: Optional[EvaluationMetrics]
    sharpness: float
    brightness: float
    latency_ms: float
    eye_vis: np.ndarray
    reflection_vis: np.ndarray
    summary_strip: np.ndarray

    def to_report_dict(self, source: str = "") -> dict[str, object]:
        report: dict[str, object] = {
            "source": source,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "sharpness": round(self.sharpness, 2),
            "brightness": round(self.brightness, 2),
            "latency_ms": round(self.latency_ms, 2),
            "eye_detection": {
                "bbox": list(self.eye.bbox),
                "iris_center": list(self.eye.iris_center),
                "iris_radius": self.eye.iris_radius,
                "method": self.eye.method,
                "confidence": round(self.eye.confidence, 3),
            },
            "reflection_extraction": {
                "found": self.reflection.found,
                "bbox": list(self.reflection.bbox),
                "confidence": round(self.reflection.confidence, 3),
                "candidate_count": self.reflection.candidate_count,
            },
            "ocr": {
                "engine": self.ocr.engine,
                "text": self.ocr.text,
                "raw_text": self.ocr.raw_text,
                "confidence": round(self.ocr.confidence, 2),
                "accepted": self.ocr.accepted,
                "variant": self.ocr.variant,
                "word_confidences": [
                    {"word": w, "confidence": round(c, 2)}
                    for w, c in self.ocr.word_confidences
                ],
            },
        }
        if self.evaluation is not None:
            report["evaluation"] = asdict(self.evaluation)
        return report


def _resize_to_tile(image: np.ndarray, tile_w: int = 340, tile_h: int = 240, title: str = "") -> np.ndarray:
    """Letterbox any BGR or grayscale image into a uniform labeled tile."""
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    canvas = np.full((tile_h, tile_w, 3), (24, 28, 34), dtype=np.uint8)
    header_h = 30
    avail_h = tile_h - header_h - 8
    avail_w = tile_w - 8

    h, w = bgr.shape[:2]
    scale = min(avail_w / float(max(w, 1)), avail_h / float(max(h, 1)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    x_off = (tile_w - nw) // 2
    y_off = header_h + (avail_h - nh) // 2 + 4
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized

    cv2.rectangle(canvas, (0, 0), (tile_w, header_h), (34, 41, 51), -1)
    cv2.putText(
        canvas,
        title,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 236, 248),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_summary_strip(
    eye_vis: np.ndarray,
    reflection_vis: np.ndarray,
    patch: np.ndarray,
    enhanced_gray: np.ndarray,
    binary_ocr: np.ndarray,
    ocr: OCRResult,
    latency_ms: float,
    evaluation: Optional[EvaluationMetrics] = None,
) -> np.ndarray:
    """Compose a clean 5-tile visual summary of the complete EyeText AI pipeline."""
    t1 = _resize_to_tile(eye_vis, title="1. Eye Detection")
    t2 = _resize_to_tile(reflection_vis, title="2. Reflection Mask")
    t3 = _resize_to_tile(patch, title="3. Extracted Patch")
    t4 = _resize_to_tile(enhanced_gray, title="4. Reconstructed")
    t5 = _resize_to_tile(binary_ocr, title="5. OCR Binary Input")
    row = np.hstack([t1, t2, t3, t4, t5])

    footer_h = 56
    strip = np.full((row.shape[0] + footer_h, row.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    strip[: row.shape[0], :] = row

    display_text = ocr.text if ocr.accepted else "(rejected / no confident text)"
    status_color = (90, 235, 145) if ocr.accepted else (90, 185, 255)
    line1 = (
        f"OCR Output: {display_text}   |   Confidence: {ocr.confidence:.1f}%   |   "
        f"Variant: {ocr.variant}   |   Latency: {latency_ms:.0f} ms"
    )
    cv2.putText(
        strip,
        line1,
        (16, row.shape[0] + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        1,
        cv2.LINE_AA,
    )
    if evaluation is not None:
        line2 = (
            f"Ground Truth: {evaluation.ground_truth}   |   "
            f"CER: {evaluation.cer * 100:.1f}%   |   "
            f"Char Accuracy: {evaluation.char_accuracy * 100:.1f}%   |   "
            f"Exact Match: {'YES' if evaluation.exact_match else 'NO'}"
        )
        cv2.putText(
            strip,
            line2,
            (16, row.shape[0] + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (215, 224, 236),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            strip,
            "EyeText AI Pipeline: Capture -> Eye Detect -> Reflection Extract -> Reconstruct -> OCR",
            (16, row.shape[0] + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (150, 165, 185),
            1,
            cv2.LINE_AA,
        )
    return strip


def make_synthetic_corneal_frame(
    text: str = "EYETEXT",
    *,
    width: int = 1280,
    height: int = 720,
    mirror: bool = False,
    barrel_k1: float = 0.14,
    blur_sigma: float = 0.0,
    low_contrast: bool = False,
    noise_sigma: float = 0.0,
    include_text: bool = True,
    iris_bgr: tuple[int, int, int] = (78, 56, 38),
) -> np.ndarray:
    """Synthesize a realistic macro eye frame with curved corneal text reflection."""
    rng = np.random.default_rng(abs(hash((text, mirror, barrel_k1, blur_sigma, low_contrast, include_text))) % (2**32))
    canvas = np.full((height, width, 3), (36, 34, 42), dtype=np.uint8)
    cx, cy = width // 2, height // 2

    # Soft skin-toned surround so contrast matches real close-up eye framing.
    cv2.ellipse(canvas, (cx, cy), (int(width * 0.44), int(height * 0.42)), 0, 0, 360, (112, 128, 158), -1, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (31, 31), 0)

    # Sclera almond shape
    sclera_rx = int(min(width, height) * 0.36)
    sclera_ry = int(min(width, height) * 0.21)
    cv2.ellipse(canvas, (cx, cy), (sclera_rx, sclera_ry), 0, 0, 360, (230, 228, 225), -1, cv2.LINE_AA)

    # Iris + subtle texture rings + pupil
    iris_r = int(sclera_ry * 0.84)
    pupil_r = int(iris_r * 0.42)
    cv2.circle(canvas, (cx, cy), iris_r, iris_bgr, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), int(iris_r * 0.76), tuple(min(255, c + 14) for c in iris_bgr), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), pupil_r, (14, 14, 18), -1, cv2.LINE_AA)

    # Render flat reflection screen patch containing crisp text
    pw, ph = int(iris_r * 1.15), int(iris_r * 0.62)
    patch = np.full((ph, pw, 3), (218, 222, 228) if low_contrast else (250, 251, 253), dtype=np.uint8)

    if include_text and text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(2, int(round(ph / 24.0)))
        font_scale = 2.0
        while font_scale > 0.35:
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            if tw <= pw * 0.82 and th <= ph * 0.56:
                break
            font_scale -= 0.05
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        tx = (pw - tw) // 2
        ty = (ph + th) // 2
        ink = (96, 102, 112) if low_contrast else (18, 22, 30)
        cv2.putText(patch, text, (tx, ty), font, font_scale, ink, thickness, cv2.LINE_AA)

    if mirror:
        patch = cv2.flip(patch, 1)

    # Simulate convex cornea barrel curvature on the reflected patch.
    if abs(barrel_k1) > 1e-4:
        ys, xs = np.indices((ph, pw), dtype=np.float32)
        pcx, pcy = (pw - 1) / 2.0, (ph - 1) / 2.0
        norm = max(pcx, pcy, 1.0)
        nx = (xs - pcx) / norm
        ny = (ys - pcy) / norm
        r2 = nx * nx + ny * ny
        factor = 1.0 + barrel_k1 * r2
        map_x = (nx * factor * norm + pcx).astype(np.float32)
        map_y = (ny * factor * norm + pcy).astype(np.float32)
        patch = cv2.remap(patch, map_x, map_y, cv2.INTER_CUBIC, borderValue=(250, 251, 253))

    # Stamp the reflection patch onto the upper-center cornea as a rounded highlight.
    gx = cx - pw // 2
    gy = cy - ph // 2 - int(iris_r * 0.06)
    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.ellipse(mask, (pw // 2, ph // 2), (int(pw * 0.48), int(ph * 0.46)), 0, 0, 360, 255, -1, cv2.LINE_AA)

    roi = canvas[gy : gy + ph, gx : gx + pw]
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.94
    blended = (patch.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    canvas[gy : gy + ph, gx : gx + pw] = blended

    # Subtle eyelid arcs above and below for realistic macro framing.
    cv2.ellipse(canvas, (cx, cy), (sclera_rx + 8, sclera_ry + 4), 0, 0, 360, (58, 52, 60), 4, cv2.LINE_AA)

    if blur_sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=blur_sigma)
    if noise_sigma > 0:
        noise = rng.normal(0.0, noise_sigma, canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return canvas


class EyeTextPipeline:
    """Orchestrates EyeText AI Phases 2 through 6 on individual frames."""

    def __init__(
        self,
        *,
        recon_config: ReconstructionConfig | None = None,
        min_ocr_confidence: float = 45.0,
        manual_threshold: Optional[int] = None,
        try_mirrored: bool = True,
        fast_ocr: bool = False,
    ) -> None:
        self.eye_detector = EyeDetector()
        self.reflection_extractor = ReflectionExtractor()
        self.ocr_engine = OCREngine(min_confidence=min_ocr_confidence)
        self.recon_config = recon_config or ReconstructionConfig()
        self.manual_threshold = manual_threshold
        self.try_mirrored = try_mirrored
        self.fast_ocr = fast_ocr

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        ground_truth: Optional[str] = None,
    ) -> PipelineOutput:
        t0 = time.perf_counter()
        sharpness = compute_sharpness(frame)
        brightness = compute_brightness(frame)

        eye = self.eye_detector.detect(frame)
        reflection = self.reflection_extractor.extract(
            frame,
            eye,
            manual_threshold=self.manual_threshold,
        )
        reconstruction = reconstruct_reflection(
            reflection.patch,
            reflection.patch_mask if reflection.found else None,
            self.recon_config,
        )
        ocr = self.ocr_engine.recognize(
            reconstruction,
            try_mirrored=self.try_mirrored and not self.recon_config.mirror_flip,
            fast=self.fast_ocr,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        evaluation = (
            evaluate_ocr(ground_truth, ocr.text)
            if ground_truth is not None
            else None
        )

        eye_vis = self.eye_detector.draw_detection(frame, eye)
        reflection_vis = self.reflection_extractor.draw_extraction(frame, eye, reflection)
        summary_strip = build_summary_strip(
            eye_vis,
            reflection_vis,
            reflection.patch,
            reconstruction.enhanced_gray,
            reconstruction.binary_ocr,
            ocr,
            latency_ms,
            evaluation=evaluation,
        )

        return PipelineOutput(
            input_frame=frame,
            eye=eye,
            reflection=reflection,
            reconstruction=reconstruction,
            ocr=ocr,
            evaluation=evaluation,
            sharpness=sharpness,
            brightness=brightness,
            latency_ms=latency_ms,
            eye_vis=eye_vis,
            reflection_vis=reflection_vis,
            summary_strip=summary_strip,
        )

    def save_artifacts(
        self,
        output: PipelineOutput,
        output_dir: Path,
        *,
        source: str = "",
    ) -> dict[str, Path]:
        """Save all stage PNGs, the summary strip, and `report.json`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "input": output_dir / "01_input.png",
            "eye": output_dir / "02_eye_detection.png",
            "reflection": output_dir / "03_reflection_overlay.png",
            "patch": output_dir / "04_extracted_patch.png",
            "enhanced": output_dir / "05_reconstructed_gray.png",
            "binary": output_dir / "06_ocr_binary.png",
            "summary": output_dir / "07_pipeline_summary.png",
            "report": output_dir / "report.json",
        }
        cv2.imwrite(str(paths["input"]), output.input_frame)
        cv2.imwrite(str(paths["eye"]), output.eye_vis)
        cv2.imwrite(str(paths["reflection"]), output.reflection_vis)
        cv2.imwrite(str(paths["patch"]), output.reflection.patch)
        cv2.imwrite(str(paths["enhanced"]), output.reconstruction.enhanced_gray)
        cv2.imwrite(str(paths["binary"]), output.reconstruction.binary_ocr)
        cv2.imwrite(str(paths["summary"]), output.summary_strip)
        paths["report"].write_text(
            json.dumps(output.to_report_dict(source=source), indent=2),
            encoding="utf-8",
        )
        return paths


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EyeText AI — Complete End-to-End Pipeline")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--image", type=str, default=None, help="Path to an input eye image.")
    src.add_argument("--camera", type=int, default=None, help="Live webcam index (e.g. 0).")
    src.add_argument(
        "--synthetic-text",
        type=str,
        default=None,
        help="Generate a synthetic corneal eye frame containing this text.",
    )
    parser.add_argument("--ground-truth", type=str, default=None, help="Expected text for CER/accuracy check.")
    parser.add_argument("--unwarp-k1", type=float, default=-0.08, help="Radial unwarp factor (default: -0.08).")
    parser.add_argument("--mirror", action="store_true", help="Flip input/reflection horizontally.")
    parser.add_argument("--min-conf", type=float, default=45.0, help="OCR minimum confidence threshold (0-100).")
    parser.add_argument("--save-stages", action="store_true", help="Save all stage images and report.json.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for saved outputs.")
    parser.add_argument("--headless", action="store_true", help="Skip GUI display window.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cfg = ReconstructionConfig(unwarp_k1=args.unwarp_k1, mirror_flip=args.mirror)
    pipeline = EyeTextPipeline(recon_config=cfg, min_ocr_confidence=args.min_conf)

    if args.camera is not None:
        cap = open_camera(args.camera, 1280, 720)
        print("Live EyeText AI active. Press [SPACE] to run OCR on current frame, [q] to quit.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if args.mirror:
                    frame = cv2.flip(frame, 1)
                cv2.imshow("EyeText AI — Live Camera (SPACE=Analyze, Q=Quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord(" "), ord("s")):
                    out = pipeline.process_frame(frame, ground_truth=args.ground_truth)
                    print(f"[OCR] text='{out.ocr.text}' conf={out.ocr.confidence:.1f}% accepted={out.ocr.accepted}")
                    if args.save_stages:
                        run_dir = args.output_dir or (DEFAULT_RUNS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S"))
                        pipeline.save_artifacts(out, run_dir, source=f"cam:{args.camera}")
                        print(f"[SAVED] {run_dir}")
                    if not args.headless:
                        cv2.imshow("EyeText AI — Pipeline Summary", out.summary_strip)
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return 0

    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"[ERROR] Image not found: {img_path}", file=sys.stderr)
            return 1
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[ERROR] Could not decode image: {img_path}", file=sys.stderr)
            return 1
        source_label = str(img_path)
        gt = args.ground_truth
    else:
        syn_text = args.synthetic_text or "EYETEXT"
        frame = make_synthetic_corneal_frame(syn_text, barrel_k1=0.14)
        source_label = f"synthetic:{syn_text}"
        gt = args.ground_truth if args.ground_truth is not None else syn_text

    output = pipeline.process_frame(frame, ground_truth=gt)
    print("\n=== EyeText AI Pipeline Result ===")
    print(f"Source     : {source_label}")
    print(f"Eye Detect : {output.eye.method} (conf={output.eye.confidence:.2f}, iris_r={output.eye.iris_radius}px)")
    print(f"Reflection : found={output.reflection.found} (conf={output.reflection.confidence:.2f})")
    print(f"OCR Engine : {output.ocr.engine} | variant={output.ocr.variant}")
    print(f"OCR Output : '{output.ocr.text}' (raw='{output.ocr.raw_text}', conf={output.ocr.confidence:.1f}%, accepted={output.ocr.accepted})")
    print(f"Latency    : {output.latency_ms:.1f} ms")
    if output.evaluation is not None:
        ev = output.evaluation
        print(
            f"Evaluation : GT='{ev.ground_truth}' | CER={ev.cer*100:.1f}% | "
            f"WER={ev.wer*100:.1f}% | CharAcc={ev.char_accuracy*100:.1f}% | "
            f"Exact={ev.exact_match}"
        )

    if args.save_stages:
        run_dir = args.output_dir or (DEFAULT_RUNS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S"))
        saved = pipeline.save_artifacts(output, run_dir, source=source_label)
        print(f"Saved to   : {run_dir} ({len(saved)} files)")

    if not args.headless:
        cv2.imshow("EyeText AI — Pipeline Summary", output.summary_strip)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
