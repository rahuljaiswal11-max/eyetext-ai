"""EyeText AI — Phase 1: Real Camera Capture Prototype.

Pipeline stage:
    [Real Eye Capture] -> Reflection Extraction -> Image Reconstruction -> OCR

This script establishes a reliable, lossless camera capture baseline:
  - Opens a real webcam (with Windows DirectShow fallback) or a test source
    (video file, static image, or synthetic eye+reflection frame).
  - Displays live FPS, actual resolution, and a focus/sharpness metric
    (variance of Laplacian) to help capture crisp corneal reflections.
  - Saves lossless PNG snapshots into `data/captures/` so fine reflection
    detail is never degraded by JPEG compression.

Quick usage:
    # Real webcam (index 0, 1280x720)
    python src/phase1_camera_capture.py

    # Specific camera / resolution
    python src/phase1_camera_capture.py --camera 1 --width 1920 --height 1080

    # Test without a physical webcam (headless synthetic check)
    python src/phase1_camera_capture.py --synthetic --headless --frames 5 --save-every 5

    # Test using a recorded video or eye photo
    python src/phase1_camera_capture.py --source path/to/sample.jpg --save-on-exit
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import platform
import sys
import time
from typing import Optional

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "captures"


def compute_sharpness(frame: np.ndarray) -> float:
    """Estimate image sharpness via variance of the Laplacian.

    Higher values generally indicate crisper edges (better focus for
    corneal reflection extraction).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(frame: np.ndarray) -> float:
    """Return mean pixel luminance (0-255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(gray.mean())


def make_synthetic_frame(
    width: int = 1280,
    height: int = 720,
    frame_index: int = 0,
) -> np.ndarray:
    """Generate a synthetic eye-like frame with a tiny text reflection.

    Used strictly to verify capture, metrics, HUD overlay, and lossless PNG
    saving on headless machines with no physical webcam attached.
    """
    canvas = np.full((height, width, 3), (28, 30, 36), dtype=np.uint8)
    cx, cy = width // 2, height // 2

    # Subtle sclera ellipse
    sclera_rx = int(min(width, height) * 0.28)
    sclera_ry = int(min(width, height) * 0.16)
    cv2.ellipse(canvas, (cx, cy), (sclera_rx, sclera_ry), 0, 0, 360, (228, 226, 222), -1, cv2.LINE_AA)

    # Iris & subtle drift to simulate micro-saccades across frames
    drift_x = int(np.sin(frame_index * 0.35) * 6)
    drift_y = int(np.cos(frame_index * 0.25) * 3)
    iris_r = int(sclera_ry * 0.78)
    pupil_r = int(iris_r * 0.44)
    cv2.circle(canvas, (cx + drift_x, cy + drift_y), iris_r, (92, 68, 48), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx + drift_x, cy + drift_y), pupil_r, (16, 16, 20), -1, cv2.LINE_AA)

    # Simulated corneal reflection patch (bright curved highlight containing text)
    glint_x = cx + drift_x - int(iris_r * 0.22)
    glint_y = cy + drift_y - int(iris_r * 0.22)
    cv2.ellipse(
        canvas,
        (glint_x, glint_y),
        (int(iris_r * 0.42), int(iris_r * 0.24)),
        -12,
        0,
        360,
        (248, 250, 255),
        -1,
        cv2.LINE_AA,
    )
    font_scale = max(0.45, iris_r / 150.0)
    cv2.putText(
        canvas,
        "EYE",
        (glint_x - int(iris_r * 0.24), glint_y + int(iris_r * 0.08)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (30, 45, 70),
        1,
        cv2.LINE_AA,
    )

    # Slight label positioned above the HUD keybind strip so text never overlaps
    cv2.putText(
        canvas,
        "SYNTHETIC TEST FRAME (NO PHYSICAL CAMERA)",
        (16, height - 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (160, 175, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    frame_count: int,
    sharpness: float,
    brightness: float,
    saved_count: int,
    show_guide: bool,
    save_raw: bool,
    source_label: str,
) -> np.ndarray:
    """Return a copy of `frame` with alignment guide and diagnostic HUD."""
    display = frame.copy()
    h, w = display.shape[:2]

    if show_guide:
        # Center eye-alignment ROI box (50% width x 36% height)
        rw, rh = int(w * 0.46), int(h * 0.34)
        x1, y1 = (w - rw) // 2, (h - rh) // 2
        x2, y2 = x1 + rw, y1 + rh
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 160), 2)

        # Crosshair ticks
        cx, cy = w // 2, h // 2
        tick = 14
        cv2.line(display, (cx - tick, cy), (cx + tick, cy), (0, 220, 160), 1)
        cv2.line(display, (cx, cy - tick), (cx, cy + tick), (0, 220, 160), 1)
        cv2.putText(
            display,
            "Align eye inside box",
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 160),
            2,
            cv2.LINE_AA,
        )

    # Top translucent status bar
    overlay = display.copy()
    bar_h = 62
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)

    focus_tag = "SHARP" if sharpness >= 100.0 else "SOFT"
    focus_color = (80, 235, 130) if sharpness >= 100.0 else (70, 190, 255)
    save_mode = "RAW" if save_raw else "HUD"

    line1 = (
        f"EyeText AI | Phase 1 | Source: {source_label} | "
        f"{w}x{h} | FPS: {fps:5.1f} | Frame: {frame_count}"
    )
    line2 = (
        f"Sharpness: {sharpness:6.1f} ({focus_tag}) | "
        f"Brightness: {brightness:5.1f} | Saved: {saved_count} ({save_mode})"
    )
    cv2.putText(display, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 248), 1, cv2.LINE_AA)
    cv2.putText(display, line2, (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.56, focus_color, 1, cv2.LINE_AA)

    # Bottom keybind strip
    cv2.putText(
        display,
        "[s/SPACE] Save PNG   [g] Guide   [r] Raw/HUD   [f] Mirror   [q/ESC] Quit",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )
    return display


def save_snapshot(frame: np.ndarray, output_dir: Path, prefix: str = "eyetext_p1") -> Path:
    """Save a lossless PNG snapshot with a microsecond timestamp."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"{prefix}_{stamp}.png"
    ok = cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError(f"Failed to write snapshot to {path}")
    return path


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a real webcam with sensible backend fallback and resolution setup."""
    preferred_backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, preferred_backend)
    if not cap.isOpened() and preferred_backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera index {camera_index}.\n"
            "Troubleshooting:\n"
            "  1. Run `python scripts/list_cameras.py` to find valid indices.\n"
            "  2. Close other apps using the webcam (Zoom, Teams, browser tabs).\n"
            "  3. On Windows: Settings -> Privacy & security -> Camera -> allow desktop apps.\n"
            "  4. No webcam attached? Run with `--synthetic --headless --frames 5 --save-every 5`."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Ask for MJPG on USB webcams where supported to keep high-res frame rates smooth.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EyeText AI — Phase 1 Real Camera Capture Prototype"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional path to a video file or static image instead of a live webcam.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a synthetic eye frame generator (for testing without hardware).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Requested frame height (default: 720).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save lossless PNG snapshots (default: data/captures).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Stop automatically after N frames (0 = run until user quits).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Auto-save a PNG snapshot every N frames (0 = manual only).",
    )
    parser.add_argument(
        "--save-on-exit",
        action="store_true",
        help="Save the last captured frame when exiting.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable GUI preview window (useful in remote/CI environments).",
    )
    parser.add_argument(
        "--no-guide",
        action="store_true",
        help="Start with the center eye-alignment guide hidden.",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Flip live preview horizontally (mirror mode).",
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Save snapshots with HUD overlay instead of clean raw frames.",
    )
    return parser.parse_args(argv)


def run_capture(args: argparse.Namespace) -> dict[str, object]:
    """Execute the Phase 1 capture loop and return run statistics."""
    if args.source and args.synthetic:
        raise ValueError("Choose either --source or --synthetic, not both.")

    cap: Optional[cv2.VideoCapture] = None
    static_image: Optional[np.ndarray] = None
    source_label: str

    if args.synthetic:
        source_label = "synthetic"
    elif args.source:
        source_path = Path(args.source)
        if not source_path.exists():
            raise FileNotFoundError(f"Input source not found: {source_path}")
        img = cv2.imread(str(source_path))
        if img is not None:
            static_image = img
            source_label = source_path.name
        else:
            cap = cv2.VideoCapture(str(source_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open image or video source: {source_path}")
            source_label = source_path.name
    else:
        cap = open_camera(args.camera, args.width, args.height)
        source_label = f"cam:{args.camera}"

    show_guide = not args.no_guide
    mirror = args.mirror
    save_raw = not args.save_annotated

    frame_count = 0
    saved_paths: list[Path] = []
    last_frame_to_save: Optional[np.ndarray] = None
    last_sharpness = 0.0
    last_brightness = 0.0
    last_resolution = (0, 0)

    t_start = time.perf_counter()
    prev_t = t_start
    fps = 0.0
    window_name = "EyeText AI — Phase 1 Capture"

    try:
        while True:
            if args.synthetic:
                frame = make_synthetic_frame(args.width, args.height, frame_count)
                ret = True
            elif static_image is not None:
                frame = static_image.copy()
                ret = True
            else:
                assert cap is not None
                ret, frame = cap.read()

            if not ret or frame is None:
                if args.source and frame_count > 0:
                    break  # Finished video file cleanly
                raise RuntimeError(f"Failed to read frame from source '{source_label}'.")

            if mirror:
                frame = cv2.flip(frame, 1)

            frame_count += 1
            now = time.perf_counter()
            dt = max(now - prev_t, 1e-6)
            instant_fps = 1.0 / dt
            fps = instant_fps if frame_count == 1 else (0.85 * fps + 0.15 * instant_fps)
            prev_t = now

            sharpness = compute_sharpness(frame)
            brightness = compute_brightness(frame)
            last_sharpness = sharpness
            last_brightness = brightness
            last_resolution = (frame.shape[1], frame.shape[0])

            display = draw_hud(
                frame,
                fps=fps,
                frame_count=frame_count,
                sharpness=sharpness,
                brightness=brightness,
                saved_count=len(saved_paths),
                show_guide=show_guide,
                save_raw=save_raw,
                source_label=source_label,
            )

            candidate = frame if save_raw else display
            last_frame_to_save = candidate

            if args.save_every > 0 and (frame_count % args.save_every == 0):
                out_path = save_snapshot(candidate, args.output_dir)
                saved_paths.append(out_path)
                print(f"[SAVED] {out_path} (sharpness={sharpness:.1f}, brightness={brightness:.1f})")

            if not args.headless:
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or ESC
                    break
                if key in (ord("s"), ord(" ")):
                    out_path = save_snapshot(candidate, args.output_dir)
                    saved_paths.append(out_path)
                    print(f"[SAVED] {out_path} (sharpness={sharpness:.1f}, brightness={brightness:.1f})")
                elif key == ord("g"):
                    show_guide = not show_guide
                elif key == ord("r"):
                    save_raw = not save_raw
                    print(f"[MODE] Snapshot saving: {'RAW (clean)' if save_raw else 'HUD (annotated)'}")
                elif key == ord("f"):
                    mirror = not mirror
            elif static_image is not None and args.frames == 0:
                # Avoid infinite headless loop on a single image when --frames isn't set.
                break

            if args.frames > 0 and frame_count >= args.frames:
                break

        if args.save_on_exit and last_frame_to_save is not None:
            out_path = save_snapshot(last_frame_to_save, args.output_dir)
            saved_paths.append(out_path)
            print(f"[SAVED] {out_path} (exit frame)")
    finally:
        if cap is not None:
            cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    stats: dict[str, object] = {
        "source": source_label,
        "frames": frame_count,
        "elapsed_s": elapsed,
        "avg_fps": frame_count / elapsed,
        "resolution": f"{last_resolution[0]}x{last_resolution[1]}",
        "last_sharpness": last_sharpness,
        "last_brightness": last_brightness,
        "saved_files": [str(p) for p in saved_paths],
    }
    return stats


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        stats = run_capture(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n--- EyeText AI Phase 1 Summary ---")
    print(f"Source     : {stats['source']}")
    print(f"Resolution : {stats['resolution']}")
    print(f"Frames     : {stats['frames']}")
    print(f"Avg FPS    : {stats['avg_fps']:.1f}")
    print(f"Sharpness  : {stats['last_sharpness']:.1f}")
    print(f"Brightness : {stats['last_brightness']:.1f}")
    print(f"Snapshots  : {len(stats['saved_files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
