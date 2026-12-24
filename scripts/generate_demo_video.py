"""EyeText AI — Generate a crisp H.264 Working Demo Video (`demo/eyetext_ai_demo.mp4`).

Renders an animated 1280x720 walkthrough demonstrating every real stage of the
EyeText AI pipeline running on the benchmark dataset:
  1. Intro title card (pipeline overview)
  2. For each dataset frame: animated progressive reveal across
     Input Eye -> Eye Detection -> Reflection Mask -> Reconstruction -> OCR Output
  3. Closing scorecard card with live benchmark metrics

Encodes with ffmpeg (`libx264`, `yuv420p`, `+faststart`) so the MP4 plays
natively on GitHub, VS Code, Windows, Android, and modern browsers.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT_ROOT / "data" / "benchmark"
DEMO_DIR = PROJECT_ROOT / "demo"

W, H = 1280, 720
FPS = 24


def _fit_panel(img: np.ndarray, pw: int, ph: int, title: str, accent: tuple[int, int, int]) -> np.ndarray:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    card = np.full((ph, pw, 3), (20, 26, 35), dtype=np.uint8)
    head_h = 34
    cv2.rectangle(card, (0, 0), (pw, head_h), (29, 37, 49), -1)
    cv2.rectangle(card, (0, 0), (pw, 3), accent, -1)
    cv2.putText(card, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (232, 240, 248), 1, cv2.LINE_AA)

    aw, ah = pw - 16, ph - head_h - 14
    ih, iw = bgr.shape[:2]
    scale = min(aw / float(max(iw, 1)), ah / float(max(ih, 1)))
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ox, oy = (pw - nw) // 2, head_h + 7 + (ah - nh) // 2
    card[oy : oy + nh, ox : ox + nw] = resized
    cv2.rectangle(card, (0, 0), (pw - 1, ph - 1), (45, 58, 76), 1)
    return card


def _dim_panel(pw: int, ph: int, title: str) -> np.ndarray:
    card = np.full((ph, pw, 3), (16, 20, 27), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (pw, 34), (24, 30, 39), -1)
    cv2.putText(card, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (98, 114, 134), 1, cv2.LINE_AA)
    cv2.putText(card, "Waiting...", (pw // 2 - 42, ph // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (72, 86, 106), 1, cv2.LINE_AA)
    cv2.rectangle(card, (0, 0), (pw - 1, ph - 1), (36, 46, 60), 1)
    return card


def render_intro(summary: dict[str, object]) -> np.ndarray:
    frame = np.full((H, W, 3), (12, 17, 24), dtype=np.uint8)
    # Subtle top accent bar
    cv2.rectangle(frame, (0, 0), (W, 6), (146, 226, 76), -1)
    cv2.putText(frame, "EYETEXT AI", (90, 210), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (245, 249, 255), 4, cv2.LINE_AA)
    cv2.putText(
        frame,
        "Corneal Reflection-Based Text Recognition — Working Prototype Demo",
        (92, 265),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (165, 190, 216),
        2,
        cv2.LINE_AA,
    )

    steps = [
        ("1. Eye Detect", (146, 226, 76)),
        ("2. Reflection Mask", (240, 200, 72)),
        ("3. Radial Unwarp", (245, 185, 91)),
        ("4. Mask-Aware Otsu", (96, 165, 250)),
        ("5. Tesseract OCR", (146, 226, 76)),
    ]
    x = 90
    for label, color in steps:
        cv2.rectangle(frame, (x, 345), (x + 206, 415), (24, 32, 44), -1)
        cv2.rectangle(frame, (x, 345), (x + 206, 415), color, 2)
        cv2.putText(frame, label, (x + 14, 387), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 242, 250), 1, cv2.LINE_AA)
        x += 222

    stats_line = (
        f"Benchmark: {summary['total_cases']} cases  |  "
        f"Reflection Detect: {float(summary['reflection_detection_rate'])*100:.0f}%  |  "
        f"Exact Match: {float(summary['exact_match_rate'])*100:.1f}%  |  "
        f"False Positives: {float(summary['false_positive_rate'])*100:.0f}%"
    )
    cv2.putText(frame, stats_line, (92, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (146, 226, 76), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "Windows Desktop Studio + Native Android (CameraX + ML Kit) + Automated Python Pipeline",
        (92, 550),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (135, 152, 174),
        1,
        cv2.LINE_AA,
    )
    return frame


def render_case_frame(case: dict[str, object], stage_idx: int, case_num: int, total_cases: int) -> np.ndarray:
    case_dir = BENCH_DIR / Path(str(case["summary_image"])).parent
    img_input = cv2.imread(str(case_dir / "01_input.png"))
    img_eye = cv2.imread(str(case_dir / "02_eye_detection.png"))
    img_refl = cv2.imread(str(case_dir / "03_reflection_overlay.png"))
    img_gray = cv2.imread(str(case_dir / "05_reconstructed_gray.png"))
    img_bin = cv2.imread(str(case_dir / "06_ocr_binary.png"))

    canvas = np.full((H, W, 3), (12, 17, 24), dtype=np.uint8)
    # Header bar
    cv2.rectangle(canvas, (0, 0), (W, 66), (20, 27, 37), -1)
    cv2.putText(
        canvas,
        f"EyeText AI Live Pipeline  —  Case {case_num}/{total_cases}: {case['filename']}  [{str(case['difficulty']).upper()}]",
        (28, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (240, 246, 252),
        2,
        cv2.LINE_AA,
    )

    # Top row: 3 panels (Input/Eye, Reflection, Reconstructed)
    pw_top, ph_top = 398, 255
    gap = 18
    x0 = 28
    y_top = 86

    p1 = _fit_panel(img_eye if stage_idx >= 1 else img_input, pw_top, ph_top, "1. Eye & Iris Detection" if stage_idx >= 1 else "1. Input Eye Frame", (146, 226, 76))
    p2 = _fit_panel(img_refl, pw_top, ph_top, "2. Corneal Reflection Mask", (72, 200, 240)) if stage_idx >= 2 else _dim_panel(pw_top, ph_top, "2. Corneal Reflection Mask")
    p3 = _fit_panel(img_gray, pw_top, ph_top, "3. Unwarped & CLAHE Enhanced", (91, 185, 245)) if stage_idx >= 3 else _dim_panel(pw_top, ph_top, "3. Unwarped & CLAHE Enhanced")

    canvas[y_top : y_top + ph_top, x0 : x0 + pw_top] = p1
    canvas[y_top : y_top + ph_top, x0 + pw_top + gap : x0 + 2 * pw_top + gap] = p2
    canvas[y_top : y_top + ph_top, x0 + 2 * (pw_top + gap) : x0 + 3 * pw_top + 2 * gap] = p3

    # Bottom row: OCR binary input (left) + Result scorecard (right)
    y_bot = 364
    ph_bot = 278
    pw_left = 590
    pw_right = W - 56 - gap - pw_left

    p4 = _fit_panel(img_bin, pw_left, ph_bot, "4. Mask-Aware Otsu Binary (OCR Input)", (146, 226, 76)) if stage_idx >= 3 else _dim_panel(pw_left, ph_bot, "4. Mask-Aware Otsu Binary (OCR Input)")
    canvas[y_bot : y_bot + ph_bot, x0 : x0 + pw_left] = p4

    rx = x0 + pw_left + gap
    cv2.rectangle(canvas, (rx, y_bot), (rx + pw_right, y_bot + ph_bot), (20, 26, 35), -1)
    cv2.rectangle(canvas, (rx, y_bot), (rx + pw_right, 3 + y_bot), (146, 226, 76) if case["exact_match"] else (91, 185, 245), -1)
    cv2.rectangle(canvas, (rx, y_bot), (rx + pw_right - 1, y_bot + ph_bot - 1), (45, 58, 76), 1)
    cv2.putText(canvas, "5. OCR Recognition Output", (rx + 18, y_bot + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 232, 246), 1, cv2.LINE_AA)

    if stage_idx >= 4:
        gt = str(case["ground_truth"]) or "<EMPTY>"
        pred = str(case["prediction"]) or "<REJECTED>"
        exact = bool(case["exact_match"])
        color = (146, 226, 76) if exact else (91, 185, 245)
        cv2.putText(canvas, pred, (rx + 24, y_bot + 112), cv2.FONT_HERSHEY_SIMPLEX, 1.55, color, 3, cv2.LINE_AA)
        cv2.putText(canvas, f"Ground Truth : {gt}", (rx + 24, y_bot + 162), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (205, 218, 232), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Confidence   : {float(case['confidence']):.1f}%  ({case['variant']})", (rx + 24, y_bot + 194), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (185, 200, 218), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Char Accuracy: {float(case['char_accuracy'])*100:.1f}%  |  Exact: {'YES' if exact else 'NO'}", (rx + 24, y_bot + 226), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Latency      : {float(case['latency_ms']):.0f} ms", (rx + 24, y_bot + 256), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 156, 178), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "Running OCR...", (rx + 24, y_bot + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (110, 128, 150), 2, cv2.LINE_AA)

    # Progress bar along bottom
    progress = ((case_num - 1) + (stage_idx + 1) / 5.0) / float(max(total_cases, 1))
    cv2.rectangle(canvas, (28, H - 36), (W - 28, H - 26), (32, 42, 54), -1)
    cv2.rectangle(canvas, (28, H - 36), (28 + int((W - 56) * progress), H - 26), (146, 226, 76), -1)
    return canvas


def render_outro(summary: dict[str, object]) -> np.ndarray:
    frame = np.full((H, W, 3), (12, 17, 24), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (W, 6), (240, 200, 72), -1)
    cv2.putText(frame, "EYETEXT AI — BENCHMARK SUMMARY", (90, 118), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (245, 249, 255), 3, cv2.LINE_AA)

    cards = [
        ("Reflection Detect", f"{float(summary['reflection_detection_rate'])*100:.1f}%", (146, 226, 76)),
        ("Exact Match Rate", f"{float(summary['exact_match_rate'])*100:.1f}%", (72, 200, 240)),
        ("Avg Char Accuracy", f"{float(summary['avg_char_accuracy'])*100:.1f}%", (146, 226, 76)),
        ("False Positive Rate", f"{float(summary['false_positive_rate'])*100:.1f}%", (146, 226, 76)),
    ]
    x = 90
    for label, val, col in cards:
        cv2.rectangle(frame, (x, 180), (x + 255, 315), (20, 27, 37), -1)
        cv2.rectangle(frame, (x, 180), (x + 255, 315), col, 2)
        cv2.putText(frame, label, (x + 18, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (165, 182, 204), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (x + 18, 282), cv2.FONT_HERSHEY_SIMPLEX, 1.45, col, 3, cv2.LINE_AA)
        x += 276

    y = 378
    cv2.putText(frame, "Case-by-Case Results:", (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 232, 246), 2, cv2.LINE_AA)
    y += 38
    for r in summary["results"]:  # type: ignore[index]
        gt = str(r["ground_truth"]) or "<EMPTY>"
        pred = str(r["prediction"]) or "<REJECTED>"
        tag = "PASS" if r["exact_match"] else "PARTIAL"
        col = (146, 226, 76) if r["exact_match"] else (91, 185, 245)
        line = f"{r['filename']:<28}  GT={gt:<8}  PRED={pred:<10}  Conf={float(r['confidence']):5.1f}%  [{tag}]"
        cv2.putText(frame, line, (96, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 1, cv2.LINE_AA)
        y += 32

    cv2.putText(frame, "github-ready  |  VS Code launch configs  |  Windows Studio  |  Android CameraX + ML Kit", (90, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (140, 158, 180), 1, cv2.LINE_AA)
    return frame


def build_demo_video() -> Path:
    report_path = BENCH_DIR / "benchmark_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} not found. Run `python -m src.benchmark` first.")
    summary = json.loads(report_path.read_text(encoding="utf-8"))

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    raw_mp4 = DEMO_DIR / "_raw_demo.mp4"
    final_mp4 = DEMO_DIR / "eyetext_ai_demo.mp4"

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError("Could not open OpenCV VideoWriter.")

    def hold(frame: np.ndarray, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds * FPS)))):
            writer.write(frame)

    try:
        # Intro card (3.0s)
        hold(render_intro(summary), 3.0)

        results = summary["results"]
        total = len(results)
        for idx, case in enumerate(results, start=1):
            hold(render_case_frame(case, 0, idx, total), 0.5)
            hold(render_case_frame(case, 1, idx, total), 0.5)
            hold(render_case_frame(case, 2, idx, total), 0.5)
            hold(render_case_frame(case, 3, idx, total), 0.6)
            hold(render_case_frame(case, 4, idx, total), 1.6)

        # Outro scorecard (4.0s)
        hold(render_outro(summary), 4.0)
    finally:
        writer.release()

    # Re-encode to H.264 yuv420p for universal playback (GitHub, VS Code, browsers, Windows, Android).
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)
    print(f"Generated demo video: {final_mp4} ({final_mp4.stat().st_size // 1024} KB)")
    return final_mp4


if __name__ == "__main__":
    build_demo_video()
