"""EyeText AI — End-to-End Accuracy & Latency Benchmark.

Runs `EyeTextPipeline` across every entry in `data/dataset/ground_truth.json`,
computes aggregate CER, WER, Character Accuracy, Exact-Match rate,
reflection detection rate, negative-control false-positive rejection, and
average per-frame latency.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from .image_reconstructor import ReconstructionConfig
from .pipeline import EyeTextPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "benchmark"


def run_benchmark(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    manifest_path = dataset_dir / "ground_truth.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. "
            "Run `python scripts/generate_test_dataset.py` first."
        )

    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    pipeline = EyeTextPipeline(
        recon_config=ReconstructionConfig(
            unwarp_k1=-0.08,
            clahe_clip=3.0,
            sharpen_amount=1.45,
            inpaint_glint=True,
        ),
        min_ocr_confidence=45.0,
        try_mirrored=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    pos_cer: list[float] = []
    pos_acc: list[float] = []
    pos_exact: list[bool] = []
    neg_false_pos = 0
    neg_total = 0
    latencies: list[float] = []
    reflections_found = 0

    for item in cases:
        img_path = dataset_dir / item["filename"]
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Could not read image: {img_path}")

        gt = item["ground_truth"]
        out = pipeline.process_frame(frame, ground_truth=gt)
        latencies.append(out.latency_ms)
        if out.reflection.found:
            reflections_found += 1

        case_dir = output_dir / img_path.stem
        pipeline.save_artifacts(out, case_dir, source=item["filename"])

        ev = out.evaluation
        assert ev is not None
        if gt:
            pos_cer.append(ev.cer)
            pos_acc.append(ev.char_accuracy)
            pos_exact.append(ev.exact_match)
        else:
            neg_total += 1
            if out.ocr.accepted and out.ocr.text:
                neg_false_pos += 1

        results.append(
            {
                "filename": item["filename"],
                "difficulty": item["difficulty"],
                "ground_truth": gt,
                "prediction": out.ocr.text,
                "raw_prediction": out.ocr.raw_text,
                "confidence": round(out.ocr.confidence, 2),
                "accepted": out.ocr.accepted,
                "variant": out.ocr.variant,
                "eye_method": out.eye.method,
                "reflection_found": out.reflection.found,
                "cer": round(ev.cer, 4),
                "wer": round(ev.wer, 4),
                "char_accuracy": round(ev.char_accuracy, 4),
                "exact_match": ev.exact_match,
                "latency_ms": round(out.latency_ms, 1),
                "summary_image": f"{img_path.stem}/07_pipeline_summary.png",
            }
        )

    summary = {
        "total_cases": len(cases),
        "positive_cases": len(pos_exact),
        "negative_control_cases": neg_total,
        "reflection_detection_rate": round(reflections_found / float(max(len(cases), 1)), 4),
        "avg_cer": round(float(np.mean(pos_cer)) if pos_cer else 0.0, 4),
        "avg_char_accuracy": round(float(np.mean(pos_acc)) if pos_acc else 0.0, 4),
        "exact_match_rate": round(float(np.mean(pos_exact)) if pos_exact else 0.0, 4),
        "false_positive_rate": round(neg_false_pos / float(max(neg_total, 1)), 4) if neg_total else 0.0,
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "results": results,
    }

    report_path = output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = run_benchmark()
    print("\n=== EyeText AI Benchmark Report ===")
    print(f"Total Cases        : {summary['total_cases']} ({summary['positive_cases']} text, {summary['negative_control_cases']} negative control)")
    print(f"Reflection Detect  : {summary['reflection_detection_rate']*100:.1f}%")
    print(f"Avg Char Accuracy  : {summary['avg_char_accuracy']*100:.1f}%")
    print(f"Avg CER            : {summary['avg_cer']*100:.1f}%")
    print(f"Exact Match Rate   : {summary['exact_match_rate']*100:.1f}%")
    print(f"False Positive Rate: {summary['false_positive_rate']*100:.1f}%")
    print(f"Avg Latency        : {summary['avg_latency_ms']:.1f} ms/frame")
    print("\nPer-case breakdown:")
    for r in summary["results"]:
        gt = r["ground_truth"] or "<EMPTY>"
        pred = r["prediction"] or "<NONE>"
        print(
            f"  {r['filename']:<28} [{r['difficulty']:<7}] "
            f"GT={gt:<8} PRED={pred:<10} conf={r['confidence']:5.1f}% "
            f"acc={r['char_accuracy']*100:5.1f}% exact={str(r['exact_match']):<5} "
            f"var={r['variant']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
