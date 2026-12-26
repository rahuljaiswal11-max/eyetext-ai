"""Independent synthetic benchmark runner with honest reliability reporting.

Clearly separates `SYNTHETIC_SIMULATION` test results from real-world measured
footage and tracks:
  - exact match rate, average CER, mean confidence
  - rejection / failure rate on degraded frames (preferring reject over guessing)
  - false-positive rate on negative controls
  - average per-frame latency (ms)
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
DEFAULT_INDEP_DIR = PROJECT_ROOT / "data" / "independent_benchmark"
DEFAULT_REPORT_PATH = DEFAULT_INDEP_DIR / "independent_report.json"


def run_independent_benchmark(
    dataset_dir: Path = DEFAULT_INDEP_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Independent benchmark manifest missing: {manifest_path}. "
            "Run `python scripts/generate_independent_benchmark.py` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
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

    results: list[dict[str, Any]] = []
    pos_cer: list[float] = []
    pos_acc: list[float] = []
    pos_exact: list[bool] = []
    pos_confs: list[float] = []
    pos_rejected = 0
    neg_total = 0
    neg_fp = 0
    latencies: list[float] = []
    refl_found = 0

    for item in cases:
        img_path = dataset_dir / item["filename"]
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Failed to read {img_path}")

        gt = item["ground_truth"]
        out = pipeline.process_frame(frame, ground_truth=gt)
        latencies.append(out.latency_ms)
        if out.reflection.found:
            refl_found += 1

        ev = out.evaluation
        assert ev is not None
        if gt:
            pos_cer.append(ev.cer)
            pos_acc.append(ev.char_accuracy)
            pos_exact.append(ev.exact_match)
            pos_confs.append(out.ocr.confidence)
            if not out.ocr.accepted:
                pos_rejected += 1
        else:
            neg_total += 1
            if out.ocr.accepted and out.ocr.text:
                neg_fp += 1

        results.append(
            {
                "filename": item["filename"],
                "category": item["category"],
                "ground_truth": gt,
                "prediction": out.ocr.text,
                "accepted": out.ocr.accepted,
                "confidence": round(out.ocr.confidence, 2),
                "cer": round(ev.cer, 4),
                "char_accuracy": round(ev.char_accuracy, 4),
                "exact_match": ev.exact_match,
                "reflection_found": out.reflection.found,
                "latency_ms": round(out.latency_ms, 1),
            }
        )

    pos_n = max(len(pos_exact), 1)
    summary = {
        "suite_name": manifest.get("suite_name", "independent_synthetic_stress_v1"),
        "data_source": "SYNTHETIC_SIMULATION",
        "real_world_validated": False,
        "disclaimer": manifest.get("disclaimer", ""),
        "total_cases": len(cases),
        "positive_cases": len(pos_exact),
        "negative_control_cases": neg_total,
        "reflection_detection_rate": round(refl_found / float(max(len(cases), 1)), 4),
        "exact_match_rate": round(float(np.mean(pos_exact)) if pos_exact else 0.0, 4),
        "avg_char_accuracy": round(float(np.mean(pos_acc)) if pos_acc else 0.0, 4),
        "avg_cer": round(float(np.mean(pos_cer)) if pos_cer else 0.0, 4),
        "mean_confidence": round(float(np.mean(pos_confs)) if pos_confs else 0.0, 2),
        "failure_or_rejection_rate": round(pos_rejected / float(pos_n), 4),
        "false_positive_rate": round(neg_fp / float(max(neg_total, 1)), 4) if neg_total else 0.0,
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "results": results,
    }

    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    s = run_independent_benchmark()
    print("\n=== EyeText AI Independent SYNTHETIC Benchmark ===")
    print("NOTICE:", s["disclaimer"])
    print(f"Cases             : {s['total_cases']} ({s['positive_cases']} text, {s['negative_control_cases']} negative controls)")
    print(f"Reflection Detect : {s['reflection_detection_rate']*100:.1f}%")
    print(f"Exact Match Rate  : {s['exact_match_rate']*100:.1f}%")
    print(f"Avg Char Accuracy : {s['avg_char_accuracy']*100:.1f}% (CER: {s['avg_cer']*100:.1f}%)")
    print(f"Mean Confidence   : {s['mean_confidence']:.1f}%")
    print(f"Rejection Rate    : {s['failure_or_rejection_rate']*100:.1f}%")
    print(f"False Positives   : {s['false_positive_rate']*100:.1f}%")
    print(f"Avg Latency       : {s['avg_latency_ms']:.1f} ms/frame")
    print("\nPer-case:")
    for r in s["results"]:
        gt = r["ground_truth"] or "<EMPTY>"
        pred = r["prediction"] or "<REJECTED>"
        print(f"  {r['filename']:<35} [{r['category']:<19}] GT={gt:<8} PRED={pred:<10} conf={r['confidence']:5.1f}% exact={str(r['exact_match']):<5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
