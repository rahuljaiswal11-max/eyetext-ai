"""EyeText AI — Ground Truth Evaluation & OCR Metrics.

Implements exact Levenshtein edit distance, Character Error Rate (CER),
Word Error Rate (WER), and Character Accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


def normalize_text(text: str) -> str:
    """Normalize whitespace and uppercase for fair OCR scoring."""
    cleaned = re.sub(r"\s+", " ", text or "").strip().upper()
    return cleaned


def levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Classic dynamic-programming Levenshtein edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


@dataclass(frozen=True)
class EvaluationMetrics:
    """OCR evaluation result against ground truth text."""

    ground_truth: str
    prediction: str
    edit_distance: int
    cer: float          # Character Error Rate (0.0 = perfect, can exceed 1.0)
    wer: float          # Word Error Rate (0.0 = perfect)
    char_accuracy: float  # Clamped 0.0 - 1.0 (1 - CER)
    exact_match: bool


def evaluate_ocr(ground_truth: str, prediction: str) -> EvaluationMetrics:
    """Compute CER, WER, character accuracy, and exact-match flag."""
    gt = normalize_text(ground_truth)
    pred = normalize_text(prediction)

    dist = levenshtein_distance(gt, pred)
    cer = dist / float(max(len(gt), 1)) if gt else (0.0 if not pred else 1.0)

    gt_words = gt.split() if gt else []
    pred_words = pred.split() if pred else []
    wdist = levenshtein_distance(gt_words, pred_words)
    wer = wdist / float(max(len(gt_words), 1)) if gt_words else (0.0 if not pred_words else 1.0)

    return EvaluationMetrics(
        ground_truth=gt,
        prediction=pred,
        edit_distance=dist,
        cer=float(cer),
        wer=float(wer),
        char_accuracy=float(max(0.0, 1.0 - cer)),
        exact_match=(gt == pred),
    )
