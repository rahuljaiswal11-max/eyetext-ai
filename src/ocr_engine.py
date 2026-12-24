"""EyeText AI — Phase 6: Optical Character Recognition (OCR) Engine.

Wraps Tesseract OCR (`pytesseract`) with multi-pass candidate selection and
confidence gating to prevent false-positive text hallucination on noisy
corneal reflections.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import shutil
from typing import Optional

import cv2
import numpy as np

from .image_reconstructor import ReconstructionResult

try:
    import pytesseract
    from pytesseract import Output as TessOutput
except ImportError:  # pragma: no cover - handled gracefully at runtime
    pytesseract = None
    TessOutput = None


DEFAULT_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?:-_"


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output with confidence filtering metadata."""

    text: str
    raw_text: str
    confidence: float            # Mean word confidence (0-100)
    accepted: bool               # True if confidence & text checks pass
    variant: str                 # Winning image/PSM variant name
    engine: str                  # "tesseract" or "unavailable"
    word_confidences: list[tuple[str, float]]


class OCREngine:
    """Multi-pass Tesseract OCR engine tuned for short reflected text."""

    def __init__(
        self,
        min_confidence: float = 45.0,
        lang: str = "eng",
        allowlist: str = DEFAULT_ALLOWLIST,
    ) -> None:
        self.min_confidence = min_confidence
        self.lang = lang
        self.allowlist = allowlist

    @staticmethod
    def is_available() -> bool:
        """Return True if both `pytesseract` and the `tesseract` binary exist."""
        return pytesseract is not None and shutil.which("tesseract") is not None

    def recognize(
        self,
        recon: ReconstructionResult,
        *,
        try_mirrored: bool = False,
        fast: bool = False,
    ) -> OCRResult:
        """Run multi-pass OCR and return the highest-scoring non-garbage candidate."""
        if not self.is_available():
            return OCRResult(
                text="",
                raw_text="",
                confidence=0.0,
                accepted=False,
                variant="none",
                engine="unavailable",
                word_confidences=[],
            )

        upper_wl = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        if fast:
            candidates: list[tuple[str, np.ndarray, int, str]] = [
                ("binary_psm7", recon.binary_ocr, 7, self.allowlist),
            ]
            if try_mirrored:
                candidates.append(("mirror_binary_psm7", cv2.flip(recon.binary_ocr, 1), 7, self.allowlist))
        else:
            candidates = [
                ("binary_psm7", recon.binary_ocr, 7, self.allowlist),
                ("binary_upper_psm7", recon.binary_ocr, 7, upper_wl),
                ("binary_psm6", recon.binary_ocr, 6, self.allowlist),
                ("gray_psm7", recon.enhanced_gray, 7, self.allowlist),
                ("gray_psm11", recon.enhanced_gray, 11, self.allowlist),
                ("binary_psm8", recon.binary_ocr, 8, self.allowlist),
            ]
            if try_mirrored:
                flipped_bin = cv2.flip(recon.binary_ocr, 1)
                candidates.extend(
                    [
                        ("mirror_binary_psm7", flipped_bin, 7, self.allowlist),
                        ("mirror_gray_psm7", cv2.flip(recon.enhanced_gray, 1), 7, self.allowlist),
                    ]
                )

        best: Optional[OCRResult] = None
        best_rank = float("-inf")

        for label, img, psm, wl in candidates:
            result = self._run_single(img, label=label, psm=psm, allowlist=wl)
            # Rank prefers high confidence with meaningful alphanumeric content.
            alnum_len = sum(ch.isalnum() for ch in result.raw_text)
            len_bonus = min(alnum_len, 16) * 1.4
            rank = result.confidence + (len_bonus if result.raw_text else -50.0)
            if alnum_len == 0:
                rank -= 40.0
            if rank > best_rank:
                best_rank = rank
                best = result

        assert best is not None
        return best

    def _run_single(
        self,
        image: np.ndarray,
        *,
        label: str,
        psm: int,
        allowlist: Optional[str] = None,
    ) -> OCRResult:
        assert pytesseract is not None and TessOutput is not None
        wl = self.allowlist if allowlist is None else allowlist
        config = (
            f"--oem 3 --psm {psm} -c preserve_interword_spaces=1 "
            f'-c tessedit_char_whitelist="{wl}"'
        )
        data = pytesseract.image_to_data(
            image,
            lang=self.lang,
            config=config,
            output_type=TessOutput.DICT,
        )

        words: list[str] = []
        word_confs: list[tuple[str, float]] = []
        n = len(data.get("text", []))
        for i in range(n):
            token = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not token or conf < 0:
                continue
            words.append(token)
            word_confs.append((token, conf))

        raw_text = re.sub(r"\s+", " ", " ".join(words)).strip()
        # General OCR homoglyph cleanup: in all-caps text (e.g. screen/signage),
        # sans-serif 'I' is commonly misread as lowercase 'l' (e.g. "Al LAB" -> "AI LAB").
        if raw_text and any(ch.isupper() for ch in raw_text):
            other_lower = [ch for ch in raw_text if ch.islower() and ch != "l"]
            if not other_lower and "l" in raw_text:
                raw_text = raw_text.replace("l", "I")
                word_confs = [(w.replace("l", "I"), c) for w, c in word_confs]

        mean_conf = (
            float(np.mean([c for _, c in word_confs])) if word_confs else 0.0
        )

        # False-text guard: require confidence threshold & at least 1 alphanumeric char.
        alnum_count = sum(ch.isalnum() for ch in raw_text)
        accepted = bool(raw_text) and alnum_count >= 1 and mean_conf >= self.min_confidence
        filtered_text = raw_text if accepted else ""

        return OCRResult(
            text=filtered_text,
            raw_text=raw_text,
            confidence=mean_conf,
            accepted=accepted,
            variant=label,
            engine="tesseract",
            word_confidences=word_confs,
        )
