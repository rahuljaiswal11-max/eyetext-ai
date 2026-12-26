"""Intentional trigger state machines: dwell-click, edge scroll, and blink gestures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple


@dataclass
class DwellState:
    progress: float
    triggered: bool
    anchor_px: Optional[Tuple[int, int]]


class DwellClickTrigger:
    """Triggers a click when cursor stays within `radius_px` for `dwell_seconds`."""

    def __init__(
        self,
        dwell_seconds: float = 1.25,
        radius_px: float = 48.0,
        cooldown_seconds: float = 0.9,
    ) -> None:
        self.dwell_seconds = max(0.25, float(dwell_seconds))
        self.radius_px = max(12.0, float(radius_px))
        self.cooldown_seconds = max(0.2, float(cooldown_seconds))
        self._anchor: Optional[Tuple[int, int]] = None
        self._started_at: float = 0.0
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self._anchor = None
        self._started_at = 0.0

    def update(self, x_px: int, y_px: int, now_s: float) -> DwellState:
        if now_s < self._cooldown_until:
            return DwellState(progress=0.0, triggered=False, anchor_px=None)

        if self._anchor is None:
            self._anchor = (int(x_px), int(y_px))
            self._started_at = now_s
            return DwellState(progress=0.0, triggered=False, anchor_px=self._anchor)

        dist = math.hypot(x_px - self._anchor[0], y_px - self._anchor[1])
        if dist > self.radius_px:
            self._anchor = (int(x_px), int(y_px))
            self._started_at = now_s
            return DwellState(progress=0.0, triggered=False, anchor_px=self._anchor)

        elapsed = now_s - self._started_at
        progress = max(0.0, min(1.0, elapsed / self.dwell_seconds))
        if elapsed >= self.dwell_seconds:
            anchor = self._anchor
            self._anchor = None
            self._started_at = 0.0
            self._cooldown_until = now_s + self.cooldown_seconds
            return DwellState(progress=1.0, triggered=True, anchor_px=anchor)

        return DwellState(progress=progress, triggered=False, anchor_px=self._anchor)


class EdgeScrollController:
    """Throttled vertical scrolling when gaze rests inside top/bottom edge bands."""

    def __init__(
        self,
        zone_ratio: float = 0.09,
        interval_seconds: float = 0.08,
        scroll_step: int = 110,
    ) -> None:
        self.zone_ratio = max(0.02, min(0.30, float(zone_ratio)))
        self.interval_seconds = max(0.03, float(interval_seconds))
        self.scroll_step = int(scroll_step)
        self._last_scroll_s: float = 0.0

    def update(self, y_norm: float, now_s: float) -> Tuple[Literal["up", "down", "none"], int]:
        if y_norm <= self.zone_ratio:
            direction: Literal["up", "down", "none"] = "up"
        elif y_norm >= 1.0 - self.zone_ratio:
            direction = "down"
        else:
            return "none", 0

        if now_s - self._last_scroll_s < self.interval_seconds:
            return direction, 0

        self._last_scroll_s = now_s
        delta = self.scroll_step if direction == "up" else -self.scroll_step
        return direction, delta


@dataclass
class BlinkEvent:
    gesture: Literal["none", "prolonged_blink", "double_blink"]
    duration_ms: float = 0.0


class BlinkGestureDetector:
    """Detects deliberate prolonged blinks and double blinks from EAR values.

    - Single natural blink (< prolonged_min_ms) is ignored unless paired into a
      double blink inside `double_window_ms`.
    - Prolonged blink in [prolonged_min_ms, prolonged_max_ms] fires immediately.
    - Very long eye closures (> prolonged_max_ms) are ignored (e.g. resting eyes).
    """

    def __init__(
        self,
        ear_threshold: float = 0.21,
        blink_min_ms: float = 90.0,
        prolonged_min_ms: float = 340.0,
        prolonged_max_ms: float = 980.0,
        double_window_ms: float = 700.0,
        cooldown_ms: float = 1100.0,
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.blink_min_ms = float(blink_min_ms)
        self.prolonged_min_ms = float(prolonged_min_ms)
        self.prolonged_max_ms = float(prolonged_max_ms)
        self.double_window_ms = float(double_window_ms)
        self.cooldown_ms = float(cooldown_ms)

        self._closed_at_ms: Optional[float] = None
        self._last_short_blink_ms: Optional[float] = None
        self._cooldown_until_ms: float = 0.0

    def reset(self) -> None:
        self._closed_at_ms = None
        self._last_short_blink_ms = None

    @property
    def is_blinking(self) -> bool:
        return self._closed_at_ms is not None

    def update(self, avg_ear: float, now_ms: float) -> BlinkEvent:
        if avg_ear < self.ear_threshold:
            if self._closed_at_ms is None:
                self._closed_at_ms = now_ms
            return BlinkEvent(gesture="none", duration_ms=now_ms - self._closed_at_ms)

        # Eyes open — evaluate completed closure if any
        if self._closed_at_ms is None:
            return BlinkEvent(gesture="none", duration_ms=0.0)

        duration_ms = now_ms - self._closed_at_ms
        self._closed_at_ms = None

        if now_ms < self._cooldown_until_ms or duration_ms < self.blink_min_ms:
            return BlinkEvent(gesture="none", duration_ms=duration_ms)

        # Deliberate prolonged blink
        if self.prolonged_min_ms <= duration_ms <= self.prolonged_max_ms:
            self._last_short_blink_ms = None
            self._cooldown_until_ms = now_ms + self.cooldown_ms
            return BlinkEvent(gesture="prolonged_blink", duration_ms=duration_ms)

        # Natural short blink — check if paired into double blink
        if duration_ms < self.prolonged_min_ms:
            if (
                self._last_short_blink_ms is not None
                and (now_ms - self._last_short_blink_ms) <= self.double_window_ms
            ):
                self._last_short_blink_ms = None
                self._cooldown_until_ms = now_ms + self.cooldown_ms
                return BlinkEvent(gesture="double_blink", duration_ms=duration_ms)
            self._last_short_blink_ms = now_ms

        return BlinkEvent(gesture="none", duration_ms=duration_ms)
