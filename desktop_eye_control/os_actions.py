"""Safety-first PyAutoGUI OS automation wrapper with failsafe and dry-run mode."""

from __future__ import annotations

import logging
from typing import Tuple

log = logging.getLogger(__name__)


class SafeOSActionController:
    """Executes local OS mouse/keyboard actions via PyAutoGUI with strict guardrails.

    - Always enables PyAutoGUI FAILSAFE (moving mouse to top-left aborts).
    - Supports `dry_run=True` to test calibration & triggers without touching OS cursor.
    - Respects OS accessibility permissions; never bypasses system security prompts.
    """

    def __init__(self, dry_run: bool = False, default_screen: Tuple[int, int] = (1920, 1080)) -> None:
        self.dry_run = bool(dry_run)
        self._default_screen = default_screen
        self._pyautogui = None
        self._tts = None
        if not self.dry_run:
            self._init_pyautogui()

    def _init_pyautogui(self) -> None:
        try:
            import pyautogui
        except Exception as exc:  # pragma: no cover - headless CI fallback
            log.warning("PyAutoGUI unavailable (%s); falling back to dry-run mode.", exc)
            self.dry_run = True
            return

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        self._pyautogui = pyautogui

    def screen_size(self) -> Tuple[int, int]:
        if self._pyautogui is not None:
            w, h = self._pyautogui.size()
            return int(w), int(h)
        return self._default_screen

    def move_to(self, x_px: int, y_px: int) -> None:
        if self.dry_run or self._pyautogui is None:
            return
        self._pyautogui.moveTo(int(x_px), int(y_px), duration=0)

    def left_click(self, x_px: int | None = None, y_px: int | None = None) -> None:
        if self.dry_run or self._pyautogui is None:
            log.info("[DRY-RUN] left_click(%s, %s)", x_px, y_px)
            return
        self._pyautogui.click(x=x_px, y=y_px, button="left")

    def right_click(self) -> None:
        if self.dry_run or self._pyautogui is None:
            log.info("[DRY-RUN] right_click()")
            return
        self._pyautogui.click(button="right")

    def scroll(self, clicks: int) -> None:
        if clicks == 0:
            return
        if self.dry_run or self._pyautogui is None:
            log.info("[DRY-RUN] scroll(%d)", clicks)
            return
        self._pyautogui.scroll(int(clicks))

    def press_enter(self) -> None:
        if self.dry_run or self._pyautogui is None:
            log.info("[DRY-RUN] press_enter()")
            return
        self._pyautogui.press("enter")

    def speak(self, message: str) -> None:
        if self.dry_run:
            log.info("[DRY-RUN] speak(%r)", message)
            return
        try:
            if self._tts is None:
                import pyttsx3  # Optional local offline TTS

                self._tts = pyttsx3.init()
            self._tts.say(message)
            self._tts.runAndWait()
        except Exception:
            # Graceful console fallback when pyttsx3 is not installed
            print(f"[SPEAK] {message}")

    def execute_named_action(self, action: str, speak_message: str = "") -> None:
        if action == "enter":
            self.press_enter()
        elif action == "right_click":
            self.right_click()
        elif action == "speak":
            self.speak(speak_message or "Hello, eye control is active.")
        elif action == "none":
            return
