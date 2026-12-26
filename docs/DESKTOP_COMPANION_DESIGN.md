# Optional Local Desktop Companion Architecture (Design Only)

**Default Mode:** Browser-only `Eye Control` tab inside `Face & Corneal Vision Studio`.  
**Scope:** This document designs a **separate, opt-in** local companion process for users who want OS-wide hands-free pointer or keyboard control on their **own** computer. It is intentionally NOT enabled by default and is NOT bundled into the hosted web app.

## Core Privacy & Safety Principles
1. **Localhost-only IPC with explicit pairing:** The companion binds strictly to `127.0.0.1` on an ephemeral port using a short-lived one-time pairing token shown in the terminal.
2. **Standard OS Accessibility APIs only:**
   - **Windows:** UI Automation + `SendInput` (requires user's standard desktop session; never elevates or bypasses UAC).
   - **macOS:** `CGEvent` + Accessibility permission granted explicitly in *System Settings → Privacy & Security → Accessibility*.
   - **Linux:** AT-SPI / `xdotool` (X11) or `libei` / compositor portal (Wayland).
3. **Zero video transmission:** Only calibrated normalized pointer deltas `(x, y)`, scroll intents, and explicit confirmed action events travel over local IPC — **no camera frames, no face mesh, no identity vectors, no corneal reflections**.
4. **Hardware-level kill switch:** Global OS shortcut (`Ctrl + Alt + Esc`) immediately disables input injection and clears the session token.
5. **Tracking-loss fail-safe:** Heartbeat timeout (`> 500 ms`) or `facePresent = false` immediately releases any held action and switches to `PAUSED`.

## Phased Rollout Plan
| Phase | Deliverable | Platform Scope |
| :---: | :--- | :--- |
| Phase A (Built) | Browser-only Eye Control MVP (5/9-pt calibration, dwell, blink guard, scroll, on-screen keyboard, Escape stop) | All modern browsers (sandboxed to app tab) |
| Phase B (Planned) | Real-world lighting & multi-device gaze benchmark study (with consented participants) | Windows laptops + Android phones |
| Phase C (Optional) | Standalone opt-in Python/Rust local companion exposing `127.0.0.1` WebSocket with pairing token + OS permission wizard | Windows / Linux / macOS |
| Phase D (Optional) | Per-app accessibility profiles (e.g. browser scrolling vs media controls) with user-configurable confirmation rules | Local desktop only |
