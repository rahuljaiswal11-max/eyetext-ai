"""EyeText AI — Phase 8: Cross-Platform / Windows Desktop Studio App.

Built with Python's standard `tkinter` + Pillow + OpenCV so it runs cleanly on
Windows (and Linux/macOS) without heavy extra UI frameworks.

Features:
  - Load any eye photo, run a synthetic test frame, or stream a live webcam
  - Live tuning sliders: Corneal unwarp (k1), Reflection threshold, CLAHE clip,
    Min OCR confidence, and Horizontal Mirror toggle
  - Stage viewer: Full Pipeline Strip, Eye Detection, Reflection Mask,
    Extracted Patch, Reconstructed Gray, or OCR Binary
  - One-click export of all stage PNGs and `report.json`

Launch:
    python src/desktop_app.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_reconstructor import ReconstructionConfig
from src.ocr_engine import OCREngine
from src.pipeline import (
    DEFAULT_RUNS_DIR,
    EyeTextPipeline,
    PipelineOutput,
    make_synthetic_corneal_frame,
)


def create_pipeline_from_params(
    *,
    unwarp_k1: float,
    clahe_clip: float,
    mirror_flip: bool,
    min_ocr_conf: float,
    manual_threshold: int,
) -> EyeTextPipeline:
    cfg = ReconstructionConfig(
        unwarp_k1=unwarp_k1,
        clahe_clip=clahe_clip,
        mirror_flip=mirror_flip,
    )
    thresh = None if manual_threshold <= 0 else manual_threshold
    return EyeTextPipeline(
        recon_config=cfg,
        min_ocr_confidence=min_ocr_conf,
        manual_threshold=thresh,
        try_mirrored=not mirror_flip,
    )


def launch_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("EyeText AI — Desktop Studio (Windows Prototype)")
    root.geometry("1280x780")
    root.configure(bg="#11161d")

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("TFrame", background="#11161d")
    style.configure("Card.TFrame", background="#19212b")
    style.configure("TLabel", background="#19212b", foreground="#e6edf5", font=("Segoe UI", 10))
    style.configure("Title.TLabel", background="#11161d", foreground="#f5f8fc", font=("Segoe UI", 16, "bold"))
    style.configure("Muted.TLabel", background="#19212b", foreground="#8fa3ba", font=("Segoe UI", 9))
    style.configure("OCR.TLabel", background="#19212b", foreground="#5ce69a", font=("Consolas", 18, "bold"))

    state: dict[str, object] = {
        "frame": None,
        "output": None,
        "source": "none",
        "cap": None,
        "camera_running": False,
        "photo": None,
    }

    # --- Header ---
    header = ttk.Frame(root)
    header.pack(fill="x", padx=16, pady=(12, 6))
    ttk.Label(header, text="EyeText AI — Corneal Reflection OCR Studio", style="Title.TLabel").pack(side="left")
    engine_label = "Tesseract Ready" if OCREngine.is_available() else "Tesseract Missing (install tesseract-ocr)"
    engine_color = "#5ce69a" if OCREngine.is_available() else "#ffb86b"
    tk.Label(header, text=engine_label, bg="#11161d", fg=engine_color, font=("Segoe UI", 10, "bold")).pack(side="right")

    body = ttk.Frame(root)
    body.pack(fill="both", expand=True, padx=16, pady=8)

    # --- Left Control Panel ---
    panel = ttk.Frame(body, style="Card.TFrame", padding=14)
    panel.pack(side="left", fill="y", padx=(0, 12))

    ttk.Label(panel, text="Input Source", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
    btn_row1 = ttk.Frame(panel, style="Card.TFrame")
    btn_row1.pack(fill="x", pady=2)

    cam_btn = ttk.Button(btn_row1, text="Start Webcam", command=lambda: toggle_camera())
    cam_btn.pack(fill="x", pady=2)
    ttk.Button(btn_row1, text="Open Eye Image...", command=lambda: load_image()).pack(fill="x", pady=2)
    ttk.Button(btn_row1, text="Generate Test Eye", command=lambda: load_synthetic()).pack(fill="x", pady=2)

    ttk.Separator(panel, orient="horizontal").pack(fill="x", pady=12)
    ttk.Label(panel, text="Reconstruction & OCR Tuning", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))

    unwarp_var = tk.DoubleVar(value=-0.10)
    clahe_var = tk.DoubleVar(value=2.2)
    thresh_var = tk.IntVar(value=0)
    conf_var = tk.DoubleVar(value=45.0)
    mirror_var = tk.BooleanVar(value=False)
    stage_var = tk.StringVar(value="Summary Strip")

    def add_slider(label: str, var: tk.Variable, frm: float, to: float, step: float = 0.01) -> None:
        ttk.Label(panel, text=label, style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        scale = tk.Scale(
            panel,
            variable=var,
            from_=frm,
            to=to,
            resolution=step,
            orient="horizontal",
            bg="#19212b",
            fg="#e6edf5",
            highlightthickness=0,
            troughcolor="#293545",
            length=230,
        )
        scale.pack(fill="x")

    add_slider("Corneal Unwarp (k1)", unwarp_var, -0.35, 0.25, 0.01)
    add_slider("CLAHE Contrast Clip", clahe_var, 0.8, 4.5, 0.1)
    add_slider("Manual Threshold (0=Auto)", thresh_var, 0, 245, 1)
    add_slider("Min OCR Confidence (%)", conf_var, 0, 95, 1)

    ttk.Checkbutton(panel, text="Mirror Flip Reflection", variable=mirror_var).pack(anchor="w", pady=(8, 4))

    ttk.Label(panel, text="View Stage", style="Muted.TLabel").pack(anchor="w", pady=(8, 2))
    stage_menu = ttk.Combobox(
        panel,
        textvariable=stage_var,
        state="readonly",
        values=[
            "Summary Strip",
            "Original",
            "Eye Detection",
            "Reflection Mask",
            "Extracted Patch",
            "Reconstructed Gray",
            "OCR Binary",
        ],
    )
    stage_menu.pack(fill="x")
    stage_menu.bind("<<ComboboxSelected>>", lambda _e: render_current())

    ttk.Button(panel, text="Run Pipeline Now", command=lambda: analyze_frame()).pack(fill="x", pady=(12, 4))
    ttk.Button(panel, text="Export Stages & Report", command=lambda: export_run()).pack(fill="x", pady=2)

    ttk.Separator(panel, orient="horizontal").pack(fill="x", pady=12)
    ttk.Label(panel, text="Recognized Text", style="Muted.TLabel").pack(anchor="w")
    ocr_text_var = tk.StringVar(value="—")
    ocr_meta_var = tk.StringVar(value="Load an image or start webcam.")
    ttk.Label(panel, textvariable=ocr_text_var, style="OCR.TLabel", wraplength=230).pack(anchor="w", pady=(2, 4))
    ttk.Label(panel, textvariable=ocr_meta_var, style="Muted.TLabel", wraplength=230).pack(anchor="w")

    # --- Right Display Canvas ---
    display_card = ttk.Frame(body, style="Card.TFrame", padding=10)
    display_card.pack(side="right", fill="both", expand=True)
    image_label = tk.Label(display_card, bg="#0d1117", text="EyeText AI Preview", fg="#64788f")
    image_label.pack(fill="both", expand=True)

    def show_bgr_or_gray(img: np.ndarray) -> None:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cw = max(image_label.winfo_width(), 640)
        ch = max(image_label.winfo_height(), 420)
        h, w = rgb.shape[:2]
        scale = min((cw - 16) / float(max(w, 1)), (ch - 16) / float(max(h, 1)))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        photo = ImageTk.PhotoImage(Image.fromarray(resized))
        state["photo"] = photo
        image_label.configure(image=photo, text="")

    def render_current() -> None:
        out: Optional[PipelineOutput] = state["output"]  # type: ignore[assignment]
        frame: Optional[np.ndarray] = state["frame"]  # type: ignore[assignment]
        if out is None:
            if frame is not None:
                show_bgr_or_gray(frame)
            return
        mapping = {
            "Summary Strip": out.summary_strip,
            "Original": out.input_frame,
            "Eye Detection": out.eye_vis,
            "Reflection Mask": out.reflection_vis,
            "Extracted Patch": out.reflection.patch,
            "Reconstructed Gray": out.reconstruction.enhanced_gray,
            "OCR Binary": out.reconstruction.binary_ocr,
        }
        chosen = mapping.get(stage_var.get(), out.summary_strip)
        show_bgr_or_gray(chosen)

    def analyze_frame() -> None:
        frame: Optional[np.ndarray] = state["frame"]  # type: ignore[assignment]
        if frame is None:
            return
        pipe = create_pipeline_from_params(
            unwarp_k1=float(unwarp_var.get()),
            clahe_clip=float(clahe_var.get()),
            mirror_flip=bool(mirror_var.get()),
            min_ocr_conf=float(conf_var.get()),
            manual_threshold=int(thresh_var.get()),
        )
        out = pipe.process_frame(frame)
        state["output"] = out
        if out.ocr.accepted:
            ocr_text_var.set(out.ocr.text)
        else:
            ocr_text_var.set("(no confident text)")
        ocr_meta_var.set(
            f"Conf: {out.ocr.confidence:.1f}% | Sharp: {out.sharpness:.0f} | "
            f"Eye: {out.eye.method} | {out.latency_ms:.0f} ms"
        )
        render_current()

    def load_image() -> None:
        stop_camera()
        path = filedialog.askopenfilename(
            title="Select Eye Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif"), ("All files", "*.*")],
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("EyeText AI", f"Could not read image:\n{path}")
            return
        state["frame"] = img
        state["source"] = path
        analyze_frame()

    def load_synthetic() -> None:
        stop_camera()
        img = make_synthetic_corneal_frame("EYETEXT", barrel_k1=0.14)
        state["frame"] = img
        state["source"] = "synthetic:EYETEXT"
        analyze_frame()

    def stop_camera() -> None:
        state["camera_running"] = False
        cap = state.get("cap")
        if cap is not None:
            cap.release()  # type: ignore[attr-defined]
            state["cap"] = None
        cam_btn.configure(text="Start Webcam")

    def poll_camera() -> None:
        if not state["camera_running"]:
            return
        cap = state.get("cap")
        if cap is None:
            return
        ret, frame = cap.read()  # type: ignore[attr-defined]
        if ret and frame is not None:
            state["frame"] = frame
            show_bgr_or_gray(frame)
        root.after(30, poll_camera)

    def toggle_camera() -> None:
        if state["camera_running"]:
            stop_camera()
            analyze_frame()
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showwarning(
                "EyeText AI",
                "Could not open webcam index 0.\nCheck camera permissions or use 'Open Eye Image...' / 'Generate Test Eye'.",
            )
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        state["cap"] = cap
        state["camera_running"] = True
        state["source"] = "cam:0"
        cam_btn.configure(text="Capture & Analyze")
        poll_camera()

    def export_run() -> None:
        out: Optional[PipelineOutput] = state["output"]  # type: ignore[assignment]
        if out is None:
            messagebox.showinfo("EyeText AI", "Run the pipeline on an image first.")
            return
        run_dir = DEFAULT_RUNS_DIR / f"desktop_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pipe = EyeTextPipeline()
        pipe.save_artifacts(out, run_dir, source=str(state["source"]))
        messagebox.showinfo("EyeText AI", f"Saved all stages and report.json to:\n{run_dir}")

    root.protocol("WM_DELETE_WINDOW", lambda: (stop_camera(), root.destroy()))
    root.after(150, load_synthetic)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="EyeText AI Desktop Studio")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify desktop pipeline helper logic headlessly without opening a window.",
    )
    args = parser.parse_args()
    if args.self_test:
        pipe = create_pipeline_from_params(
            unwarp_k1=-0.10,
            clahe_clip=2.2,
            mirror_flip=False,
            min_ocr_conf=45.0,
            manual_threshold=0,
        )
        out = pipe.process_frame(make_synthetic_corneal_frame("READY"), ground_truth="READY")
        print(f"[SELF-TEST] text='{out.ocr.text}' conf={out.ocr.confidence:.1f}% exact={out.evaluation.exact_match if out.evaluation else False}")
        return 0
    return launch_gui()


if __name__ == "__main__":
    sys.exit(main())
