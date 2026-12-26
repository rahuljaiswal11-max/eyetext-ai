"""OpenCV + MediaPipe 478-point hybrid iris & head-pose gaze estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import EyeControlConfig

# MediaPipe 478-landmark indices
LEFT_EYE_EAR = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR = (362, 385, 387, 263, 373, 380)
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)  # nose, chin, L-eye, R-eye, L-mouth, R-mouth

# Canonical 3D facial model points (mm, centered at nose tip)
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye outer corner
        (43.3, 32.7, -26.0),      # Right eye outer corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1),     # Right mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class GazeSample:
    face_present: bool
    iris_x: float = 0.5
    iris_y: float = 0.5
    fused_x: float = 0.5
    fused_y: float = 0.5
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    ear_left: float = 0.3
    ear_right: float = 0.3
    avg_ear: float = 0.3
    confidence: float = 0.0
    face_width_pct: float = 0.0
    landmarks_px: Optional[List[Tuple[float, float]]] = None


def compute_ear(lm_px: List[Tuple[float, float]], idx: Tuple[int, int, int, int, int, int]) -> float:
    """Compute Eye Aspect Ratio (EAR) for blink detection."""
    p0, p1, p2, p3, p4, p5 = (lm_px[i] for i in idx)
    v1 = math.hypot(p1[0] - p5[0], p1[1] - p5[1])
    v2 = math.hypot(p2[0] - p4[0], p2[1] - p4[1])
    hz = math.hypot(p0[0] - p3[0], p0[1] - p3[1])
    return (v1 + v2) / (2.0 * max(hz, 1e-4))


def compute_binocular_iris_ratio(lm_px: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Return normalized binocular iris-in-socket coordinates (x, y in [0..1])."""
    if len(lm_px) < 478:
        return 0.5, 0.5

    l_iris = lm_px[LEFT_IRIS_CENTER]
    r_iris = lm_px[RIGHT_IRIS_CENTER]

    l_min_x = min(lm_px[33][0], lm_px[133][0])
    l_span_x = max(abs(lm_px[133][0] - lm_px[33][0]), 1e-4)
    r_min_x = min(lm_px[362][0], lm_px[263][0])
    r_span_x = max(abs(lm_px[263][0] - lm_px[362][0]), 1e-4)

    l_min_y = min(lm_px[159][1], lm_px[145][1])
    l_span_y = max(abs(lm_px[145][1] - lm_px[159][1]), 1e-4)
    r_min_y = min(lm_px[386][1], lm_px[374][1])
    r_span_y = max(abs(lm_px[374][1] - lm_px[386][1]), 1e-4)

    hx = ((l_iris[0] - l_min_x) / l_span_x + (r_iris[0] - r_min_x) / r_span_x) / 2.0
    vy = ((l_iris[1] - l_min_y) / l_span_y + (r_iris[1] - r_min_y) / r_span_y) / 2.0
    return max(0.0, min(1.0, hx)), max(0.0, min(1.0, vy))


def estimate_head_pose_deg(
    lm_px: List[Tuple[float, float]],
    frame_w: int,
    frame_h: int,
) -> Tuple[float, float, float]:
    """Estimate (yaw, pitch, roll) in degrees using cv2.solvePnP."""
    img_pts = np.array([lm_px[i] for i in POSE_LANDMARKS], dtype=np.float64)
    focal = float(frame_w)
    cam_matrix = np.array(
        [
            [focal, 0.0, frame_w / 2.0],
            [0.0, focal, frame_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        img_pts,
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    # Note: RQDecomp3x3 returns (pitch, yaw, roll) in degrees
    del tvec
    pitch = float(max(-45.0, min(45.0, angles[0])))
    yaw = float(max(-55.0, min(55.0, angles[1])))
    roll = float(max(-45.0, min(45.0, angles[2])))
    return yaw, pitch, roll


def fuse_gaze(
    iris_x: float,
    iris_y: float,
    yaw_deg: float,
    pitch_deg: float,
    cfg: EyeControlConfig,
) -> Tuple[float, float]:
    """Fuse binocular iris offset with head pose (hybrid mode) or return iris only."""
    if cfg.tracking_mode == "iris":
        return max(0.0, min(1.0, iris_x)), max(0.0, min(1.0, iris_y))

    head_x = 0.5 + yaw_deg / max(5.0, cfg.yaw_full_range_deg)
    head_y = 0.5 - pitch_deg / max(5.0, cfg.pitch_full_range_deg)
    w_eye = cfg.hybrid_eye_weight
    w_head = cfg.hybrid_head_weight
    norm = max(1e-4, w_eye + w_head)

    fx = (iris_x * w_eye + head_x * w_head) / norm
    fy = (iris_y * w_eye + head_y * w_head) / norm
    return max(0.0, min(1.0, fx)), max(0.0, min(1.0, fy))


class MediaPipeHybridTracker:
    """Lazy-loading MediaPipe 478-point tracker supporting BOTH APIs:
    1. Legacy `mp.solutions.face_mesh` (mediapipe <= 0.10.21)
    2. Modern `mediapipe.tasks.python.vision.FaceLandmarker` (mediapipe >= 0.10.30)

    All video frames remain 100% local on-device.
    """

    TASK_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    def __init__(self, cfg: EyeControlConfig) -> None:
        self.cfg = cfg
        self._mesh = None
        self._landmarker = None
        self._backend: Optional[str] = None
        self._mp = None
        self._last_ts_ms: int = 0

    def _download_task_model(self) -> str:
        from pathlib import Path
        import urllib.request

        cache_dir = Path.home() / ".cache" / "eyetext_ai"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "face_landmarker.task"
        if not model_path.exists() or model_path.stat().st_size < 100_000:
            print(f"[INFO] Downloading MediaPipe face_landmarker.task once to {model_path} ...")
            urllib.request.urlretrieve(self.TASK_MODEL_URL, str(model_path))
        return str(model_path)

    def _ensure_model(self) -> None:
        if self._backend is not None:
            return
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Run: python -m pip install -r requirements-desktop.txt"
            ) from exc

        self._mp = mp

        # Backend 1: Legacy solutions.face_mesh
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,  # Enables 468 + 10 iris landmarks = 478 points
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._backend = "solutions"
            return

        # Backend 2: Modern MediaPipe Tasks FaceLandmarker
        try:
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise RuntimeError(
                "Installed MediaPipe build lacks both solutions.face_mesh and tasks.vision. "
                "Reinstall via: python -m pip install -r requirements-desktop.txt"
            ) from exc

        model_path = self._download_task_model()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._backend = "tasks"

    def process_frame(self, frame_bgr: np.ndarray) -> GazeSample:
        import time

        self._ensure_model()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        raw = None
        if self._backend == "solutions":
            res = self._mesh.process(rgb)
            if not res.multi_face_landmarks:
                return GazeSample(face_present=False)
            raw = res.multi_face_landmarks[0].landmark
        else:
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = ts_ms
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect_for_video(mp_img, ts_ms)
            if not res.face_landmarks:
                return GazeSample(face_present=False)
            raw = res.face_landmarks[0]

        lm_px = [(p.x * w, p.y * h) for p in raw]

        xs = [p[0] for p in lm_px[:468]]
        face_width_pct = ((max(xs) - min(xs)) / max(1, w)) * 100.0

        ear_l = compute_ear(lm_px, LEFT_EYE_EAR)
        ear_r = compute_ear(lm_px, RIGHT_EYE_EAR)
        avg_ear = (ear_l + ear_r) / 2.0

        iris_x, iris_y = compute_binocular_iris_ratio(lm_px)
        yaw, pitch, roll = estimate_head_pose_deg(lm_px, w, h)
        fused_x, fused_y = fuse_gaze(iris_x, iris_y, yaw, pitch, self.cfg)

        # Confidence heuristics from face size and frontal pose
        pose_penalty = min(0.55, (abs(yaw) + abs(pitch)) / 90.0)
        size_bonus = min(1.0, face_width_pct / 22.0)
        conf = max(0.25, min(1.0, 0.55 + 0.45 * size_bonus - pose_penalty))

        return GazeSample(
            face_present=True,
            iris_x=iris_x,
            iris_y=iris_y,
            fused_x=fused_x,
            fused_y=fused_y,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            ear_left=ear_l,
            ear_right=ear_r,
            avg_ear=avg_ear,
            confidence=conf,
            face_width_pct=face_width_pct,
            landmarks_px=lm_px,
        )

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        self._backend = None
