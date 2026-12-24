"""EyeText AI — utility script to probe available camera indices.

Run this before Phase 1 if your webcam does not open on index 0.
Example:
    python scripts/list_cameras.py
    python scripts/list_cameras.py --max-index 6
"""

from __future__ import annotations

import argparse
import platform
import sys

import cv2


def probe_cameras(max_index: int = 5) -> list[dict[str, object]]:
    """Try opening camera indices 0..max_index-1 and return metadata."""
    found: list[dict[str, object]] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY

    for index in range(max_index):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(index)

        if not cap.isOpened():
            cap.release()
            continue

        ret, _ = cap.read()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

        if ret:
            found.append(
                {
                    "index": index,
                    "width": width,
                    "height": height,
                    "fps": fps,
                }
            )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe available local cameras.")
    parser.add_argument(
        "--max-index",
        type=int,
        default=5,
        help="Number of camera indices to test starting from 0 (default: 5).",
    )
    args = parser.parse_args()

    cameras = probe_cameras(max_index=max(1, args.max_index))
    if not cameras:
        print("No working cameras detected.")
        print(
            "Hints: check USB connection, close apps using the webcam "
            "(Zoom/Teams/Browser), and verify OS camera privacy permissions."
        )
        return 1

    print(f"Detected {len(cameras)} camera(s):")
    for cam in cameras:
        fps_str = f"{cam['fps']:.1f}" if cam["fps"] > 0 else "unknown"
        print(
            f"  index={cam['index']}  resolution={cam['width']}x{cam['height']}  "
            f"reported_fps={fps_str}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
