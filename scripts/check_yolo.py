"""Offline smoke test for the YOLO perception backend.

Runs the detector on one saved frame and reports the body-frame point, so the
camera-to-body transform can be verified without starting Isaac Lab.

Usage (from the project root):
    python scripts/check_yolo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from demo.perception.stage1_detect import yolo


def main():
    rgb = np.asarray(Image.open("data/raw/seed7/004525.jpg").convert("RGB"))[None]
    depth = np.load("data/raw/seed7/004525_depth.npy")[None, ..., None]
    intrinsics = np.array(
        [[458.12, 0.0, 320.0], [0.0, 458.12, 240.0], [0.0, 0.0, 1.0]]
    )[None]
    obs = {"image": {"head_rgb": rgb, "head_depth": depth, "head_intrinsics": intrinsics}}

    print(f"image {rgb.shape}  depth {depth.shape}  valid {np.isfinite(depth).mean():.0%}")
    targets = yolo.detect_candidates(obs)
    print(f"detections: {len(targets)}")
    for target in targets:
        print(
            f"  {target.class_name:15s} conf={target.confidence:.2f} "
            f"xyz_base=({target.xyz_base[0]:+.2f},{target.xyz_base[1]:+.2f},"
            f"{target.xyz_base[2]:+.2f}) "
            f"range={target.range_m:.2f}m "
            f"bearing={np.degrees(target.bearing_rad):+.1f}deg"
        )


if __name__ == "__main__":
    main()