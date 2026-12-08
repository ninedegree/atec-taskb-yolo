"""Geometric baseline versus the YOLO backend on the same validation frames.

Both sensors are compared under one criterion: did the method locate a
ground-truth object?

    geometric   the 3D detection point projects inside a ground-truth box
    YOLO        the predicted box reaches IoU >= 0.5 against a ground-truth box

The geometric detector is run through the untouched production entry point
(``detect.detect_candidates``) with lidar absent, so only its camera branch is
exercised. Saved frames contain no lidar, and its camera branch is the part
that competes with YOLO for the same RGB-D input.

Reported per method: recall, false positives per frame, median latency.
Writes runs/analysis/baseline_compare.{csv,png}.

Usage (from the project root):
    python scripts/analyze_baseline.py
"""

from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from demo.perception.stage0_frames.frames import nominal_head_intrinsics, project_base_points
from demo.perception.stage1_detect import detect

IMAGES = ROOT / "datasets/taskb/images/val"
LABELS = ROOT / "datasets/taskb/labels/val"
DEPTH_DIR = ROOT / "data/raw/seed13"
MODEL_PATH = ROOT / "weights/best.pt"
OUT_DIR = ROOT / "runs/analysis"

detect.PERCEPTION_BACKEND = "color"  # force the geometric branch
CONF = 0.25
IOU_MATCH = 0.5


def load_gt(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    boxes = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, w, h = (float(value) for value in parts[1:])
        boxes.append(
            np.array(
                [
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ],
                dtype=np.float64,
            )
        )
    return boxes


def intersection_over_union(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def point_inside(point: np.ndarray, box: np.ndarray) -> bool:
    return bool(box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])


def stationary_proprio() -> dict:
    return {
        "base_lin_vel": np.zeros((1, 3)),
        "base_ang_vel": np.zeros((1, 3)),
        "projected_gravity": np.array([[0.0, 0.0, -1.0]]),
    }


def main() -> int:
    if not IMAGES.is_dir():
        print(f"missing validation images: {IMAGES}")
        return 1
    model = YOLO(str(MODEL_PATH))
    intrinsics = nominal_head_intrinsics()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for image_path in sorted(IMAGES.glob("*.jpg")):
        depth_path = DEPTH_DIR / f"{image_path.stem}_depth.npy"
        if not depth_path.is_file():
            continue
        gt = load_gt(LABELS / f"{image_path.stem}.txt", 640, 480)
        if not gt:
            continue
        frames.append((image_path, depth_path, gt))

    if not frames:
        print("no validation frames with labels and depth")
        return 1
    print(f"validation frames: {len(frames)}\n")

    # Warm up both paths once so the first call does not pollute the timing.
    probe = frames[0]
    probe_image = np.asarray(Image.open(probe[0]).convert("RGB"))
    probe_depth = np.load(probe[1])
    probe_obs = {
        "proprio": stationary_proprio(),
        "image": {"head_rgb": probe_image, "head_depth": probe_depth, "head_intrinsics": intrinsics},
    }
    detect.detect_candidates(probe_obs)
    model(np.ascontiguousarray(probe_image[..., ::-1]), conf=CONF, verbose=False)

    geo_ms, yolo_ms = [], []
    geo_hits = geo_fp = yolo_hits = yolo_fp = total_gt = 0

    for image_path, depth_path, gt in frames:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        depth = np.load(depth_path)
        total_gt += len(gt)
        obs = {
            "proprio": stationary_proprio(),
            "image": {"head_rgb": image, "head_depth": depth, "head_intrinsics": intrinsics},
        }

        start = time.perf_counter()
        geometric = detect.detect_candidates(obs)
        geo_ms.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        result = model(np.ascontiguousarray(image[..., ::-1]), conf=CONF, verbose=False)[0]
        yolo_ms.append((time.perf_counter() - start) * 1000.0)

        # Geometric: project every detection point into the image.
        claimed = set()
        for target in geometric:
            pixels_u, pixels_v, depth_z = project_base_points(
                np.asarray(target.xyz_base, dtype=np.float64).reshape(1, 3), intrinsics
            )
            if not np.isfinite(depth_z[0]) or depth_z[0] <= 0.0:
                geo_fp += 1
                continue
            point = np.array([pixels_u[0], pixels_v[0]])
            hit = next(
                (index for index, box in enumerate(gt) if point_inside(point, box)),
                None,
            )
            if hit is None:
                geo_fp += 1
            else:
                claimed.add(hit)
        geo_hits += len(claimed)

        # YOLO: standard IoU matching.
        predictions = []
        if result.boxes is not None and len(result.boxes):
            predictions = [box for box in result.boxes.xyxy.detach().cpu().numpy()]
        claimed = set()
        for box in predictions:
            scores = [intersection_over_union(box, gt_box) for gt_box in gt]
            best = int(np.argmax(scores)) if scores else -1
            if best >= 0 and scores[best] >= IOU_MATCH and best not in claimed:
                claimed.add(best)
            else:
                yolo_fp += 1
        yolo_hits += len(claimed)

    rows = [
        ("recall", geo_hits / total_gt, yolo_hits / total_gt),
        ("false positives per frame", geo_fp / len(frames), yolo_fp / len(frames)),
        ("median latency (ms)", statistics.median(geo_ms), statistics.median(yolo_ms)),
    ]
    print(f"{'metric':<28} {'geometric':>12} {'YOLO':>12}")
    for name, geo_value, yolo_value in rows:
        print(f"{name:<28} {geo_value:>12.2f} {yolo_value:>12.2f}")
    print(f"\nground-truth boxes: {total_gt}")

    csv_path = OUT_DIR / "baseline_compare.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "geometric", "yolo"])
        for name, geo_value, yolo_value in rows:
            writer.writerow([name, f"{geo_value:.4f}", f"{yolo_value:.4f}"])

    figure, axes = plt.subplots(1, 3, figsize=(10.0, 3.4))
    names = ["geometric", "YOLO"]
    colors = ["#9aa7b4", "#3b6fa0"]
    panels = [
        ("recall @ IoU 0.5", [rows[0][1], rows[0][2]]),
        ("false positives / frame", [rows[1][1], rows[1][2]]),
        ("latency (ms / frame)", [rows[2][1], rows[2][2]]),
    ]
    for axis, (title, values) in zip(axes, panels):
        axis.bar(names, values, color=colors)
        axis.set_title(title, fontsize=10)
        axis.grid(True, axis="y", alpha=0.3)
        for index, value in enumerate(values):
            axis.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    figure.suptitle("Geometric baseline versus YOLO on the same 200 validation frames", fontsize=11)
    figure.tight_layout()
    png_path = OUT_DIR / "baseline_compare.png"
    figure.savefig(png_path, dpi=160)
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
