"""Recall versus distance for the YOLO perception backend, split by class.

Runs the detector on the validation split, bins every ground-truth box by the
depth measured inside that box, and reports two recalls per bin and class:

    detected     an IoU >= 0.5 match exists, class ignored
    classified   an IoU >= 0.5 match exists with the correct class

The gap between the two is "found but misclassified", which is different from
"missed entirely". Splitting by class separates a distance effect from a
viewpoint effect: a banana seen end-on projects into the mustard-bottle aspect
ratio range, and that happens most often at close range.

Writes runs/analysis/recall_by_range.csv, recall_by_range_class.csv and
recall_by_range.png. No simulator is needed.

Usage (from the project root):
    python scripts/analyze_range_recall.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

IMAGES = ROOT / "datasets/taskb/images/val"
LABELS = ROOT / "datasets/taskb/labels/val"
DEPTH_DIR = ROOT / "data/raw/seed13"
MODEL_PATH = ROOT / "weights/best.pt"
OUT_DIR = ROOT / "runs/analysis"

CONF = 0.25
IOU_MATCH = 0.5
BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 99.0)]
CLASS_NAMES = {0: "sugar_box", 1: "mustard_bottle", 2: "banana"}
CLASS_COLORS = {0: "#3b6fa0", 1: "#d9822b", 2: "#3f9b46"}
MIN_POINTS = 5  # do not plot a class/bin cell with fewer ground-truth boxes


def load_gt(label_path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    """Ground-truth boxes as (class, [x1, y1, x2, y2]) in pixels."""
    boxes = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        cx, cy, w, h = (float(value) for value in parts[1:])
        boxes.append(
            (
                class_id,
                np.array(
                    [
                        (cx - w / 2) * width,
                        (cy - h / 2) * height,
                        (cx + w / 2) * width,
                        (cy + h / 2) * height,
                    ],
                    dtype=np.float64,
                ),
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


def box_depth(depth: np.ndarray, box: np.ndarray) -> float | None:
    """Median plane depth inside a pixel box; None when nothing is valid."""
    height, width = depth.shape[:2]
    x1 = max(0, min(int(round(box[0])), width - 1))
    x2 = max(x1 + 1, min(int(round(box[2])), width))
    y1 = max(0, min(int(round(box[1])), height - 1))
    y2 = max(y1 + 1, min(int(round(box[3])), height))
    patch = depth[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    return float(np.median(valid)) if valid.size else None


def match(predictions: list[tuple[int, np.ndarray]], gt: list[tuple[int, np.ndarray]]):
    """Greedy IoU matching. Returns per-GT (detected, class_correct) flags."""
    result = [(False, False) for _ in gt]
    used_gt = set()
    used_pred = set()
    pairs = []
    for gt_index, (_, gt_box) in enumerate(gt):
        for pred_index, (_, pred_box) in enumerate(predictions):
            score = intersection_over_union(gt_box, pred_box)
            if score >= IOU_MATCH:
                pairs.append((score, gt_index, pred_index))
    for score, gt_index, pred_index in sorted(pairs, reverse=True):
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        gt_class = gt[gt_index][0]
        pred_class = predictions[pred_index][0]
        result[gt_index] = (True, gt_class == pred_class)
    return result


def ratio(values: list[bool]) -> float:
    return float(sum(values)) / len(values) if values else float("nan")


def main() -> int:
    if not IMAGES.is_dir():
        print(f"missing validation images: {IMAGES}")
        return 1
    model = YOLO(str(MODEL_PATH))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []  # (distance, detected, classified, class_id)
    skipped = 0
    for image_path in sorted(IMAGES.glob("*.jpg")):
        stem = image_path.stem
        depth_path = DEPTH_DIR / f"{stem}_depth.npy"
        if not depth_path.is_file():
            skipped += 1
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        height, width = image.shape[:2]
        depth = np.load(depth_path)
        gt = load_gt(LABELS / f"{stem}.txt", width, height)
        if not gt:
            continue
        result = model(np.ascontiguousarray(image[..., ::-1]), conf=CONF, verbose=False)[0]
        predictions = []
        if result.boxes is not None and len(result.boxes):
            for box, class_id in zip(
                result.boxes.xyxy.detach().cpu().numpy(),
                result.boxes.cls.detach().cpu().numpy().astype(int),
            ):
                predictions.append((int(class_id), box))
        flags = match(predictions, gt)
        for (gt_class, gt_box), (detected, classified) in zip(gt, flags):
            distance = box_depth(depth, gt_box)
            if distance is None:
                continue
            rows.append((distance, detected, classified, gt_class))

    if not rows:
        print("no labelled ground-truth boxes with valid depth")
        return 1
    print(f"frames skipped (no depth file): {skipped}")
    print(f"ground-truth boxes evaluated : {len(rows)}\n")

    # ---- per bin and class -------------------------------------------------
    stats = {}
    for low, high in BINS:
        for class_id in CLASS_NAMES:
            selected = [
                row
                for row in rows
                if low <= row[0] < high and row[3] == class_id
            ]
            stats[(low, high, class_id)] = (
                len(selected),
                ratio([row[1] for row in selected]),
                ratio([row[2] for row in selected]),
            )

    header = f"{'bin (m)':>10} {'class':<16} {'GT':>4} {'detected':>9} {'classified':>11}"
    print(header)
    print("-" * len(header))
    for low, high in BINS:
        for class_id, name in CLASS_NAMES.items():
            count, recall_det, recall_cls = stats[(low, high, class_id)]
            det_text = f"{recall_det:>8.1%}" if count else f"{'-':>9}"
            cls_text = f"{recall_cls:>10.1%}" if count else f"{'-':>11}"
            print(f"{f'[{low:g},{high:g})':>10} {name:<16} {count:>4} {det_text} {cls_text}")
        print("-" * len(header))

    overall = []
    print(f"{'bin (m)':>10} {'overall':<16} {'GT':>4} {'detected':>9} {'classified':>11}")
    for low, high in BINS:
        selected = [row for row in rows if low <= row[0] < high]
        overall.append((len(selected), ratio([row[1] for row in selected]), ratio([row[2] for row in selected])))
        count, recall_det, recall_cls = overall[-1]
        det_text = f"{recall_det:>8.1%}" if count else f"{'-':>9}"
        cls_text = f"{recall_cls:>10.1%}" if count else f"{'-':>11}"
        print(f"{f'[{low:g},{high:g})':>10} {'all':<16} {count:>4} {det_text} {cls_text}")

    csv_path = OUT_DIR / "recall_by_range_class.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin_low_m", "bin_high_m", "class", "ground_truth", "recall_detected", "recall_classified"])
        for low, high in BINS:
            for class_id, name in CLASS_NAMES.items():
                count, recall_det, recall_cls = stats[(low, high, class_id)]
                writer.writerow([low, high, name, count, f"{recall_det:.4f}", f"{recall_cls:.4f}"])

    # ---- figure ------------------------------------------------------------
    positions = np.arange(len(BINS))
    tick_labels = [
        f"[{low:g},{high:g})\n(n={overall[index][0]})" for index, (low, high) in enumerate(BINS)
    ]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for axis, metric_index, title in (
        (axes[0], 1, "detection recall (any class)"),
        (axes[1], 2, "classification recall (correct class)"),
    ):
        for class_id, name in CLASS_NAMES.items():
            xs, ys = [], []
            for index, (low, high) in enumerate(BINS):
                count, recall_det, recall_cls = stats[(low, high, class_id)]
                if count < MIN_POINTS:
                    continue
                xs.append(positions[index])
                ys.append(recall_det if metric_index == 1 else recall_cls)
            axis.plot(xs, ys, marker="o", label=name, color=CLASS_COLORS[class_id])
        axis.set_xticks(positions)
        axis.set_xticklabels(tick_labels)
        axis.set_xlabel("object distance bin (m)")
        axis.set_title(title, fontsize=10)
        axis.grid(True, alpha=0.3)
        axis.set_ylim(0.0, 1.05)
    axes[0].set_ylabel("recall @ IoU 0.5")
    axes[1].legend(fontsize=9, loc="lower left")

    figure.suptitle(f"YOLO recall versus distance and class (val, seed13, conf={CONF})", fontsize=11)
    figure.tight_layout()
    png_path = OUT_DIR / "recall_by_range.png"
    figure.savefig(png_path, dpi=160)
    print(f"\nwrote {csv_path}")
    print(f"wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
