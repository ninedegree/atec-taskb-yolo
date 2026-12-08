"""YOLO detector backend for stage 1.

Drop-in replacement for the yellow-mask + lidar candidate source: the same
``Target`` objects come out, so the tracker, the navigation message and the
mission logic stay untouched. Depth inside each box gives the body-frame point,
and the body-frame transform is the one already used by the geometric pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from demo.perception.stage0_frames.frames import camera_points_to_base, squeeze_depth
from demo.perception.stage1_detect.detect import MAX_RANGE_M, MIN_RANGE_M, Target

CONF_THRESHOLD = 0.25
MODEL_PATH = Path(__file__).resolve().parents[3] / "weights" / "best.pt"

_MODEL = None


def reset():
    """The detector keeps no per-episode state."""
    return None


def _model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO

        _MODEL = YOLO(str(MODEL_PATH))
    return _MODEL


def detect_candidates(obs) -> list[Target]:
    image = obs.get("image") or {}
    if not {"head_rgb", "head_depth", "head_intrinsics"} <= set(image):
        return []

    rgb = _to_numpy(image["head_rgb"])[..., :3].astype(np.uint8)
    depth = squeeze_depth(image["head_depth"])
    intrinsics = _to_numpy(image["head_intrinsics"]).reshape(3, 3)

    # Ultralytics treats numpy images as OpenCV BGR; the observation is RGB.
    bgr = np.ascontiguousarray(rgb[..., ::-1])

    model = _model()
    result = model(bgr, conf=CONF_THRESHOLD, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = model.names
    targets = []
    for box, class_index, confidence in zip(
        result.boxes.xyxy.detach().cpu().numpy(),
        result.boxes.cls.detach().cpu().numpy().astype(int),
        result.boxes.conf.detach().cpu().numpy(),
    ):
        target = _target_from_box(
            box, depth, intrinsics, names.get(int(class_index), "unknown"), float(confidence)
        )
        if target is not None:
            targets.append(target)
    return targets


def _target_from_box(box, depth, intrinsics, class_name, confidence):
    height, width = depth.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in box)
    column_min = max(0, min(int(round(x1)), width - 1))
    column_max = max(column_min + 1, min(int(round(x2)), width))
    row_min = max(0, min(int(round(y1)), height - 1))
    row_max = max(row_min + 1, min(int(round(y2)), height))

    patch = depth[row_min:row_max, column_min:column_max]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        return None
    depth_z = float(np.median(valid))

    column = 0.5 * (column_min + column_max)
    row = 0.5 * (row_min + row_max)
    x_camera = (column - intrinsics[0, 2]) * depth_z / intrinsics[0, 0]
    y_camera = (row - intrinsics[1, 2]) * depth_z / intrinsics[1, 1]
    point_base = camera_points_to_base(
        np.array([[x_camera, y_camera, depth_z]], dtype=np.float64)
    )[0]

    range_m = float(np.hypot(point_base[0], point_base[1]))
    if not MIN_RANGE_M <= range_m <= MAX_RANGE_M or not np.isfinite(point_base).all():
        return None

    return Target(
        xyz_base=point_base,
        bearing_rad=float(np.arctan2(point_base[1], point_base[0])),
        range_m=range_m,
        confidence=confidence,
        source="rgbd",
        point_count=int(valid.size),
        class_name=class_name,
    )


def _to_numpy(value):
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[0]
    return array