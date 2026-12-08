"""Stage 1: one object coordinate while the robot is standing still.

Forward objects come from the head RGB-D camera. Yellow pixels separate the
objects and the bin from the gray floor; cluster extent then drops the bin,
which is about two meters wide. Lidar supplies a direction when the object is
outside the camera. The returned point is in the body frame.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from demo.perception.stage0_frames.frames import (
    LIDAR_OFFSET_BASE,
    camera_points_to_base,
    depth_to_camera_points,
    project_base_points,
)
# "color" keeps the geometric detector; "yolo" swaps in the learned one.
PERCEPTION_BACKEND = os.getenv("TASKB_PERCEPTION", "color")
CLUSTER_EPS_M = 0.15
MATCH_DISTANCE_M = 0.35
MIN_RANGE_M = 0.5
MAX_RANGE_M = 8.0
LIDAR_RANGE_MIN_M = 0.4
LIDAR_RANGE_MAX_M = 8.0
MIN_ABOVE_GROUND_M = 0.03
MAX_ABOVE_GROUND_M = 0.35
MAX_HORIZONTAL_EXTENT_M = 0.45
MIN_HEIGHT_M = 0.02
MAX_HEIGHT_M = 0.40
RGBD_MIN_POINTS = 40
LIDAR_MIN_POINTS = 2
# The walking controller can command up to 0.4 m/s and 0.6 rad/s.  The old
# 0.15 / 0.40 gate suppressed almost every detection during an approach.
# Keep a small margin above the full command envelope; tilt remains the
# independent fall/instability guard.
STABLE_LIN_VEL_M_S = 0.45
STABLE_ANG_VEL_RAD_S = 0.70
STABLE_COS_TILT = math.cos(math.radians(12.0))
HUE_MIN = 0.06
HUE_MAX = 0.25
SATURATION_MIN = 0.35
VALUE_MIN = 0.35
BODY_MIN = np.array([-0.55, -0.32, -0.25], dtype=np.float64)
BODY_MAX = np.array([0.75, 0.32, 0.50], dtype=np.float64)

# Snapshot acceptance: the point must land on the yellow object, nearer than the bin.
SNAPSHOT_RANGE_MAX_M = 5.0
SNAPSHOT_WINDOW_PX = 20
SNAPSHOT_MIN_YELLOW_PIXELS = 10


@dataclass
class Target:
    xyz_base: np.ndarray
    bearing_rad: float
    range_m: float
    confidence: float
    source: str
    point_count: int
    track_id: int = -1
    status: str = "candidate"
    age_s: float = 0.0
    seen_count: int = 1
    xyz_world: np.ndarray | None = None
    class_name: str = "unknown"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["xyz_base"] = [float(value) for value in self.xyz_base]
        if self.xyz_world is not None:
            payload["xyz_world"] = [float(value) for value in self.xyz_world]
        return payload


class SingleTargetDetector:
    """Return the nearest object when the base is stable enough to detect."""

    def reset(self):
        return None

    def update(self, obs) -> Target | None:
        candidates = detect_candidates(obs)
        if not candidates:
            return None
        return min(candidates, key=lambda item: item.range_m)


def detect_candidates(obs) -> list[Target]:
    """All object candidates in the body frame while the base is stable enough."""
    if PERCEPTION_BACKEND == "yolo":
        from demo.perception.stage1_detect import yolo

        return yolo.detect_candidates(obs)
    if not is_stable(obs["proprio"]):
        return []
    lidar = obs.get("lidar") or {}
    image = obs.get("image") or {}
    lidar_clusters = lidar_clusters_from_obs(lidar.get("points"), lidar.get("hit_mask"))
    rgbd_clusters = []
    if _image_ready(image):
        rgbd_clusters = rgbd_clusters_from_obs(image["head_rgb"], image["head_depth"], image["head_intrinsics"])
    candidates = fuse_clusters(lidar_clusters, rgbd_clusters)
    if not _image_ready(image):
        return candidates
    refined = []
    for candidate in candidates:
        if candidate.source == "rgbd":
            refined.append(candidate)
        else:
            refined.append(refine_with_nearby_yellow(
                candidate, image["head_rgb"], image["head_depth"], image["head_intrinsics"],
            ))
    return refined


def is_stable(proprio) -> bool:
    linear = _vector(proprio["base_lin_vel"], 3)
    angular = _vector(proprio["base_ang_vel"], 3)
    gravity = _vector(proprio["projected_gravity"], 3)
    return (
        float(np.linalg.norm(linear[:2])) <= STABLE_LIN_VEL_M_S
        and float(np.linalg.norm(angular)) <= STABLE_ANG_VEL_RAD_S
        and float(-gravity[2]) >= STABLE_COS_TILT
    )


def lidar_clusters_from_obs(points, hit_mask) -> list[np.ndarray]:
    if points is None or hit_mask is None:
        return []
    elevated = elevated_lidar_points(points, hit_mask)
    elevated = _without_body(_in_horizontal_range(elevated))
    return _keep_clusters(elevated, LIDAR_MIN_POINTS)


def rgbd_clusters_from_obs(rgb, depth, intrinsics) -> list[np.ndarray]:
    optical, valid = depth_to_camera_points(depth, intrinsics)
    color = yellow_mask(rgb)
    if color.shape != valid.shape:
        raise ValueError(f"RGB mask shape {color.shape} does not match depth shape {valid.shape}.")
    chosen = valid & color
    if not np.any(chosen):
        return []
    points = camera_points_to_base(optical[chosen])
    points = _without_body(_in_horizontal_range(points))
    return _keep_clusters(points, RGBD_MIN_POINTS)


def fuse_clusters(lidar_clusters: list[np.ndarray], rgbd_clusters: list[np.ndarray]) -> list[Target]:
    matched_rgbd = set()
    targets = []
    for cluster in lidar_clusters:
        partner = _nearest_cluster(cluster, rgbd_clusters, matched_rgbd, MATCH_DISTANCE_M)
        if partner is None:
            targets.append(_make_target(cluster, "lidar", 0.45))
            continue
        matched_rgbd.add(partner)
        targets.append(_make_target(rgbd_clusters[partner], "fused", 0.85))
    for index, cluster in enumerate(rgbd_clusters):
        if index not in matched_rgbd:
            targets.append(_make_target(cluster, "rgbd", 0.70))
    return targets


def choose_target(lidar_clusters: list[np.ndarray], rgbd_clusters: list[np.ndarray]) -> Target | None:
    targets = fuse_clusters(lidar_clusters, rgbd_clusters)
    if not targets:
        return None
    return min(targets, key=lambda item: item.range_m)


def yellow_mask(rgb) -> np.ndarray:
    image = np.asarray(rgb)
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    if image.ndim == 4:
        image = image[0]
    image = image[..., :3]
    red, green, blue = _unit_channels(image)
    peak = np.maximum(np.maximum(red, green), blue)
    floor = np.minimum(np.minimum(red, green), blue)
    delta = peak - floor
    saturation = np.divide(delta, peak, out=np.zeros(delta.shape, dtype=np.float64), where=peak > 1e-6)
    hue = np.zeros(delta.shape, dtype=np.float64)
    usable = delta > 1e-6
    hue = np.where(usable & (peak == red), (green - blue) / np.maximum(delta, 1e-8), hue)
    hue = np.where(usable & (peak == green), 2.0 + (blue - red) / np.maximum(delta, 1e-8), hue)
    hue = np.where(usable & (peak == blue), 4.0 + (red - green) / np.maximum(delta, 1e-8), hue)
    hue = np.mod(hue / 6.0, 1.0)
    return (saturation >= SATURATION_MIN) & (peak >= VALUE_MIN) & (hue >= HUE_MIN) & (hue <= HUE_MAX)


def elevated_lidar_points(points, hit_mask) -> np.ndarray:
    organized = _organized_scan(points, hit_mask)
    if organized is None:
        cloud = _masked_lidar_points(points, hit_mask)
        if len(cloud) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        ranges = np.linalg.norm(cloud, axis=1)
        kept = cloud[(ranges >= LIDAR_RANGE_MIN_M) & (ranges <= LIDAR_RANGE_MAX_M)]
        return _above_grid_ground(kept + LIDAR_OFFSET_BASE)
    scan, mask = organized
    ranges = np.linalg.norm(scan, axis=-1)
    base = scan + LIDAR_OFFSET_BASE
    selected = []
    for azimuth in range(scan.shape[0]):
        hits = np.flatnonzero(mask[azimuth] & np.isfinite(ranges[azimuth]))
        if hits.size == 0:
            continue
        beam_range = ranges[azimuth, hits]
        keep_range = (beam_range >= LIDAR_RANGE_MIN_M) & (beam_range <= LIDAR_RANGE_MAX_M)
        if not np.any(keep_range):
            continue
        hits = hits[keep_range]
        heights = base[azimuth, hits, 2]
        ground = float(heights.min())
        keep_height = (heights >= ground + MIN_ABOVE_GROUND_M) & (heights <= ground + MAX_ABOVE_GROUND_M)
        if np.any(keep_height):
            selected.append(base[azimuth, hits][keep_height])
    if not selected:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(selected, axis=0)


def refine_with_nearby_yellow(target: Target, rgb, depth, intrinsics, radius_m: float = 0.30) -> Target:
    """Replace a lidar centroid with the nearby yellow camera points when the object is in view."""
    optical, valid = depth_to_camera_points(depth, intrinsics)
    chosen = valid & yellow_mask(rgb)
    if not np.any(chosen):
        return target
    points = camera_points_to_base(optical[chosen])
    distance = np.linalg.norm(points[:, :2] - target.xyz_base[:2], axis=1)
    nearby = points[distance <= radius_m]
    if len(nearby) < SNAPSHOT_MIN_YELLOW_PIXELS:
        return target
    refined = np.median(nearby, axis=0)
    return Target(
        xyz_base=refined.astype(np.float64),
        bearing_rad=float(math.atan2(refined[1], refined[0])),
        range_m=float(np.hypot(refined[0], refined[1])),
        confidence=max(target.confidence, 0.75),
        source="fused",
        point_count=int(len(nearby)),
    )


def _image_ready(image) -> bool:
    return "head_rgb" in image and "head_depth" in image and "head_intrinsics" in image


def projection_is_on_yellow(target: Target, rgb, intrinsics, window: int = SNAPSHOT_WINDOW_PX) -> int:
    """Count yellow pixels around the projected target. Zero means the point missed the object."""
    pixels_u, pixels_v, depth_z = project_base_points(np.asarray(target.xyz_base, dtype=np.float64).reshape(1, 3), intrinsics)
    if not np.isfinite(pixels_u[0] + pixels_v[0] + depth_z[0]) or depth_z[0] <= 0.0:
        return 0
    image = np.asarray(rgb)
    if image.ndim == 4:
        image = image[0]
    height, width = image.shape[:2]
    column = int(round(float(pixels_u[0])))
    row = int(round(float(pixels_v[0])))
    if not (0 <= column < width and 0 <= row < height):
        return 0
    row0, row1 = max(0, row - window), min(height, row + window + 1)
    column0, column1 = max(0, column - window), min(width, column + window + 1)
    return int(yellow_mask(image[row0:row1, column0:column1]).sum())


def assess_snapshot(directory: Path) -> tuple[str, str, Target | None]:
    archive = np.load(directory / "sensors.npz")
    obs = observation_from_snapshot(archive)
    target = SingleTargetDetector().update(obs)
    if target is None:
        return "FAIL", "停稳观测下没有检出目标。", None
    yellow_pixels = projection_is_on_yellow(target, obs["image"]["head_rgb"], obs["image"]["head_intrinsics"])
    passed = (
        target.source in ("rgbd", "fused")
        and MIN_RANGE_M <= target.range_m <= SNAPSHOT_RANGE_MAX_M
        and target.point_count >= SNAPSHOT_MIN_YELLOW_PIXELS
        and yellow_pixels >= SNAPSHOT_MIN_YELLOW_PIXELS
    )
    detail = (
        f"source={target.source} range={target.range_m:.2f} m "
        f"xyz=({target.xyz_base[0]:.2f}, {target.xyz_base[1]:.2f}, {target.xyz_base[2]:.2f}) "
        f"points={target.point_count} yellow_window={yellow_pixels}。"
        f"标准：来自前视或融合，距离 {MIN_RANGE_M:.1f}–{SNAPSHOT_RANGE_MAX_M:.1f} m，"
        f"投影窗口内黄色像素 >= {SNAPSHOT_MIN_YELLOW_PIXELS}。"
    )
    return ("PASS" if passed else "FAIL"), detail, target


def observation_from_snapshot(archive) -> dict:
    return {
        "proprio": {
            "base_lin_vel": np.zeros((1, 3), dtype=np.float64),
            "base_ang_vel": np.zeros((1, 3), dtype=np.float64),
            "projected_gravity": np.array([[0.0, 0.0, -1.0]], dtype=np.float64),
            "base_quat": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        },
        "lidar": {
            "points": archive["lidar_points"],
            "hit_mask": archive["lidar_hit_mask"],
        },
        "image": {
            "head_rgb": archive["image_head_rgb"],
            "head_depth": archive["image_head_depth"],
            "head_intrinsics": archive["image_head_intrinsics"],
        },
    }


def write_overlay(rgb, target: Target, intrinsics, path: Path):
    image = np.asarray(rgb)
    if image.ndim == 4:
        image = image[0]
    canvas = Image.fromarray(image[..., :3].astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    pixels_u, pixels_v, _ = project_base_points(np.asarray(target.xyz_base, dtype=np.float64).reshape(1, 3), intrinsics)
    center = (float(pixels_u[0]), float(pixels_v[0]))
    radius = 14
    draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline=(220, 30, 30), width=2)
    draw.line((center[0] - 8, center[1], center[0] + 8, center[1]), fill=(220, 30, 30), width=2)
    draw.line((center[0], center[1] - 8, center[0], center[1] + 8), fill=(220, 30, 30), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _make_target(points: np.ndarray, source: str, confidence: float) -> Target:
    centroid = points.mean(axis=0)
    horizontal = float(np.hypot(centroid[0], centroid[1]))
    if source == "rgbd" and len(points) >= 200:
        confidence = min(0.9, confidence + 0.1)
    return Target(
        xyz_base=centroid.astype(np.float64),
        bearing_rad=float(math.atan2(centroid[1], centroid[0])),
        range_m=horizontal,
        confidence=float(confidence),
        source=source,
        point_count=int(len(points)),
    )


def _nearest_cluster(source: np.ndarray, others: list[np.ndarray], used: set[int], gate: float) -> int | None:
    origin = source.mean(axis=0)[:2]
    best_index = None
    best_distance = gate
    for index, cluster in enumerate(others):
        if index in used:
            continue
        distance = float(np.linalg.norm(cluster.mean(axis=0)[:2] - origin))
        if distance <= best_distance:
            best_index = index
            best_distance = distance
    return best_index


def _keep_clusters(points: np.ndarray, min_points: int) -> list[np.ndarray]:
    return [cluster for cluster in connected_clusters(points, CLUSTER_EPS_M) if _extent_ok(cluster, min_points)]


def _extent_ok(points: np.ndarray, min_points: int) -> bool:
    if len(points) < min_points:
        return False
    span = points.max(axis=0) - points.min(axis=0)
    horizontal = float(span[:2].max())
    height = float(span[2])
    return horizontal <= MAX_HORIZONTAL_EXTENT_M and MIN_HEIGHT_M <= height <= MAX_HEIGHT_M


def connected_clusters(points: np.ndarray, eps: float) -> list[np.ndarray]:
    if len(points) == 0:
        return []
    keys = np.floor(points / eps).astype(np.int64)
    voxels, inverse = np.unique(keys, axis=0, return_inverse=True)
    parent = np.arange(len(voxels))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    lookup = {tuple(int(value) for value in voxel): index for index, voxel in enumerate(voxels)}
    for index, voxel in enumerate(voxels):
        base_x, base_y, base_z = (int(value) for value in voxel)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    other = lookup.get((base_x + dx, base_y + dy, base_z + dz))
                    if other is None:
                        continue
                    left, right = find(index), find(other)
                    if left != right:
                        parent[right] = left
    labels = np.fromiter((find(int(index)) for index in inverse), dtype=np.int64, count=len(inverse))
    return [points[labels == label] for label in np.unique(labels)]


def _in_horizontal_range(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3)
    distance = np.linalg.norm(points[:, :2], axis=1)
    return points[(distance >= MIN_RANGE_M) & (distance <= MAX_RANGE_M)]


def _without_body(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3)
    inside = np.all((points >= BODY_MIN) & (points <= BODY_MAX), axis=1)
    return points[~inside]


def _above_grid_ground(points: np.ndarray, cell: float = 0.4) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    ground = {}
    for key, height in zip(map(tuple, keys.tolist()), points[:, 2]):
        current = ground.get(key)
        ground[key] = height if current is None else min(current, height)
    keep = []
    for point, key in zip(points, map(tuple, keys.tolist())):
        clearance = point[2] - ground[key]
        if MIN_ABOVE_GROUND_M <= clearance <= MAX_ABOVE_GROUND_M:
            keep.append(point)
    if not keep:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(keep, dtype=np.float64)


def _organized_scan(points, hit_mask):
    scan = np.asarray(points)
    mask = np.asarray(hit_mask).astype(bool)
    if scan.ndim == 4 and scan.shape[0] == 1:
        scan = scan[0]
        mask = mask[0]
    if scan.shape == (360, 16, 3) and mask.shape == (360, 16):
        return scan.astype(np.float64, copy=False), mask
    return None


def _masked_lidar_points(points, hit_mask) -> np.ndarray:
    cloud = np.asarray(points, dtype=np.float64)
    mask = np.asarray(hit_mask, dtype=bool).reshape(-1)
    rows = cloud.reshape(-1, 3)
    if mask.shape[0] != rows.shape[0]:
        raise ValueError("Lidar hit mask does not match the point cloud.")
    rows = rows[mask]
    finite = np.isfinite(rows).all(axis=1)
    return rows[finite]


def _unit_channels(image: np.ndarray):
    values = image.astype(np.float64, copy=False)
    if float(np.nanmax(values)) > 1.5:
        values = values / 255.0
    return values[..., 0], values[..., 1], values[..., 2]


def _vector(value, size: int) -> np.ndarray:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array, dtype=np.float64)
    if array.shape == (1, size):
        array = array[0]
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite {size}-vector, got shape {array.shape}.")
    return array


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="在一帧停稳快照上检查单目标检测。")
    parser.add_argument("--snapshot", type=Path, default=Path("runs/sensors"))
    parser.add_argument("--output", type=Path, default=Path("runs/perception/single_target"))
    args = parser.parse_args(argv)
    if not (args.snapshot / "sensors.npz").is_file():
        print(f"[detect] status=INCONCLUSIVE 未找到 {args.snapshot / 'sensors.npz'}")
        return 2
    status, detail, target = assess_snapshot(args.snapshot)
    args.output.mkdir(parents=True, exist_ok=True)
    if target is not None:
        archive = np.load(args.snapshot / "sensors.npz")
        write_overlay(archive["image_head_rgb"], target, archive["image_head_intrinsics"], args.output / "target_overlay.png")
        (args.output / "target.json").write_text(json.dumps(target.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"[detect] overlay={args.output / 'target_overlay.png'}")
    print(f"[detect] status={status} {detail}")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
