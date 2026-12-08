"""Check stage-0 frames against a saved head-camera and lidar snapshot.

Numeric identities are covered by ``tests/test_frames.py`` and do not need
Isaac. This command checks a real ``sensors.npz`` produced with
``--enable_cameras``.

Standards, evaluated only on finite head depths in ``[0.3, 8]`` m:

- Depth round trip through the body frame: median pixel error <= 0.05 px
  and maximum pixel error <= 1 px.
- Lidar hits projected into the head image, after rejecting depth edges:
  at least 30 matches, median ``|z_lidar - z_image|`` <= 0.05 m,
  90th percentile <= 0.15 m, and at least 80% of matches within 0.10 m.
  Fewer than 30 matches is inconclusive, not a passing result.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from demo.perception.stage0_frames.frames import (
    camera_points_to_base,
    depth_to_camera_points,
    lidar_points_to_base,
    nominal_head_intrinsics,
    project_base_points,
    squeeze_depth,
)

ROUNDTRIP_DEPTH_MIN_M = 0.3
ROUNDTRIP_DEPTH_MAX_M = 8.0
MAX_ROUNDTRIP_MEDIAN_PX = 0.05
MAX_ROUNDTRIP_MAX_PX = 1.0

MIN_LIDAR_MATCHES = 30
MAX_LIDAR_MEDIAN_M = 0.05
MAX_LIDAR_P90_M = 0.15
LIDAR_INLIER_M = 0.10
MIN_LIDAR_INLIER_RATIO = 0.80
DEPTH_EDGE_M = 0.25


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    values: dict


def depth_roundtrip_errors(depth, intrinsics) -> np.ndarray:
    """Pixel error after camera -> body -> camera for valid depths."""
    optical, valid = depth_to_camera_points(depth, intrinsics)
    usable = valid & (optical[..., 2] >= ROUNDTRIP_DEPTH_MIN_M) & (optical[..., 2] <= ROUNDTRIP_DEPTH_MAX_M)
    if not np.any(usable):
        return np.zeros(0, dtype=np.float64)
    rows, columns = np.nonzero(usable)
    pixels_u, pixels_v, _ = project_base_points(camera_points_to_base(optical[usable]), intrinsics)
    return np.hypot(pixels_u - columns, pixels_v - rows)


def lidar_depth_errors(points, hit_mask, depth, intrinsics, lidar_offset=None) -> np.ndarray:
    """Plane-depth error of lidar hits that land on a smooth head-camera pixel."""
    base_points = lidar_points_to_base(points, hit_mask, offset=lidar_offset)
    if base_points.size == 0:
        return np.zeros(0, dtype=np.float64)
    pixels_u, pixels_v, depth_z = project_base_points(base_points, intrinsics)
    image = squeeze_depth(depth)
    height, width = image.shape
    columns = np.rint(pixels_u).astype(np.int64)
    rows = np.rint(pixels_v).astype(np.int64)
    inside = (
        np.isfinite(pixels_u)
        & np.isfinite(pixels_v)
        & np.isfinite(depth_z)
        & (depth_z >= ROUNDTRIP_DEPTH_MIN_M)
        & (depth_z <= ROUNDTRIP_DEPTH_MAX_M)
        & (columns >= 1)
        & (rows >= 1)
        & (columns < width - 1)
        & (rows < height - 1)
    )
    if not np.any(inside):
        return np.zeros(0, dtype=np.float64)
    rows = rows[inside]
    columns = columns[inside]
    predicted = depth_z[inside]
    measured = image[rows, columns]
    neighbor_jump = np.maximum.reduce(
        [
            np.abs(image[rows - 1, columns] - measured),
            np.abs(image[rows + 1, columns] - measured),
            np.abs(image[rows, columns - 1] - measured),
            np.abs(image[rows, columns + 1] - measured),
        ]
    )
    smooth = np.isfinite(measured) & (measured >= ROUNDTRIP_DEPTH_MIN_M) & (measured <= ROUNDTRIP_DEPTH_MAX_M)
    smooth &= np.isfinite(neighbor_jump) & (neighbor_jump <= DEPTH_EDGE_M)
    if not np.any(smooth):
        return np.zeros(0, dtype=np.float64)
    return np.abs(predicted[smooth] - measured[smooth])


def evaluate_snapshot(depth, intrinsics, points, hit_mask, lidar_offset=None) -> list[CheckResult]:
    pixel_errors = depth_roundtrip_errors(depth, intrinsics)
    if pixel_errors.size == 0:
        roundtrip = CheckResult(
            "depth_roundtrip",
            "INCONCLUSIVE",
            "有效深度点为 0，无法检查相机往返重投影。",
            {"count": 0},
        )
    else:
        median_px = float(np.median(pixel_errors))
        max_px = float(np.max(pixel_errors))
        passed = median_px <= MAX_ROUNDTRIP_MEDIAN_PX and max_px <= MAX_ROUNDTRIP_MAX_PX
        roundtrip = CheckResult(
            "depth_roundtrip",
            "PASS" if passed else "FAIL",
            (
                f"深度往返重投影 {pixel_errors.size} 点，中位 {median_px:.4f} px，最大 {max_px:.4f} px。"
                f"标准：中位 <= {MAX_ROUNDTRIP_MEDIAN_PX} px，最大 <= {MAX_ROUNDTRIP_MAX_PX} px。"
            ),
            {"count": int(pixel_errors.size), "median_px": median_px, "max_px": max_px},
        )

    range_errors = lidar_depth_errors(points, hit_mask, depth, intrinsics, lidar_offset)
    if range_errors.size < MIN_LIDAR_MATCHES:
        alignment = CheckResult(
            "lidar_camera",
            "INCONCLUSIVE",
            (
                f"雷达与前视平滑匹配 {range_errors.size} 点，少于 {MIN_LIDAR_MATCHES}。"
                "结果不能用来接受外参。"
            ),
            {"count": int(range_errors.size)},
        )
    else:
        median_m = float(np.median(range_errors))
        percentile_m = float(np.percentile(range_errors, 90))
        inlier_ratio = float(np.mean(range_errors <= LIDAR_INLIER_M))
        passed = (
            median_m <= MAX_LIDAR_MEDIAN_M
            and percentile_m <= MAX_LIDAR_P90_M
            and inlier_ratio >= MIN_LIDAR_INLIER_RATIO
        )
        alignment = CheckResult(
            "lidar_camera",
            "PASS" if passed else "FAIL",
            (
                f"雷达与前视匹配 {range_errors.size} 点，中位绝对误差 {median_m:.3f} m，"
                f"P90 {percentile_m:.3f} m，{LIDAR_INLIER_M:.2f} m 内占比 {inlier_ratio:.2%}。"
                f"标准：中位 <= {MAX_LIDAR_MEDIAN_M} m，P90 <= {MAX_LIDAR_P90_M} m，"
                f"占比 >= {MIN_LIDAR_INLIER_RATIO:.0%}。"
            ),
            {
                "count": int(range_errors.size),
                "median_m": median_m,
                "p90_m": percentile_m,
                "inlier_ratio": inlier_ratio,
            },
        )
    return [roundtrip, alignment]


def overall_status(results: list[CheckResult]) -> str:
    statuses = [item.status for item in results]
    if "FAIL" in statuses:
        return "FAIL"
    if "INCONCLUSIVE" in statuses:
        return "INCONCLUSIVE"
    return "PASS"


def load_snapshot(directory: Path):
    archive = np.load(directory / "sensors.npz")
    required = ("lidar_points", "lidar_hit_mask", "image_head_depth", "image_head_intrinsics")
    missing = [name for name in required if name not in archive]
    if missing:
        raise FileNotFoundError(
            f"{directory / 'sensors.npz'} 缺少 {missing}。采集时需要 --enable_cameras。"
        )
    rgb = archive["image_head_rgb"] if "image_head_rgb" in archive else None
    return {
        "points": archive["lidar_points"],
        "hit_mask": archive["lidar_hit_mask"],
        "depth": archive["image_head_depth"],
        "intrinsics": archive["image_head_intrinsics"],
        "rgb": rgb,
    }


def write_overlay(rgb, points, hit_mask, depth, intrinsics, path: Path) -> None:
    """Paint lidar projections green, amber or red by depth error."""
    image = np.squeeze(np.asarray(rgb))
    if image.ndim != 3 or image.shape[-1] < 3:
        return
    canvas = Image.fromarray(image[..., :3].astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    base_points = lidar_points_to_base(points, hit_mask)
    pixels_u, pixels_v, depth_z = project_base_points(base_points, intrinsics)
    measured_image = squeeze_depth(depth)
    height, width = measured_image.shape
    columns = np.rint(pixels_u).astype(np.int64)
    rows = np.rint(pixels_v).astype(np.int64)
    inside = (
        (depth_z >= ROUNDTRIP_DEPTH_MIN_M)
        & (depth_z <= ROUNDTRIP_DEPTH_MAX_M)
        & (columns >= 1)
        & (rows >= 1)
        & (columns < width - 1)
        & (rows < height - 1)
    )
    for u, v, predicted, column, row in zip(
        pixels_u[inside], pixels_v[inside], depth_z[inside], columns[inside], rows[inside]
    ):
        measured = measured_image[row, column]
        if not np.isfinite(measured):
            continue
        error = abs(float(predicted) - float(measured))
        if error <= MAX_LIDAR_MEDIAN_M:
            color = (40, 180, 70)
        elif error <= LIDAR_INLIER_M:
            color = (230, 180, 30)
        else:
            color = (220, 40, 40)
        draw.ellipse((float(u) - 2, float(v) - 2, float(u) + 2, float(v) + 2), fill=color)
    matrix = np.squeeze(np.asarray(intrinsics))
    center = (float(matrix[0, 2]), float(matrix[1, 2]))
    draw.line((center[0] - 8, center[1], center[0] + 8, center[1]), fill=(0, 180, 220), width=1)
    draw.line((center[0], center[1] - 8, center[0], center[1] + 8), fill=(0, 180, 220), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def intrinsics_note(intrinsics) -> str:
    measured = np.squeeze(np.asarray(intrinsics, dtype=np.float64))
    nominal = nominal_head_intrinsics()
    return (
        f"快照内参 fx={measured[0, 0]:.2f} fy={measured[1, 1]:.2f} "
        f"cx={measured[0, 2]:.2f} cy={measured[1, 2]:.2f}；"
        f"名义内参 fx={nominal[0, 0]:.2f} cx={nominal[0, 2]:.1f} cy={nominal[1, 2]:.1f}。"
    )


def run_directory(snapshot: Path, output: Path, lidar_offset=None) -> str:
    payload = load_snapshot(snapshot)
    results = evaluate_snapshot(
        payload["depth"], payload["intrinsics"], payload["points"], payload["hit_mask"], lidar_offset
    )
    status = overall_status(results)
    output.mkdir(parents=True, exist_ok=True)
    overlay = output / "head_lidar_overlay.png"
    if payload["rgb"] is not None:
        write_overlay(
            payload["rgb"], payload["points"], payload["hit_mask"], payload["depth"], payload["intrinsics"], overlay
        )
    report = {
        "status": status,
        "intrinsics": intrinsics_note(payload["intrinsics"]),
        "checks": [asdict(item) for item in results],
        "overlay": str(overlay) if payload["rgb"] is not None else None,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[frames] status={status}")
    print(f"[frames] {report['intrinsics']}")
    for item in results:
        print(f"[frames] {item.status} {item.detail}")
    if report["overlay"] is not None:
        print(f"[frames] overlay={report['overlay']}")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="用传感器快照检查阶段 0 坐标系。")
    parser.add_argument("--snapshot", type=Path, default=Path("runs/sensors"))
    parser.add_argument("--output", type=Path, default=Path("runs/perception/frame_calibration"))
    args = parser.parse_args(argv)
    if not (args.snapshot / "sensors.npz").is_file():
        print(f"[frames] status=INCONCLUSIVE 未找到 {args.snapshot / 'sensors.npz'}")
        print(
            "[frames] 先采集：bash scripts/run_taskb.sh --headless --enable_cameras "
            "--steps 40 --sensor-output runs/sensors --debug"
        )
        return 2
    status = run_directory(args.snapshot, args.output)
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
