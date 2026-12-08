"""Local map frame and base <-> map transforms.

The map frame is initialized at the robot's start pose:

    map origin = robot start position
    map +x      = robot start heading

It is a local, relative frame.  No global position or bucket ground truth is
assumed.  Static targets are stored in this frame; they are projected into the
current body frame for control.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Pose2D:
    """Planar robot pose in the local map frame."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def _as_vector(value, size: int, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (1, size):
        arr = arr[0]
    arr = arr.reshape(-1)
    if arr.size != size:
        raise ValueError(f"{name} must contain {size} values; got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains a non-finite value.")
    return arr


def yaw_from_quat(quat) -> float:
    """Return yaw from a (w, x, y, z) quaternion, accepting (1, 4)."""

    q = _as_vector(quat, 4, "base_quat")
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError("Invalid zero-norm base_quat.")
    w, x, y, z = q / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class MapFrame:
    """Dead-reckoned robot pose in a local map frame."""

    def __init__(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.set_pose(x, y, yaw)

    @property
    def pose(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.yaw)

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        self.set_pose(x, y, yaw)

    def set_pose(self, x: float, y: float, yaw: float) -> None:
        values = np.asarray([x, y, yaw], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("MapFrame pose must be finite.")
        self.x = float(x)
        self.y = float(y)
        self.yaw = float(yaw)

    def update(self, proprio: dict, dt: float) -> Pose2D:
        """Integrate one control step using base-frame linear velocity.

        ``base_quat`` is used as an absolute heading measurement.  Yaw is not
        integrated from ``base_ang_vel``, which keeps heading drift bounded.
        """

        dt = float(dt)
        if dt <= 0.0:
            return self.pose

        yaw = yaw_from_quat(proprio["base_quat"])
        v = _as_vector(proprio["base_lin_vel"], 3, "base_lin_vel")
        c, s = math.cos(yaw), math.sin(yaw)

        # Body-frame velocity -> map-frame displacement.
        self.x += (c * v[0] - s * v[1]) * dt
        self.y += (s * v[0] + c * v[1]) * dt
        self.yaw = yaw
        return self.pose

    def base_to_map(self, xy_base) -> tuple[float, float]:
        x, y = float(xy_base[0]), float(xy_base[1])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (
            self.x + c * x - s * y,
            self.y + s * x + c * y,
        )

    def map_to_base(self, xy_map) -> tuple[float, float]:
        dx = float(xy_map[0]) - self.x
        dy = float(xy_map[1]) - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (
            c * dx + s * dy,
            -s * dx + c * dy,
        )

    def __repr__(self) -> str:
        return f"MapFrame(x={self.x:.3f}, y={self.y:.3f}, yaw={self.yaw:.3f})"
