"""DWA adapter for the navigation mission layer.

The algorithm itself lives in ``third_party/dynamic_window_approach.py`` and is
reused from PythonRobotics (MIT).  This adapter translates:

  * a base-frame target + standoff into a DWA goal;
  * cleaned ``ObstaclePoint`` samples, or raw ``obs["lidar"]`` when the
    optional perception obstacle field is empty, into local obstacle points;
  * DWA ``(v, yaw_rate)`` into the low-level command contract.

It deliberately keeps the same public interface as ``GotoController`` so the
mission state machine can swap planners without changing states.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

from .obstacles import ObstaclePoint
from .target_map import BaseTarget
from .third_party.dynamic_window_approach import (
    Config,
    RobotType,
    dwa_control,
)


VX_MAX, VX_MIN, YAW_MAX = 0.4, 0.12, 0.6
PLAN_PERIOD = 0.06
OBSTACLE_RANGE = 3.0
MAX_OBSTACLE_PTS = 200
VOXEL = 0.10
LIDAR_MOUNT = np.array([0.38, 0.0, 0.23], dtype=float)


class _DwaConfig(Config):
    def __init__(self) -> None:
        super().__init__()
        self.max_speed = VX_MAX
        self.min_speed = -VX_MAX
        self.max_yaw_rate = YAW_MAX
        self.max_accel = 1.0
        self.max_delta_yaw_rate = 2.0
        self.v_resolution = 0.05
        self.yaw_rate_resolution = 0.10
        self.dt = 0.1
        self.predict_time = 1.2
        self.to_goal_cost_gain = 0.15
        self.to_goal_dist_gain = 0.25
        self.speed_cost_gain = 1.0
        self.obstacle_cost_gain = 1.0
        self.robot_radius = 0.38
        self.robot_type = RobotType.circle


class DwaController:
    """DWA local planner with the same interface as ``GotoController``."""

    def __init__(
        self,
        tol: float = 0.05,
        yaw_tol: float = 0.35,
        timeout_s: float = 45.0,
        plan_period: float = PLAN_PERIOD,
    ):
        self.tol = float(tol)
        self.yaw_tol = float(yaw_tol)
        self.timeout_s = float(timeout_s)
        self.plan_period = float(plan_period)
        self.cfg = _DwaConfig()
        self.reset()

    def reset(self) -> None:
        self._goal = None
        self._goal_object = None
        self._t0 = 0.0
        self._last_plan = -1e9
        self._v = 0.0
        self._w = 0.0
        self._last_u = (0.0, 0.0)
        self._arrived = False
        self._obstacles: tuple[ObstaclePoint, ...] = ()
        self.status = "idle"
        self.last_dist = None
        self.last_yaw_err = None
        self.n_obs = 0
        self.nearest_obs = None

    def set_obstacles(
        self, obstacles: Optional[Iterable[ObstaclePoint]]
    ) -> None:
        self._obstacles = tuple(obstacles or ())

    @property
    def obstacles(self) -> tuple[ObstaclePoint, ...]:
        return self._obstacles

    def set_goal(
        self, target_base, sim_time: float, standoff: float = 0.0
    ) -> None:
        if isinstance(target_base, BaseTarget):
            ox, oy = target_base.xy_base
        else:
            ox, oy = float(target_base[0]), float(target_base[1])
        standoff = max(0.0, float(standoff))
        d = math.hypot(ox, oy)
        if d > 1e-6:
            gx = ox - ox / d * standoff
            gy = oy - oy / d * standoff
        else:
            gx = gy = 0.0

        if self._goal_object is None:
            self._t0 = float(sim_time)
            self._arrived = False
        elif math.hypot(
            ox - self._goal_object[0], oy - self._goal_object[1]
        ) > 0.3:
            self._t0 = float(sim_time)
            self._arrived = False
        self._goal_object = (ox, oy)
        self._goal = (gx, gy)
        if self.status == "idle":
            self.status = "running"

    def step(self, obs, sim_time: float, dt: float = 0.02):
        """Return ``(vx, yaw_rate, status)``."""

        if self._goal is None:
            self.status = "idle"
            return 0.0, 0.0, self.status

        if float(sim_time) - self._t0 > self.timeout_s:
            self.status = "timeout"
            return 0.0, 0.0, self.status

        gx, gy = self._goal
        dist = math.hypot(gx, gy)
        yaw_err = math.atan2(gy, gx)
        self.last_dist = dist
        self.last_yaw_err = yaw_err

        if self._arrived:
            self.status = "arrived"
            return 0.0, 0.0, self.status
        if dist <= self.tol and abs(yaw_err) <= self.yaw_tol:
            self._arrived = True
            self.status = "arrived"
            self._v = self._w = 0.0
            return 0.0, 0.0, self.status
        if dist <= self.tol:
            self.status = "aligning"
            yaw = self._clip_yaw(2.0 * yaw_err)
            self._v, self._w = 0.0, yaw
            return 0.0, yaw, self.status
        if abs(yaw_err) > math.pi / 2.0:
            self.status = "aligning"
            yaw = math.copysign(YAW_MAX, yaw_err)
            self._v, self._w = 0.0, yaw
            return 0.0, yaw, self.status

        if float(sim_time) - self._last_plan < self.plan_period:
            self.status = "running"
            return self._last_u[0], self._last_u[1], self.status
        self._last_plan = float(sim_time)

        ob = self._obstacle_array(obs)
        dummy = ob is None or ob.shape[0] == 0
        if dummy:
            # The upstream DWA assumes a non-empty obstacle array.
            ob = np.array([[50.0, 50.0]], dtype=float)
        x = np.array([0.0, 0.0, 0.0, self._v, self._w], dtype=float)
        u, traj = dwa_control(
            x, self.cfg, np.array([gx, gy], dtype=float), ob
        )

        if not dummy and not self._traj_safe(
            traj, ob, self.cfg.robot_radius
        ):
            # All sampled trajectories collide.  Stop and turn toward the goal;
            # the next plan can try the other side.
            v_cmd = 0.0
            w_cmd = (
                math.copysign(YAW_MAX, yaw_err)
                if abs(yaw_err) > 1e-3
                else -YAW_MAX
            )
        else:
            v_cmd, w_cmd = float(u[0]), float(u[1])
            if v_cmd != 0.0 and abs(v_cmd) < VX_MIN:
                v_cmd = math.copysign(VX_MIN, v_cmd)
            v_cmd = max(-VX_MAX, min(VX_MAX, v_cmd))
            if w_cmd != 0.0 and abs(w_cmd) < 0.12:
                w_cmd = math.copysign(0.12, w_cmd)
            w_cmd = max(-YAW_MAX, min(YAW_MAX, w_cmd))

            # DWA can settle into a low-speed straight creep when a single
            # obstacle is directly ahead: all forward trajectories are still
            # collision-free for one short horizon, then it stops at the
            # safety margin.  Add a small local escape turn before that
            # happens.  This is a fallback, not a replacement for DWA.
            if (
                self.nearest_obs is not None
                and dist > self.tol + 0.3
                and abs(v_cmd) <= VX_MIN + 1e-9
            ):
                ox, oy, r = self.nearest_obs
                if r < 1.15 and ox > 0.0 and abs(oy) < 0.55:
                    side = -1.0 if oy >= 0.0 else 1.0
                    if abs(oy) < 0.05:
                        side = 1.0
                    v_cmd = 0.0
                    w_cmd = side * YAW_MAX

        self._v, self._w = v_cmd, w_cmd
        self._last_u = (v_cmd, w_cmd)
        self.status = "running"
        return v_cmd, w_cmd, self.status

    def _obstacle_array(self, obs: dict) -> Optional[np.ndarray]:
        if self._obstacles:
            pts = np.asarray(
                [p.xy_base for p in self._obstacles], dtype=float
            )
        else:
            pts = self._lidar_points(obs)
        if pts is None or len(pts) == 0:
            self.n_obs = 0
            self.nearest_obs = None
            return None

        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        valid = np.isfinite(pts).all(axis=1)
        pts = pts[valid]
        if len(pts) == 0:
            self.n_obs = 0
            return None

        r = np.hypot(pts[:, 0], pts[:, 1])
        pts = pts[(r > 0.20) & (r < OBSTACLE_RANGE)]
        # The target itself is not an obstacle; otherwise DWA cannot approach.
        if self._goal_object is not None and len(pts):
            ox, oy = self._goal_object
            pts = pts[
                np.hypot(pts[:, 0] - ox, pts[:, 1] - oy) > 0.45
            ]
        if len(pts) == 0:
            self.n_obs = 0
            return None

        keys = np.floor(pts / VOXEL).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        pts = pts[idx]
        if len(pts) > MAX_OBSTACLE_PTS:
            pts = pts[
                np.argsort(np.hypot(pts[:, 0], pts[:, 1]))[
                    :MAX_OBSTACLE_PTS
                ]
            ]
        self.n_obs = len(pts)
        rr = np.hypot(pts[:, 0], pts[:, 1])
        k = int(np.argmin(rr))
        self.nearest_obs = (
            float(pts[k, 0]),
            float(pts[k, 1]),
            float(rr[k]),
        )
        return pts

    @staticmethod
    def _lidar_points(obs: dict) -> Optional[np.ndarray]:
        lidar = obs.get("lidar")
        if not isinstance(lidar, dict):
            return None
        points = lidar.get("points")
        if points is None:
            return None
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        hit = lidar.get("hit_mask")
        if hit is not None:
            mask = np.asarray(hit, dtype=bool).reshape(-1)
            if mask.size == len(pts):
                pts = pts[mask]
        ranges = lidar.get("ranges")
        if ranges is not None:
            rr = np.asarray(ranges, dtype=float).reshape(-1)
            if rr.size == len(pts):
                pts = pts[np.isfinite(rr) & (rr < 11.9)]
        pts = pts + LIDAR_MOUNT
        # Remove floor and points outside the local planning band.
        z = pts[:, 2]
        pts = pts[(z > 0.02) & (z < 1.0)]
        # Raw LiDAR sees the robot body/legs.  Remove the central body box;
        # perception-provided obstacles should already be cleaned.
        if len(pts):
            body = (np.abs(pts[:, 0]) < 0.45) & (np.abs(pts[:, 1]) < 0.30)
            # Legs/feet lie outside the body box but still inside the walking
            # envelope.  They are not external obstacles.
            legs = (
                (np.abs(pts[:, 0]) < 0.72)
                & (np.abs(pts[:, 1]) < 0.48)
                & (pts[:, 2] < 0.60)
            )
            pts = pts[~(body | legs)]
        return pts[:, :2]

    @staticmethod
    def _traj_safe(
        trajectory: np.ndarray, ob: np.ndarray, radius: float
    ) -> bool:
        if ob is None or len(ob) == 0:
            return True
        d = np.linalg.norm(
            trajectory[:, :2][:, None, :] - ob[None, :, :], axis=2
        )
        return bool(d.min() >= radius - 1e-6)

    @staticmethod
    def _clip_yaw(yaw: float) -> float:
        return max(-YAW_MAX, min(YAW_MAX, float(yaw)))
