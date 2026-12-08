"""Simple base-frame waypoint controller.

This is intentionally not a full DWA.  It converts a body-frame target into
``(vx, yaw_rate)`` while respecting the low-level contract:

  * cmd_y is always 0;
  * |vx| <= 0.4, |yaw_rate| <= 0.6;
  * commands with |component| <= 0.1 are rounded to zero.

It is useful for validating mission logic before introducing DWA.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

from .obstacles import ObstaclePoint
from .target_map import BaseTarget


class GotoController:
    """Turn-then-drive controller for an open local waypoint."""

    VX_MAX = 0.4
    VX_MIN = 0.12
    YAW_MAX = 0.6

    def __init__(
        self,
        tol: float = 0.05,
        yaw_tol: float = 0.35,
        timeout_s: float = 45.0,
    ):
        self.tol = float(tol)
        self.yaw_tol = float(yaw_tol)
        self.timeout_s = float(timeout_s)
        self.reset()

    def reset(self) -> None:
        self._goal = None
        self._goal_object = None
        self._t0 = 0.0
        self.status = "idle"
        self.last_dist = None
        self.last_yaw_err = None
        self._obstacles: tuple[ObstaclePoint, ...] = ()

    def set_obstacles(
        self, obstacles: Optional[Iterable[ObstaclePoint]]
    ) -> None:
        """Reserved input for a future local obstacle-aware planner.

        ``GotoController`` itself is a point-to-point controller and does not
        consume these samples yet.  Keeping the setter here stabilises the
        interface so switching to DWA does not change the mission layer.
        """

        self._obstacles = tuple(obstacles or ())

    @property
    def obstacles(self) -> tuple[ObstaclePoint, ...]:
        return self._obstacles

    def set_goal(self, target_base, sim_time: float, standoff: float = 0.0) -> None:
        """Set a body-frame object target and a desired standoff distance."""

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
        elif math.hypot(ox - self._goal_object[0], oy - self._goal_object[1]) > 0.3:
            self._t0 = float(sim_time)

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

        if dist <= self.tol and abs(yaw_err) <= self.yaw_tol:
            self.status = "arrived"
            return 0.0, 0.0, self.status

        if dist <= self.tol:
            self.status = "aligning"
            return 0.0, self._clip_yaw(2.0 * yaw_err), self.status

        if abs(yaw_err) > 0.5:
            self.status = "turning"
            return 0.0, self._clip_yaw(1.5 * yaw_err), self.status

        vx = min(self.VX_MAX, 1.5 * max(0.0, dist - self.tol))
        if dist < 1.5:
            vx = min(vx, 0.15)

        # We are outside the arrival tolerance here.  Never emit a sub-deadband
        # forward command; creep at VX_MIN until the next step can declare
        # arrival.
        if vx < self.VX_MIN:
            vx = self.VX_MIN

        yaw = self._clip_yaw(1.2 * yaw_err)
        if abs(yaw) < 0.1:
            yaw = 0.0

        self.status = "running"
        return vx, yaw, self.status

    @classmethod
    def _clip_yaw(cls, yaw: float) -> float:
        return max(-cls.YAW_MAX, min(cls.YAW_MAX, float(yaw)))
