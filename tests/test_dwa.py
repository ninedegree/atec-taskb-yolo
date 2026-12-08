import math

import numpy as np
import pytest

from demo.navigation import DwaController, ObstaclePoint


class FakeRobot:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0

    def apply(self, vx, yaw_rate, dt):
        self.vx = float(vx)
        self.yaw += float(yaw_rate) * dt
        self.x += self.vx * math.cos(self.yaw) * dt
        self.y += self.vx * math.sin(self.yaw) * dt

    def observe(self, world_xy):
        dx = float(world_xy[0]) - self.x
        dy = float(world_xy[1]) - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * dx + s * dy, -s * dx + c * dy)

    def proprio(self):
        return {
            "base_quat": np.array(
                [[math.cos(self.yaw / 2.0), 0.0, 0.0, math.sin(self.yaw / 2.0)]],
                dtype=np.float64,
            ),
            "base_lin_vel": np.array([[self.vx, 0.0, 0.0]], dtype=np.float64),
        }


def test_dwa_reaches_target_without_obstacles():
    robot = FakeRobot()
    planner = DwaController()
    target = (3.0, 0.0)
    planner.set_goal(robot.observe(target), 0.0, standoff=0.47)

    for step in range(1200):
        sim_time = step * 0.02
        planner.set_goal(robot.observe(target), sim_time, standoff=0.47)
        vx, yaw, status = planner.step(
            {"proprio": robot.proprio()}, sim_time, 0.02
        )
        robot.apply(vx, yaw, 0.02)
        if status == "arrived":
            break

    assert status == "arrived"
    assert math.hypot(robot.x - target[0], robot.y - target[1]) <= 0.65


def test_dwa_accepts_obstacle_interface():
    planner = DwaController()
    point = ObstaclePoint((1.5, 0.0), radius=0.1)
    planner.set_obstacles([point])
    assert planner.obstacles == (point,)


def test_dwa_does_not_require_obstacles():
    planner = DwaController()
    assert planner.obstacles == ()


def test_dwa_avoidance_with_a_world_fixed_obstacle():
    robot = FakeRobot()
    planner = DwaController()
    target = (3.0, 0.0)
    obstacle_world = (1.5, 0.0)
    min_clearance = 99.0
    status = "running"

    for step in range(1600):
        sim_time = step * 0.02
        # Obstacle points are expressed in the current base frame, as the
        # perception contract requires.
        planner.set_obstacles(
            [ObstaclePoint(robot.observe(obstacle_world), radius=0.1)]
        )
        planner.set_goal(robot.observe(target), sim_time, standoff=0.47)
        vx, yaw, status = planner.step(
            {"proprio": robot.proprio()}, sim_time, 0.02
        )
        robot.apply(vx, yaw, 0.02)
        min_clearance = min(
            min_clearance,
            math.hypot(robot.x - obstacle_world[0], robot.y - obstacle_world[1]),
        )
        if status == "arrived":
            break

    assert status == "arrived"
    assert min_clearance > 0.4
    assert math.hypot(robot.x - target[0], robot.y - target[1]) <= 0.65
