"""Public Task B geometry used by the navigation layer.

The task publishes the bucket center and the spawn position.  Navigation uses
only those constants and sensor observations; it never reads object truth.

The navigation map frame starts at the robot spawn with the robot's initial
heading as +x.  The provided Task B spawn has identity yaw, so the public
bucket center maps to ``TARGET_CENTER - SPAWN_POSITION`` in this local frame.
If a future task resets the robot with a different heading, rotate this vector
by the initial yaw before constructing ``MissionController``.
"""

from __future__ import annotations

from taskb_student.constants import SPAWN_POSITION, TARGET_CENTER

TASK_BIN_CENTER_WORLD: tuple[float, float] = (
    float(TARGET_CENTER[0]),
    float(TARGET_CENTER[1]),
)
TASK_BIN_CENTER_MAP: tuple[float, float] = (
    float(TARGET_CENTER[0]) - float(SPAWN_POSITION[0]),
    float(TARGET_CENTER[1]) - float(SPAWN_POSITION[1]),
)

# Perception reports the bucket wall as a detection.  The task's public center
# is authoritative; a detection within this radius is classified as the bin.
TASK_BIN_DETECT_RADIUS: float = 1.5
