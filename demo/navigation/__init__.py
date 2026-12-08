"""Local map-frame target tracking for Task B navigation."""

from .dwa import DwaController
from .goto import GotoController
from .map_frame import MapFrame, Pose2D, yaw_from_quat
from .mission import MissionController
from .obstacles import ObstaclePoint
from .perception_adapter import PerceptionAdapter, PerceptionFormatError
from .scan import ScanSchedule
from .target_map import BaseTarget, TargetMap, TargetObservation, TargetTrack
from .task_spec import (
    TASK_BIN_CENTER_MAP,
    TASK_BIN_CENTER_WORLD,
    TASK_BIN_DETECT_RADIUS,
)

__all__ = [
    "BaseTarget",
    "DwaController",
    "GotoController",
    "MapFrame",
    "MissionController",
    "ObstaclePoint",
    "PerceptionAdapter",
    "PerceptionFormatError",
    "Pose2D",
    "ScanSchedule",
    "TASK_BIN_CENTER_MAP",
    "TASK_BIN_CENTER_WORLD",
    "TASK_BIN_DETECT_RADIUS",
    "TargetMap",
    "TargetObservation",
    "TargetTrack",
    "yaw_from_quat",
]
