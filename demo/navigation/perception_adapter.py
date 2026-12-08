"""Perception payload -> base-frame TargetObservation / ObstaclePoint adapter.

The adapter is stateless.  It validates the wire format, converts world or
polar detections into the current body frame, clamps/normalizes confidence,
deduplicates stable track IDs, and drops stale frames.

The optional ``obstacles`` field is reserved for cleaned/fused obstacle samples
for a future local planner.  Raw ``obs["lidar"]`` remains a valid direct source;
this field does not force perception to own obstacle extraction.

Tracking, coasting, confidence decay, mission status, and rebasing are owned by
``TargetMap`` and must not be duplicated here.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Optional

from .map_frame import MapFrame
from .obstacles import ObstaclePoint
from .target_map import TargetObservation


class PerceptionFormatError(ValueError):
    """Raised when a perception payload violates the agreed contract."""


class PerceptionAdapter:
    """Convert a perception payload into base-frame observations."""

    VALID_FRAMES = ("base", "world")

    def __init__(
        self,
        frame: MapFrame,
        max_age_s: float = 0.5,
        strict: bool = True,
        min_confidence: float = 0.0,
        max_detections: int = 128,
        max_obstacles: int = 512,
    ):
        if max_age_s < 0.0:
            raise ValueError("max_age_s must be non-negative.")
        if max_detections < 1:
            raise ValueError("max_detections must be at least 1.")
        if max_obstacles < 1:
            raise ValueError("max_obstacles must be at least 1.")
        self.frame = frame
        self.max_age_s = float(max_age_s)
        self.strict = bool(strict)
        self.min_confidence = float(min_confidence)
        self.max_detections = int(max_detections)
        self.max_obstacles = int(max_obstacles)

    def convert(
        self, payload: Mapping[str, Any], now: Optional[float] = None
    ) -> list[TargetObservation]:
        """Validate one payload and return base-frame observations."""

        if not isinstance(payload, Mapping):
            raise PerceptionFormatError("Perception payload must be a mapping.")

        stamp = self._required_float(
            payload, "stamp", default=None if self.strict else now
        )
        current = float(stamp if now is None else now)
        if current - stamp > self.max_age_s:
            return []

        frame_id = payload.get("frame_id")
        if frame_id is None:
            if self.strict:
                raise PerceptionFormatError("Missing frame_id.")
            frame_id = "base"
        frame_id = self._normalise_frame(frame_id)

        raw_detections = payload.get("detections", [])
        if not isinstance(raw_detections, list):
            raise PerceptionFormatError("detections must be a list.")

        observations: list[TargetObservation] = []
        for raw in raw_detections:
            obs = self._convert_detection(raw, stamp, frame_id)
            if obs is not None and obs.conf >= self.min_confidence:
                observations.append(obs)

        observations = self._deduplicate(observations)
        if len(observations) > self.max_detections:
            observations.sort(key=lambda o: o.conf, reverse=True)
            observations = observations[: self.max_detections]
        return observations

    def convert_obstacles(
        self, payload: Mapping[str, Any], now: Optional[float] = None
    ) -> list[ObstaclePoint]:
        """Convert optional cleaned obstacle samples to the body frame.

        The field is intentionally optional: raw ``obs["lidar"]`` remains a
        valid source for the navigation layer.  This method only standardises
        the future perception-provided obstacle interface.
        """

        stamp, frame_id, stale = self._envelope(payload, now)
        if stale:
            return []
        raw_obstacles = payload.get("obstacles", [])
        if not isinstance(raw_obstacles, list):
            raise PerceptionFormatError("obstacles must be a list.")

        obstacles: list[ObstaclePoint] = []
        for raw in raw_obstacles:
            obstacle = self._convert_obstacle(raw, stamp, frame_id)
            if obstacle is not None:
                obstacles.append(obstacle)
        if len(obstacles) > self.max_obstacles:
            obstacles.sort(
                key=lambda p: math.hypot(p.xy_base[0], p.xy_base[1])
            )
            obstacles = obstacles[: self.max_obstacles]
        return obstacles

    def _envelope(
        self, payload: Mapping[str, Any], now: Optional[float]
    ) -> tuple[float, str, bool]:
        if not isinstance(payload, Mapping):
            raise PerceptionFormatError("Perception payload must be a mapping.")
        stamp = self._required_float(
            payload, "stamp", default=None if self.strict else now
        )
        current = float(stamp if now is None else now)
        if current - stamp > self.max_age_s:
            return stamp, "base", True

        frame_id = payload.get("frame_id")
        if frame_id is None:
            if self.strict:
                raise PerceptionFormatError("Missing frame_id.")
            frame_id = "base"
        return stamp, self._normalise_frame(frame_id), False

    def _convert_obstacle(
        self, raw: Any, envelope_stamp: float, envelope_frame: str
    ) -> Optional[ObstaclePoint]:
        if isinstance(raw, (list, tuple)):
            # Convenience form for a cleaned point cloud: [x, y] or [x, y, z],
            # expressed in the envelope frame.  These are treated as points.
            if len(raw) not in (2, 3):
                raise PerceptionFormatError(
                    "obstacle point must be [x, y] or [x, y, z]."
                )
            xy = self._xy_pair(raw[:2], "obstacle")
            if envelope_frame == "world":
                xy = self.frame.map_to_base(xy)
            height = self._finite_float(raw[2], "obstacle z") if len(raw) == 3 else None
            return ObstaclePoint(
                xy_base=(float(xy[0]), float(xy[1])),
                height=height,
                stamp=envelope_stamp,
            )

        if not isinstance(raw, Mapping):
            raise PerceptionFormatError("Each obstacle must be a mapping or point.")

        frame_id = self._normalise_frame(raw.get("frame_id", envelope_frame))
        if raw.get("stamp") is not None:
            stamp = self._finite_float(raw["stamp"], "obstacle stamp")
        else:
            stamp = envelope_stamp

        if frame_id == "base":
            xy = self._xy_from_detection(raw, "xy_base", "base")
        else:
            xy_world = self._xy_from_detection(raw, "xy_world", "world")
            xy = self.frame.map_to_base(xy_world)

        radius = self._finite_float(raw.get("radius", 0.0), "obstacle radius")
        if radius < 0.0:
            raise PerceptionFormatError("obstacle radius must be non-negative.")
        height = raw.get("height")
        if height is not None:
            height = self._finite_float(height, "obstacle height")
        confidence = self._finite_float(
            raw.get("confidence", 1.0), "obstacle confidence"
        )
        if not 0.0 <= confidence <= 1.0:
            if self.strict:
                raise PerceptionFormatError(
                    "obstacle confidence must be in [0, 1]."
                )
            confidence = max(0.0, min(1.0, confidence))
        source = raw.get("source", "perception")
        if not isinstance(source, str):
            raise PerceptionFormatError("obstacle source must be a string.")

        return ObstaclePoint(
            xy_base=(float(xy[0]), float(xy[1])),
            radius=radius,
            height=height,
            confidence=confidence,
            source=source,
            stamp=stamp,
        )

    def _convert_detection(
        self, raw: Any, envelope_stamp: float, envelope_frame: str
    ) -> Optional[TargetObservation]:
        if not isinstance(raw, Mapping):
            raise PerceptionFormatError("Each detection must be a mapping.")

        frame_id = self._normalise_frame(raw.get("frame_id", envelope_frame))
        stamp = float(raw.get("stamp", envelope_stamp))

        cls = raw.get("class", raw.get("cls", "unknown"))
        if not isinstance(cls, str):
            raise PerceptionFormatError("class must be a string.")

        conf = self._finite_float(raw.get("confidence", raw.get("conf", 0.5)), "confidence")
        if not 0.0 <= conf <= 1.0:
            if self.strict:
                raise PerceptionFormatError("confidence must be in [0, 1].")
            conf = max(0.0, min(1.0, conf))

        is_bin = raw.get("is_bin", False)
        if not isinstance(is_bin, bool):
            if self.strict:
                raise PerceptionFormatError("is_bin must be a bool.")
            is_bin = bool(is_bin)

        source_id = raw.get("track_id")
        if source_id is not None:
            if isinstance(source_id, bool) or not isinstance(source_id, int):
                raise PerceptionFormatError("track_id must be an int or null.")
            if source_id < 0:
                raise PerceptionFormatError("track_id must be non-negative.")

        z = self._finite_float(raw.get("z_base", raw.get("z", 0.0)), "z_base")
        z_semantics = raw.get("z_semantics")
        if z_semantics is not None and z_semantics not in ("root", "top"):
            if self.strict:
                raise PerceptionFormatError("z_semantics must be 'root' or 'top'.")

        if frame_id == "base":
            xy = self._xy_from_detection(raw, "xy_base", "base")
        else:
            xy_world = self._xy_from_detection(raw, "xy_world", "world")
            xy = self.frame.map_to_base(xy_world)

        return TargetObservation(
            xy_base=(float(xy[0]), float(xy[1])),
            z=z,
            cls=cls,
            conf=conf,
            is_bin=is_bin,
            stamp=stamp,
            source_id=source_id,
        )

    def _xy_from_detection(
        self, raw: Mapping[str, Any], key: str, frame_name: str
    ) -> tuple[float, float]:
        if key in raw and raw[key] is not None:
            return self._xy_pair(raw[key], key)

        if frame_name == "base" and "range" in raw and "bearing" in raw:
            r = self._finite_float(raw["range"], "range")
            b = self._finite_float(raw["bearing"], "bearing")
            if r < 0.0:
                raise PerceptionFormatError("range must be non-negative.")
            return r * math.cos(b), r * math.sin(b)

        if self.strict:
            raise PerceptionFormatError(
                f"Missing {key} for frame_id={frame_name!r}."
            )
        return (0.0, 0.0)

    @staticmethod
    def _xy_pair(value: Any, name: str) -> tuple[float, float]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise PerceptionFormatError(f"{name} must be [x, y].")
        x = PerceptionAdapter._finite_float(value[0], f"{name}[0]")
        y = PerceptionAdapter._finite_float(value[1], f"{name}[1]")
        return x, y

    def _normalise_frame(self, value: Any) -> str:
        if not isinstance(value, str):
            raise PerceptionFormatError("frame_id must be 'base' or 'world'.")
        value = value.strip().lower()
        if value not in self.VALID_FRAMES:
            raise PerceptionFormatError("frame_id must be 'base' or 'world'.")
        return value

    @staticmethod
    def _finite_float(value: Any, name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise PerceptionFormatError(f"{name} must be numeric.") from exc
        if not math.isfinite(result):
            raise PerceptionFormatError(f"{name} must be finite.")
        return result

    def _required_float(
        self, payload: Mapping[str, Any], key: str, default: Optional[float] = None
    ) -> float:
        if key in payload:
            return self._finite_float(payload[key], key)
        if default is not None:
            return float(default)
        if self.strict:
            raise PerceptionFormatError(f"Missing {key}.")
        return 0.0

    @staticmethod
    def _deduplicate(observations: list[TargetObservation]) -> list[TargetObservation]:
        """Deduplicate stable track IDs, keeping the highest confidence."""

        by_id: dict[int, TargetObservation] = {}
        without_id: list[TargetObservation] = []
        for obs in observations:
            if obs.source_id is None:
                without_id.append(obs)
                continue
            previous = by_id.get(obs.source_id)
            if previous is None or obs.conf > previous.conf:
                by_id[obs.source_id] = obs
        return list(by_id.values()) + without_id
