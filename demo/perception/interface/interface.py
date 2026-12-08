"""Navigation detection message, contract v0.1.

Only detections updated on this step are included. Memorized tracks stay inside
the tracker and are not published, so navigation can keep its own map.
"""

from __future__ import annotations

import math

import numpy as np

from demo.perception.stage2_tracks.tracks import DROP_EXCLUDE_RADIUS_M
from taskb_student.constants import TARGET_CENTER

_SOURCE_NAMES = {
    "rgbd": "camera",
    "camera": "camera",
    "lidar": "lidar",
    "fused": "camera_lidar",
    "camera_lidar": "camera_lidar",
}


def build_detection_message(tracks, stamp: float, source: str | None = None) -> dict:
    """Current base-frame detections. An empty list means nothing was seen."""
    if not math.isfinite(stamp):
        raise ValueError("Detection stamp must be a finite number of seconds.")
    detections = []
    for item in tracks:
        if item.status == "memorized" or float(item.age_s) > 1e-9:
            continue
        detection = _detection(item)
        if detection is not None:
            detections.append(detection)
    detections.sort(key=lambda item: (item["range"], item["track_id"] is None, item["track_id"] or 0))
    return {
        "stamp": float(stamp),
        "frame_id": "base",
        "source": source or _frame_source(detections),
        "detections": detections,
    }


def message_from_tracker(tracker) -> dict:
    """Publish the tracker's current hits, including bin marks that have no id."""
    current = [
        item for item in tracker.tracks()
        if item.status != "memorized" and item.age_s <= 1e-9
    ]
    return build_detection_message(current + list(tracker.current_bins), tracker._time)


def _detection(item) -> dict | None:
    xy = np.asarray(item.xyz_base, dtype=np.float64).reshape(3)
    confidence = float(item.confidence)
    bearing = float(item.bearing_rad)
    distance = float(item.range_m)
    values = [xy[0], xy[1], xy[2], confidence, bearing, distance]
    if not all(math.isfinite(value) for value in values) or not 0.0 <= confidence <= 1.0:
        return None
    is_bin = _is_bin(item)
    track_id = None if is_bin or int(item.track_id) < 0 else int(item.track_id)
    payload = {
        "track_id": track_id,
        "class": "bin" if is_bin else str(getattr(item, "class_name", "unknown")),
        "xy_base": [float(xy[0]), float(xy[1])],
        "z_base": float(xy[2]),
        "confidence": confidence,
        "is_bin": is_bin,
        "range": distance,
        "bearing": bearing,
        "visible": True,
    }
    sensor = _SOURCE_NAMES.get(item.source)
    if sensor is not None:
        payload["source"] = sensor
    return payload


def _is_bin(item) -> bool:
    world = item.xyz_world
    if world is None:
        return False
    point = np.asarray(world, dtype=np.float64).reshape(3)
    if not np.isfinite(point[:2]).all():
        return False
    center = np.asarray(TARGET_CENTER, dtype=np.float64)
    return float(np.hypot(point[0] - center[0], point[1] - center[1])) <= DROP_EXCLUDE_RADIUS_M


def _frame_source(detections: list[dict]) -> str:
    sensors = {item.get("source") for item in detections}
    if "camera_lidar" in sensors or {"camera", "lidar"} <= sensors:
        return "camera_lidar"
    if sensors == {"camera"}:
        return "camera"
    if sensors == {"lidar"}:
        return "lidar"
    return "camera_lidar"
