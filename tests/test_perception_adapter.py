import math

import pytest

from demo.navigation import (
    MapFrame,
    PerceptionAdapter,
    PerceptionFormatError,
    TargetMap,
    TargetObservation,
)


def base_payload():
    return {
        "stamp": 10.0,
        "frame_id": "base",
        "detections": [
            {
                "track_id": 3,
                "class": "sugar_box",
                "xy_base": [1.2, -0.3],
                "z_base": 0.12,
                "confidence": 0.8,
                "is_bin": False,
            },
            {
                "track_id": 4,
                "class": "banana",
                "range": 1.5,
                "bearing": -0.2,
                "confidence": 0.6,
                "is_bin": False,
            },
            {
                "track_id": 100,
                "class": "bin",
                "xy_base": [3.0, 0.0],
                "z_base": 0.3,
                "confidence": 0.9,
                "is_bin": True,
            },
        ],
    }


def test_base_payload_and_polar_fallback():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame)
    observations = adapter.convert(base_payload(), now=10.1)
    assert len(observations) == 3

    sugar = observations[0]
    assert sugar.xy_base == pytest.approx((1.2, -0.3))
    assert sugar.z == pytest.approx(0.12)
    assert sugar.cls == "sugar_box"
    assert sugar.conf == pytest.approx(0.8)
    assert sugar.source_id == 3
    assert sugar.is_bin is False

    banana = observations[1]
    assert banana.xy_base == pytest.approx((1.5 * math.cos(-0.2), 1.5 * math.sin(-0.2)))
    assert banana.source_id == 4

    bucket = observations[2]
    assert bucket.is_bin is True
    assert bucket.source_id == 100


def test_world_payload_is_transformed_to_base():
    frame = MapFrame(x=1.0, y=0.0, yaw=math.pi / 2.0)
    adapter = PerceptionAdapter(frame)
    payload = {
        "stamp": 2.0,
        "frame_id": "world",
        "detections": [
            {
                "track_id": 7,
                "class": "mustard",
                "xy_world": [2.0, 0.0],
                "confidence": 0.7,
                "is_bin": False,
                "pose_used": [1.0, 0.0, math.pi / 2.0],
            }
        ],
    }
    observations = adapter.convert(payload, now=2.1)
    assert len(observations) == 1
    assert observations[0].xy_base == pytest.approx((0.0, -1.0))


def test_stale_payload_is_dropped():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame, max_age_s=0.5)
    assert adapter.convert(base_payload(), now=10.5) != []
    assert adapter.convert(base_payload(), now=10.6) == []


def test_duplicate_track_id_keeps_highest_confidence():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame)
    payload = {
        "stamp": 1.0,
        "frame_id": "base",
        "detections": [
            {
                "track_id": 5,
                "class": "sugar_box",
                "xy_base": [1.0, 0.0],
                "confidence": 0.4,
                "is_bin": False,
            },
            {
                "track_id": 5,
                "class": "sugar_box",
                "xy_base": [1.02, 0.0],
                "confidence": 0.9,
                "is_bin": False,
            },
        ],
    }
    observations = adapter.convert(payload, now=1.0)
    assert len(observations) == 1
    assert observations[0].conf == pytest.approx(0.9)
    assert observations[0].xy_base == pytest.approx((1.02, 0.0))


def test_invalid_payloads_raise():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame)

    with pytest.raises(PerceptionFormatError):
        adapter.convert({"frame_id": "base", "detections": []}, now=1.0)

    with pytest.raises(PerceptionFormatError):
        adapter.convert({"stamp": 1.0, "detections": []}, now=1.0)

    with pytest.raises(PerceptionFormatError):
        adapter.convert(
            {
                "stamp": 1.0,
                "frame_id": "base",
                "detections": [
                    {
                        "xy_base": [1.0, 0.0],
                        "confidence": 1.5,
                        "is_bin": False,
                    }
                ],
            },
            now=1.0,
        )

    with pytest.raises(PerceptionFormatError):
        adapter.convert(
            {
                "stamp": 1.0,
                "frame_id": "base",
                "detections": [
                    {
                        "xy_base": [float("nan"), 0.0],
                        "confidence": 0.5,
                        "is_bin": False,
                    }
                ],
            },
            now=1.0,
        )

    with pytest.raises(PerceptionFormatError):
        adapter.convert(
            {
                "stamp": 1.0,
                "frame_id": "world",
                "detections": [
                    {"xy_base": [1.0, 0.0], "confidence": 0.5, "is_bin": False}
                ],
            },
            now=1.0,
        )


def test_non_strict_mode_defaults_and_clamps():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame, strict=False)
    payload = {
        "stamp": 1.0,
        "detections": [
            {
                "xy_base": [1.0, 0.0],
                "confidence": 1.2,
                "is_bin": False,
            }
        ],
    }
    observations = adapter.convert(payload, now=1.0)
    assert len(observations) == 1
    assert observations[0].conf == pytest.approx(1.0)


def test_max_detections_keeps_highest_confidence():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame, max_detections=2)
    payload = {
        "stamp": 1.0,
        "frame_id": "base",
        "detections": [
            {"xy_base": [1.0, 0.0], "confidence": 0.2, "is_bin": False},
            {"xy_base": [2.0, 0.0], "confidence": 0.9, "is_bin": False},
            {"xy_base": [3.0, 0.0], "confidence": 0.5, "is_bin": False},
        ],
    }
    observations = adapter.convert(payload, now=1.0)
    assert len(observations) == 2
    assert [o.xy_base[0] for o in observations] == pytest.approx([2.0, 3.0])


def test_source_id_is_used_for_track_association():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, gate=0.7)
    targets.update(
        [
            TargetObservation((1.0, 0.0), conf=0.9, stamp=0.0, source_id=10),
            TargetObservation((3.0, 0.0), conf=0.9, stamp=0.0, source_id=11),
        ],
        0.0,
        frame,
    )
    # This observation is outside the position gate, but its stable ID says it
    # is the first object.  It must update that track, not create a duplicate.
    targets.update(
        [TargetObservation((2.0, 0.0), conf=0.9, stamp=1.0, source_id=10)],
        1.0,
        frame,
    )
    tracks = {t.obj_id: t for t in targets.tracks}
    assert len(tracks) == 2
    assert tracks[0].source_id == 10
    assert tracks[0].x == pytest.approx(2.0)
    assert tracks[1].x == pytest.approx(3.0)


def test_obstacles_are_optional_and_parsed_in_base_frame():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame)
    payload = {
        "stamp": 1.0,
        "frame_id": "base",
        "obstacles": [
            {
                "xy_base": [1.0, 2.0],
                "radius": 0.15,
                "height": 0.3,
                "confidence": 0.75,
                "source": "lidar",
            },
            [3.0, 4.0, 0.2],
        ],
    }

    obstacles = adapter.convert_obstacles(payload, now=1.1)
    assert len(obstacles) == 2
    assert obstacles[0].xy_base == pytest.approx((1.0, 2.0))
    assert obstacles[0].radius == pytest.approx(0.15)
    assert obstacles[0].height == pytest.approx(0.3)
    assert obstacles[0].confidence == pytest.approx(0.75)
    assert obstacles[0].source == "lidar"
    assert obstacles[1].xy_base == pytest.approx((3.0, 4.0))
    assert obstacles[1].height == pytest.approx(0.2)


def test_obstacle_world_points_are_transformed_to_base():
    frame = MapFrame(x=1.0, y=0.0, yaw=math.pi / 2.0)
    adapter = PerceptionAdapter(frame)
    payload = {
        "stamp": 2.0,
        "frame_id": "world",
        "obstacles": [
            {"xy_world": [2.0, 0.0], "radius": 0.2},
            [2.0, 0.0],
        ],
    }

    obstacles = adapter.convert_obstacles(payload, now=2.1)
    assert len(obstacles) == 2
    assert obstacles[0].xy_base == pytest.approx((0.0, -1.0))
    assert obstacles[1].xy_base == pytest.approx((0.0, -1.0))


def test_stale_and_missing_obstacles_are_empty():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame, max_age_s=0.5)
    payload = {"stamp": 1.0, "frame_id": "base", "detections": []}

    assert adapter.convert_obstacles(payload, now=1.0) == []
    assert adapter.convert_obstacles(payload, now=1.6) == []


def test_invalid_obstacle_radius_raises():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame)
    payload = {
        "stamp": 1.0,
        "frame_id": "base",
        "obstacles": [{"xy_base": [1.0, 0.0], "radius": -0.1}],
    }

    with pytest.raises(PerceptionFormatError):
        adapter.convert_obstacles(payload, now=1.0)


def test_max_obstacles_keeps_nearest_points():
    frame = MapFrame()
    adapter = PerceptionAdapter(frame, max_obstacles=2)
    payload = {
        "stamp": 1.0,
        "frame_id": "base",
        "obstacles": [
            {"xy_base": [3.0, 0.0]},
            {"xy_base": [1.0, 0.0]},
            {"xy_base": [2.0, 0.0]},
        ],
    }

    obstacles = adapter.convert_obstacles(payload, now=1.0)
    assert [p.xy_base[0] for p in obstacles] == pytest.approx([1.0, 2.0])
