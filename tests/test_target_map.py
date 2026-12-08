import math

import numpy as np
import pytest

from demo.navigation import MapFrame, TargetMap, TargetObservation


def proprio(vx=0.0, vy=0.0, yaw=0.0):
    return {
        "base_quat": np.array(
            [[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]],
            dtype=np.float64,
        ),
        "base_lin_vel": np.array([[vx, vy, 0.0]], dtype=np.float64),
    }


def observation(
    x,
    y,
    conf=0.9,
    stamp=0.0,
    is_bin=False,
    cls="unknown",
    z=0.0,
    source_id=None,
):
    return TargetObservation(
        xy_base=(x, y),
        z=z,
        cls=cls,
        conf=conf,
        is_bin=is_bin,
        stamp=stamp,
        source_id=source_id,
    )


def test_base_map_round_trip_and_translation():
    frame = MapFrame()
    assert frame.base_to_map((2.0, 0.0)) == pytest.approx((2.0, 0.0))

    frame.update(proprio(vx=1.0), dt=1.0)
    assert frame.pose.x == pytest.approx(1.0)
    assert frame.pose.y == pytest.approx(0.0)
    assert frame.map_to_base((2.0, 0.0)) == pytest.approx((1.0, 0.0))
    assert frame.base_to_map((1.0, 0.0)) == pytest.approx((2.0, 0.0))


def test_rotation_projection():
    frame = MapFrame(x=1.0, y=0.0, yaw=math.pi / 2.0)
    # Target is 1 m east of the robot in map frame; robot faces +y.
    assert frame.map_to_base((2.0, 0.0)) == pytest.approx((0.0, -1.0))
    assert frame.base_to_map((0.0, -1.0)) == pytest.approx((2.0, 0.0))


def test_observation_is_stored_in_map_frame():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    projected = targets.project(frame, 0.0)
    assert len(projected) == 1
    assert projected[0].xy_base == pytest.approx((2.0, 0.0))
    assert projected[0].conf == pytest.approx(0.9)
    assert projected[0].is_bin is False


def test_projection_uses_updated_robot_pose():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    frame.update(proprio(vx=1.0), dt=1.0)
    projected = targets.project(frame, 1.0)
    assert len(projected) == 1
    assert projected[0].xy_base == pytest.approx((1.0, 0.0))
    assert projected[0].conf == pytest.approx(0.81)


def test_confidence_decays_to_zero_at_ten_seconds():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, decay_s=10.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    at_five = targets.project(frame, 5.0)
    assert len(at_five) == 1
    assert at_five[0].conf == pytest.approx(0.45)

    # Linear decay reaches zero at 10 s; projection is no longer usable.
    assert targets.project(frame, 10.0) == []
    assert len(targets) == 1  # retained for possible reacquisition


def test_reobservation_restores_confidence():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, decay_s=10.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)
    assert targets.project(frame, 10.0) == []

    targets.update([observation(2.0, 0.0, conf=0.8, stamp=10.0)], 10.0, frame)
    projected = targets.project(frame, 10.0)
    assert len(projected) == 1
    assert projected[0].conf == pytest.approx(0.8)


def test_out_of_gate_observation_creates_separate_track():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, gate=0.7)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    # 2 m away is outside the 0.7 m gate.  First hit is not yet confirmed.
    targets.update([observation(4.0, 0.0, conf=0.6, stamp=1.0)], 1.0, frame)
    assert len(targets) == 2
    assert len(targets.project(frame, 1.0)) == 1

    # Second hit confirms the new track.
    targets.update([observation(4.0, 0.0, conf=0.6, stamp=1.1)], 1.1, frame)
    assert len(targets.project(frame, 1.1)) == 2


def test_bin_is_a_target_not_an_anchor():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update(
        [observation(3.0, 1.0, conf=0.9, stamp=0.0, is_bin=True)], 0.0, frame
    )

    bin_target = targets.get_bin(frame, 0.0)
    assert bin_target is not None
    assert bin_target.xy_base == pytest.approx((3.0, 1.0))
    assert bin_target.is_bin is True
    assert targets.select_nearest(frame, 0.0, include_bin=False) is None

    # The API deliberately has no bin-anchor / pose-correction side effect.
    assert targets.select_nearest(frame, 0.0, include_bin=True) is not None


def test_mark_collected_removes_from_projection():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)
    target = targets.project(frame, 0.0)[0]
    targets.mark_collected(target.obj_id)
    assert targets.project(frame, 0.0) == []


def test_unconfirmed_track_is_pruned_after_twice_the_decay_window():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, decay_s=10.0, max_age=20.0)
    targets.update([observation(2.0, 0.0, conf=0.6, stamp=0.0)], 0.0, frame)
    assert len(targets) == 1
    assert not targets.tracks[0].confirmed
    targets.update([], 20.0, frame)
    assert len(targets) == 1
    targets.update([], 20.1, frame)
    assert len(targets) == 0


def test_confirmed_pending_target_survives_stale_prune_as_coarse():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, decay_s=10.0, max_age=20.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    # It is no longer usable as a fresh target, but it remains mission memory.
    targets.update([], 100.0, frame)
    assert len(targets) == 1
    assert targets.project(frame, 100.0) == []

    coarse = targets.select_next(frame, 100.0, allow_coarse=True)
    assert coarse is not None
    assert coarse.coarse is True
    assert coarse.xy_base == pytest.approx((2.0, 0.0))
    assert coarse.conf == pytest.approx(0.0)


def test_rebase_translation_moves_origin_and_keeps_relative_geometry():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)

    frame.set_pose(1.0, 0.0, 0.0)
    before = targets.project(frame, 0.0)[0].xy_base
    assert before == pytest.approx((1.0, 0.0))

    targets.rebase_translation(frame)
    after = targets.project(frame, 0.0)[0].xy_base
    assert after == pytest.approx(before)
    assert frame.pose.x == pytest.approx(0.0)
    assert frame.pose.y == pytest.approx(0.0)
    assert frame.pose.yaw == pytest.approx(0.0)
    assert (targets.tracks[0].x, targets.tracks[0].y) == pytest.approx((1.0, 0.0))


def test_visited_target_is_not_selectable():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)
    target = targets.project(frame, 0.0)[0]
    targets.mark_visited(target.obj_id)
    assert targets.project(frame, 0.0) == []
    assert targets.select_next(frame, 0.0, allow_coarse=True) is None


def test_select_next_prefers_fresh_over_coarse():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, decay_s=10.0)
    targets.update(
        [observation(1.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame
    )
    targets.update(
        [observation(3.0, 0.0, conf=0.9, stamp=9.0)], 9.0, frame
    )

    # At t=10 the near target is coarse/zero, the far target is still fresh.
    # The mission policy prefers the fresh one even though it is farther.
    selected = targets.select_next(frame, 10.0, allow_coarse=True)
    assert selected is not None
    assert selected.xy_base == pytest.approx((3.0, 0.0))
    assert selected.coarse is False


def test_active_target_has_priority():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update(
        [
            observation(2.0, 0.0, conf=0.9, stamp=0.0),
            observation(3.0, 0.0, conf=0.9, stamp=0.0),
        ],
        0.0,
        frame,
    )
    far = targets.project(frame, 0.0)[-1]
    targets.mark_active(far.obj_id)
    selected = targets.select_next(frame, 0.0, allow_coarse=True)
    assert selected is not None
    assert selected.obj_id == far.obj_id
    assert selected.status == "active"


def test_attempt_limit_marks_target_failed():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, max_attempts=2)
    targets.update([observation(2.0, 0.0, conf=0.9, stamp=0.0)], 0.0, frame)
    target = targets.project(frame, 0.0)[0]

    targets.mark_attempted(target.obj_id)
    assert targets.select_next(frame, 0.0, allow_coarse=True) is not None
    targets.mark_attempted(target.obj_id)
    assert targets.select_next(frame, 0.0, allow_coarse=True) is None



def test_duplicate_ids_are_merged_inside_the_duplicate_gate():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, gate=0.7, duplicate_gate=0.25)
    targets.update(
        [observation(2.0, 0.0, conf=0.9, stamp=0.0, source_id=9)],
        0.0,
        frame,
    )
    targets.update(
        [observation(2.1, 0.0, conf=0.8, stamp=1.0, source_id=13)],
        1.0,
        frame,
    )

    assert len(targets) == 1
    assert targets.tracks[0].source_id == 9
    assert targets.tracks[0].x == pytest.approx(2.1)


def test_duplicate_ids_outside_the_gate_remain_separate():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, gate=0.7, duplicate_gate=0.25)
    targets.update(
        [observation(2.0, 0.0, conf=0.9, stamp=0.0, source_id=9)],
        0.0,
        frame,
    )
    targets.update(
        [observation(2.4, 0.0, conf=0.9, stamp=1.0, source_id=13)],
        1.0,
        frame,
    )

    assert len(targets) == 2


def test_same_frame_duplicate_ids_create_only_one_track():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0, gate=0.7, duplicate_gate=0.25)
    targets.update(
        [
            observation(2.0, 0.0, conf=0.9, stamp=0.0, source_id=9),
            observation(2.05, 0.0, conf=0.9, stamp=0.0, source_id=13),
        ],
        0.0,
        frame,
    )

    assert len(targets) == 1


def test_fixed_bin_center_does_not_move_to_detected_wall():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.set_bin_center((7.0, 0.0))

    targets.update(
        [observation(6.0, 0.0, conf=0.9, stamp=1.0, is_bin=True, source_id=1)],
        1.0,
        frame,
    )
    targets.update(
        [observation(8.0, 0.0, conf=0.9, stamp=2.0, is_bin=True, source_id=2)],
        2.0,
        frame,
    )

    bin_target = targets.get_bin(frame, 2.0)
    assert bin_target is not None
    assert bin_target.xy_base == pytest.approx((7.0, 0.0))
    assert len([t for t in targets.tracks if t.is_bin]) == 1


def test_rebase_moves_fixed_bin_center_with_the_map_origin():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.set_bin_center((7.0, 0.0))

    frame.set_pose(1.0, 0.0, 0.0)
    targets.rebase_translation(frame)

    assert targets.get_bin(frame, 0.0).xy_base == pytest.approx((6.0, 0.0))
    assert targets.tracks[0].x == pytest.approx(6.0)


def test_mark_active_is_exclusive():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update(
        [
            observation(2.0, 0.0, conf=0.9, stamp=0.0),
            observation(3.0, 0.0, conf=0.9, stamp=0.0),
        ],
        0.0,
        frame,
    )

    first, second = targets.tracks
    targets.mark_active(first.obj_id)
    targets.mark_active(second.obj_id)

    assert first.status == "pending"
    assert second.status == "active"
    assert sum(t.status == "active" for t in targets.tracks) == 1


def test_get_target_locks_by_id_even_with_a_nearer_candidate():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update(
        [
            observation(5.0, 0.0, conf=0.9, stamp=0.0, source_id=10),
            observation(1.0, 0.0, conf=0.9, stamp=0.0, source_id=11),
        ],
        0.0,
        frame,
    )

    locked = targets.get_target(frame, 0.0, 0)
    assert locked is not None
    assert locked.xy_base == pytest.approx((5.0, 0.0))
    assert targets.get_target(frame, 0.0, 999) is None


def test_first_seen_is_preserved_and_oldest_pending_wins():
    frame = MapFrame()
    targets = TargetMap(alpha=1.0)
    targets.update(
        [observation(6.0, 0.0, conf=0.9, stamp=0.0, source_id=10)],
        0.0,
        frame,
    )
    targets.update(
        [observation(1.0, 0.0, conf=0.9, stamp=1.0, source_id=11)],
        1.0,
        frame,
    )

    far = targets.get_target(frame, 1.0, 0)
    near = targets.get_target(frame, 1.0, 1)
    assert far is not None and near is not None
    assert far.first_seen == 0.0
    assert near.first_seen == 1.0

    oldest = targets.select_oldest_pending(frame, 1.0)
    assert oldest is not None
    assert oldest.obj_id == far.obj_id

    # Re-observation refreshes last_seen but must not reset first_seen.
    targets.update(
        [observation(6.0, 0.0, conf=0.9, stamp=2.0, source_id=10)],
        2.0,
        frame,
    )
    refreshed = targets.get_target(frame, 2.0, far.obj_id)
    assert refreshed is not None
    assert refreshed.first_seen == 0.0

    # An active target is not a pending fairness candidate.
    targets.mark_active(far.obj_id)
    oldest_pending = targets.select_oldest_pending(frame, 2.0)
    assert oldest_pending is not None
    assert oldest_pending.obj_id == near.obj_id
