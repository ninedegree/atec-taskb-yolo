import pytest
import math

import numpy as np

from demo.navigation import MissionController, TargetObservation


class FakeRobot:
    """Planar first-order-ish fake base used only by offline mission tests."""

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

    def proprio(self):
        return {
            "base_quat": np.array(
                [[math.cos(self.yaw / 2.0), 0.0, 0.0, math.sin(self.yaw / 2.0)]],
                dtype=np.float64,
            ),
            "base_lin_vel": np.array([[self.vx, 0.0, 0.0]], dtype=np.float64),
            "base_ang_vel": np.zeros((1, 3), dtype=np.float64),
            "projected_gravity": np.array([[0.0, 0.0, -1.0]], dtype=np.float64),
            "joint_pos": np.zeros((1, 19), dtype=np.float64),
            "joint_vel": np.zeros((1, 19), dtype=np.float64),
        }

    def observe(self, world_xy):
        dx = float(world_xy[0]) - self.x
        dy = float(world_xy[1]) - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * dx + s * dy, -s * dx + c * dy)


def observe(robot, world_xy, stamp, conf=0.9, is_bin=False):
    return TargetObservation(
        xy_base=robot.observe(world_xy),
        z=0.1,
        cls="bin" if is_bin else "sugar_box",
        conf=conf,
        is_bin=is_bin,
        stamp=stamp,
    )


def run_until(mission, robot, world_objects, target_state, max_steps=4000, dt=0.02):
    for step in range(max_steps):
        sim_time = step * dt
        observations = [
            observe(robot, xy, sim_time, is_bin=is_bin)
            for xy, is_bin in world_objects
        ]
        vx, yaw = mission.update({"proprio": robot.proprio()}, observations, sim_time, dt)
        robot.apply(vx, yaw, dt)
        if mission.state == target_state:
            return step
    return None


def test_bootstrap_selects_nearest_and_reaches_ready():
    robot = FakeRobot()
    mission = MissionController()
    world = [((2.0, 0.0), False), ((3.0, 3.0), False)]

    step = run_until(mission, robot, world, "READY_FOR_GRASP")
    assert step is not None
    assert mission.target is not None
    assert mission.target.obj_id == 0
    assert mission.target.is_bin is False

    # The object is still its original world position; the base stopped at a
    # small standoff from it.
    d = math.hypot(robot.x - 2.0, robot.y - 0.0)
    assert 0.4 <= d <= 1.1


def test_task_done_rebases_resets_confidence_and_selects_next():
    robot = FakeRobot()
    mission = MissionController()
    world = [((2.0, 0.0), False), ((3.0, 3.0), False)]

    assert run_until(mission, robot, world, "READY_FOR_GRASP") is not None
    first = mission.target
    assert first is not None

    # Simulate a successful grasp/place completion; the collected object is
    # no longer present at its original location.
    mission.notify_task_done(success=True)
    world.remove(((2.0, 0.0), False))
    assert mission.state == "SCAN"
    assert mission.target is None
    assert mission.pose.x == 0.0
    assert mission.pose.y == 0.0

    first_track = next(t for t in mission.targets.tracks if t.obj_id == first.obj_id)
    assert first_track.status == "visited"
    assert first_track.collected is True

    # The second object remains pending and becomes the next target.
    step = run_until(mission, robot, world, "APPROACH")
    assert step is not None
    assert mission.target is not None
    assert mission.target.obj_id != first.obj_id
    assert len(mission.targets.pending) == 1


def test_bin_is_target_not_anchor_and_can_be_revisited():
    robot = FakeRobot()
    mission = MissionController()
    world = [((2.0, 0.0), True)]

    # Give the mission a bucket observation while it scans.
    step = 0
    for step in range(4000):
        sim_time = step * 0.02
        observations = [observe(robot, (2.0, 0.0), sim_time, is_bin=True)]
        vx, yaw = mission.update({"proprio": robot.proprio()}, observations, sim_time, 0.02)
        robot.apply(vx, yaw, 0.02)
        bin_target = mission.targets.get_bin(mission.frame, sim_time)
        if bin_target is not None:
            break
    assert bin_target is not None
    assert mission.go_to_bin(step * 0.02) is True
    assert mission.state == "APPROACH"

    step = run_until(mission, robot, world, "READY_FOR_PLACE")
    assert step is not None
    assert mission.target is not None
    assert mission.target.is_bin is True

    mission.notify_task_done(success=True)
    assert mission.state == "SCAN"
    # A bucket is not consumed; it stays available for future deliveries.
    assert mission.targets.get_bin(mission.frame, step * 0.02 + 0.02) is not None


def test_all_confirmed_objects_are_eventually_visited():
    robot = FakeRobot()
    mission = MissionController()
    world = [((2.0, 0.0), False), ((3.0, 3.0), False)]

    # First object.
    assert run_until(mission, robot, world, "READY_FOR_GRASP") is not None
    mission.notify_task_done(success=True)
    world.remove(((2.0, 0.0), False))

    # Second object.
    assert run_until(mission, robot, world, "READY_FOR_GRASP") is not None
    mission.notify_task_done(success=True)
    world.remove(((3.0, 3.0), False))

    assert len(mission.targets.pending) == 0
    # Old visited tracks may be pruned; the mission's ledger must persist.
    assert mission.visited_count == 2


def test_first_target_is_acted_on_without_waiting_for_a_full_scan():
    robot = FakeRobot()
    mission = MissionController()
    world = [((2.0, 0.0), False)]

    observations = [observe(robot, (2.0, 0.0), 0.0)]
    vx, yaw = mission.update(
        {"proprio": robot.proprio()}, observations, 0.0, 0.02
    )

    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == 0
    assert mission.scan.step_index == 0


def test_new_target_appearing_mid_scan_is_added_and_selected():
    robot = FakeRobot()
    mission = MissionController()

    # No target at the first tick: ACQUIRE turns in place.
    vx, yaw = mission.update(
        {"proprio": robot.proprio()}, [], 0.0, 0.02
    )
    assert mission.state == "ACQUIRE"
    assert mission.target is None

    # The object appears a moment later; the next update must not wait for the
    # rest of the scan before selecting it.
    observations = [observe(robot, (2.0, 0.0), 0.02)]
    vx, yaw = mission.update(
        {"proprio": robot.proprio()}, observations, 0.02, 0.02
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == 0


def test_public_bin_center_is_a_target_from_the_start():
    robot = FakeRobot()
    mission = MissionController(bin_center=(7.0, 0.0))

    assert mission.go_to_bin(0.0) is True
    assert mission.target is not None
    assert mission.target.is_bin is True
    assert mission.target.xy_base == (7.0, 0.0)

    step = run_until(mission, robot, [], "READY_FOR_PLACE")
    assert step is not None
    assert mission.target is not None
    assert mission.target.is_bin is True

    mission.notify_task_done(success=True)
    assert mission.state == "SCAN"
    assert mission.targets.get_bin(mission.frame, step * 0.02 + 0.02) is not None


def test_public_bin_center_matches_task_constant():
    from demo.navigation import TASK_BIN_CENTER_MAP, TASK_BIN_CENTER_WORLD

    assert TASK_BIN_CENTER_WORLD == (-3.0, -10.0)
    assert TASK_BIN_CENTER_MAP == (7.0, 0.0)


def test_mission_forwards_reserved_obstacles_to_planner():
    from demo.navigation import ObstaclePoint

    robot = FakeRobot()
    mission = MissionController()
    obstacle = ObstaclePoint((1.0, 2.0), radius=0.15)

    mission.update(
        {"proprio": robot.proprio()},
        [],
        0.0,
        0.02,
        obstacles=[obstacle],
    )

    assert mission.goto.obstacles == (obstacle,)


def test_approach_keeps_its_locked_target_when_a_nearer_target_appears():
    robot = FakeRobot()
    mission = MissionController()
    first = [observe(robot, (5.0, 0.0), 0.0)]
    mission.update({"proprio": robot.proprio()}, first, 0.0, 0.02)
    assert mission.target is not None
    locked_id = mission.target.obj_id

    both = [
        observe(robot, (5.0, 0.0), 0.02),
        observe(robot, (1.0, 0.0), 0.02),
    ]
    mission.update({"proprio": robot.proprio()}, both, 0.02, 0.02)

    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == locked_id
    assert sum(t.status == "active" for t in mission.targets.tracks) == 1
    assert any(t.status == "pending" for t in mission.targets.tracks)


def test_far_lost_target_aborts_to_scan_instead_of_homing_blindly():
    robot = FakeRobot()
    mission = MissionController()
    observations = [observe(robot, (10.0, 0.0), 0.0)]

    mission.update({"proprio": robot.proprio()}, observations, 0.0, 0.02)
    assert mission.state == "APPROACH"

    mission.update({"proprio": robot.proprio()}, [], 3.1, 0.02)
    assert mission.state == "SCAN"
    assert mission.target is None


def test_lost_target_is_not_immediately_reselected_and_scan_turns():
    robot = FakeRobot()
    mission = MissionController()
    world_xy = (5.0, 0.0)

    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, world_xy, 0.0)],
        0.0,
        0.02,
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    lost_id = mission.target.obj_id

    # The target still has confidence > 0.2 at t=3.1, but it has not been
    # observed for longer than the lost timeout and is farther than the
    # blind-homing distance.
    mission.update({"proprio": robot.proprio()}, [], 3.1, 0.02)
    assert mission.state == "SCAN"
    assert mission.target is None

    # The next tick must turn the base instead of immediately re-locking the
    # stale track and resetting the scan again.
    vx, yaw = mission.update(
        {"proprio": robot.proprio()}, [], 3.12, 0.02
    )
    assert mission.state == "SCAN"
    assert mission.target is None
    assert vx == 0.0
    assert abs(yaw) > 0.0

    # A fresh observation of the same object makes it approachable again.
    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, world_xy, 3.14)],
        3.14,
        0.02,
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == lost_id


def test_eighteen_visited_without_grasp_success_does_not_go_to_bin():
    robot = FakeRobot()
    mission = MissionController(bin_center=(7.0, 0.0))
    observations = [
        TargetObservation(
            xy_base=(2.0 + 0.5 * i, 0.0),
            conf=0.9,
            stamp=0.0,
            source_id=100 + i,
        )
        for i in range(18)
    ]
    mission.targets.update(observations, 0.0, mission.frame)
    object_tracks = [t for t in mission.targets.tracks if not t.is_bin]
    for track in object_tracks[:-1]:
        mission.targets.mark_visited(track.obj_id)

    mission.target = mission.targets.get_target(
        mission.frame, 0.0, object_tracks[-1].obj_id
    )
    assert mission.visited_count == 17
    mission.notify_task_done(success=True)

    assert mission.visited_count == 18
    assert mission.grasp_success_count == 1
    assert mission.state == "SCAN"
    assert mission.target is None


def test_eighteen_grasp_success_go_to_bin_then_done_after_place():
    robot = FakeRobot()
    mission = MissionController(bin_center=(7.0, 0.0))
    mission.targets.update(
        [TargetObservation((2.0, 0.0), conf=0.9, stamp=0.0, source_id=100)],
        0.0,
        mission.frame,
    )
    object_track = next(t for t in mission.targets.tracks if not t.is_bin)
    mission.target = mission.targets.get_target(
        mission.frame, 0.0, object_track.obj_id
    )
    # Simulate the grasp side having already completed 17 real grasps.
    mission.grasp_success_count = 17
    mission.notify_task_done(success=True)

    assert mission.grasp_success_count == 18
    assert mission.fairness_due is False
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.is_bin is True

    mission.state = "READY_FOR_PLACE"
    mission.notify_task_done(success=True)
    assert mission.state == "DONE"


def test_failed_place_at_bin_does_not_finish_task():
    mission = MissionController(bin_center=(7.0, 0.0))
    mission.grasp_success_count = 18
    assert mission.go_to_bin(0.0) is True
    mission.state = "READY_FOR_PLACE"
    mission.notify_task_done(success=False)

    assert mission.state != "DONE"
    assert mission.grasp_success_count == 18


def test_failed_grasp_does_not_count_or_immediately_reselect():
    robot = FakeRobot()
    mission = MissionController()
    mission.targets.update(
        [TargetObservation((2.0, 0.0), conf=0.9, stamp=0.0, source_id=5)],
        0.0,
        mission.frame,
    )
    track = next(t for t in mission.targets.tracks if not t.is_bin)
    mission.target = mission.targets.get_target(
        mission.frame, 0.0, track.obj_id
    )
    mission.notify_task_done(success=False)

    assert mission.visited_count == 0
    assert mission.grasp_success_count == 0
    assert mission.state == "SCAN"
    assert mission.target is None
    assert track.obj_id in mission._grasp_rejected

    updated = next(
        t for t in mission.targets.tracks if t.obj_id == track.obj_id
    )
    assert updated.status == "pending"
    assert updated.attempts == 1

    mission.update(
        {"proprio": robot.proprio()}, [], 0.02, 0.02
    )
    assert mission.state == "SCAN"
    assert mission.target is None

    # A fresh observation after the failure permits a retry.
    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, (2.0, 0.0), 1.0)],
        1.0,
        0.02,
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == track.obj_id
    assert mission.grasp_success_count == 0

    mission.grasp_success_count = 18
    mission.reset()
    assert mission.grasp_success_count == 0


def test_fairness_is_scheduled_every_three_successes():
    mission = MissionController(fairness_interval=3)
    observations = [
        TargetObservation(
            (2.0 + 0.5 * i, 0.0),
            conf=0.9,
            stamp=0.0,
            source_id=200 + i,
        )
        for i in range(4)
    ]
    mission.targets.update(observations, 0.0, mission.frame)

    for i in range(2):
        target = mission.targets.get_target(mission.frame, 0.0, i)
        assert target is not None
        mission.target = target
        mission.notify_task_done(success=True)
        assert mission.fairness_due is False

    third = mission.targets.get_target(mission.frame, 0.0, 2)
    assert third is not None
    mission.target = third
    mission.notify_task_done(success=True)

    assert mission.grasp_success_count == 3
    assert mission.fairness_due is True
    assert mission.state == "SCAN"


def test_fairness_prefers_oldest_pending_over_a_newer_near_target():
    robot = FakeRobot()
    mission = MissionController(fairness_interval=3)
    mission.targets.update(
        [TargetObservation((3.5, 0.0), conf=0.9, stamp=0.0, source_id=300)],
        0.0,
        mission.frame,
    )
    mission.targets.update(
        [TargetObservation((1.0, 0.0), conf=0.9, stamp=1.0, source_id=301)],
        1.0,
        mission.frame,
    )
    far = mission.targets.get_target(mission.frame, 1.0, 0)
    near = mission.targets.get_target(mission.frame, 1.0, 1)
    assert far is not None and near is not None
    assert far.first_seen < near.first_seen

    mission._now = 1.0
    mission.state = "SCAN"
    mission._fairness_due = True
    mission.update(
        {"proprio": robot.proprio()},
        [
            observe(robot, (3.5, 0.0), 1.0),
            observe(robot, (1.0, 0.0), 1.0),
        ],
        1.0,
        0.02,
    )

    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == far.obj_id
    assert mission.fairness_due is False


def test_fairness_coarse_target_searches_and_failure_rejects_it():
    robot = FakeRobot()
    mission = MissionController(fairness_interval=3)
    mission.targets.update(
        [TargetObservation((3.5, 0.0), conf=0.9, stamp=0.0, source_id=400)],
        0.0,
        mission.frame,
    )
    mission.targets.update(
        [TargetObservation((1.0, 0.0), conf=0.9, stamp=19.5, source_id=401)],
        19.5,
        mission.frame,
    )
    far = mission.targets.get_target(mission.frame, 20.0, 0)
    near = mission.targets.get_target(mission.frame, 20.0, 1)
    assert far is not None and far.coarse is True
    assert near is not None and near.coarse is False

    mission._now = 20.0
    mission.state = "SCAN"
    mission._fairness_due = True
    mission.scan._done = True
    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, (1.0, 0.0), 20.0)],
        20.0,
        0.02,
    )

    assert mission.state == "SEARCH"
    assert mission._search_prior is not None
    assert mission._search_prior.obj_id == far.obj_id
    assert mission.fairness_due is False

    mission._search_failed()
    assert mission.state == "SCAN"
    assert mission._search_prior is None
    track = next(t for t in mission.targets.tracks if t.obj_id == far.obj_id)
    assert track.attempts == 1
    assert far.obj_id in mission._search_rejected

    # The failed coarse target is excluded; the fresh near target is next.
    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, (1.0, 0.0), 20.02)],
        20.02,
        0.02,
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == near.obj_id


def test_fair_target_loss_continues_to_last_point():
    robot = FakeRobot()
    mission = MissionController(fairness_interval=3)
    observations = [
        TargetObservation((3.5, 0.0), conf=0.9, stamp=0.0, source_id=500),
        TargetObservation((1.0, 0.0), conf=0.9, stamp=1.0, source_id=501),
    ]
    mission.targets.update(observations[:1], 0.0, mission.frame)
    mission.targets.update(observations[1:], 1.0, mission.frame)
    far = mission.targets.get_target(mission.frame, 1.0, 0)
    assert far is not None

    mission._now = 1.0
    mission.state = "SCAN"
    mission._fairness_due = True
    mission.update(
        {"proprio": robot.proprio()}, [], 1.0, 0.02
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == far.obj_id

    # A brief loss while still far away keeps the fairness excursion locked
    # to the last point; the newer near target must not preempt it.
    mission.update({"proprio": robot.proprio()}, [], 3.1, 0.02)
    assert mission.state == "SEARCH"
    assert mission._search_prior is not None
    assert mission._search_prior.obj_id == far.obj_id
    assert mission._fair_search_locked is True
    assert mission.fair_target_id == far.obj_id

    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, (1.0, 0.0), 3.12)],
        3.12,
        0.02,
    )
    assert mission.state == "SEARCH"
    assert mission.target is None
    assert mission._search_prior is not None
    assert mission._search_prior.obj_id == far.obj_id

    mission._search_failed()
    assert mission.state == "SCAN"
    assert mission.fair_target_id is None
    assert mission._fair_search_locked is False


def test_coarse_target_is_a_search_prior_not_a_direct_approach():
    robot = FakeRobot()
    mission = MissionController()
    mission.targets.update(
        [TargetObservation((5.0, 0.0), conf=0.5, stamp=0.0, source_id=1)],
        0.0,
        mission.frame,
    )
    mission.targets.update(
        [TargetObservation((5.0, 0.0), conf=0.5, stamp=1.0, source_id=1)],
        1.0,
        mission.frame,
    )
    mission._now = 10.0
    mission.state = "SCAN"
    mission.scan._done = True

    mission.update({"proprio": robot.proprio()}, [], 10.0, 0.02)

    assert mission.state == "SEARCH"
    assert mission.target is None
    assert mission._search_prior is not None
    assert mission._search_prior.obj_id == 0


def test_stale_high_confidence_target_remains_only_a_search_prior():
    robot = FakeRobot()
    mission = MissionController()
    world_xy = (5.0, 0.0)
    mission.targets.update(
        [TargetObservation(world_xy, conf=0.9, stamp=0.0, source_id=1)],
        0.0,
        mission.frame,
    )

    # Confidence is still ~0.54 at t=4, but the track is older than the lost
    # timeout.  A completed scan must hand it to SEARCH, not APPROACH.
    mission._now = 4.0
    mission.state = "SCAN"
    mission.scan._done = True
    mission.update({"proprio": robot.proprio()}, [], 4.0, 0.02)

    assert mission.state == "SEARCH"
    assert mission.target is None
    assert mission._search_prior is not None
    assert mission._search_prior.obj_id == 0

    # SEARCH may drive using the prior, but must not promote the stale track
    # back to APPROACH before it is re-observed.
    mission.update({"proprio": robot.proprio()}, [], 4.02, 0.02)
    assert mission.state == "SEARCH"
    assert mission.target is None

    # Re-observation makes it eligible again.
    mission.update(
        {"proprio": robot.proprio()},
        [observe(robot, world_xy, 4.04)],
        4.04,
        0.02,
    )
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == 0


def test_search_moves_toward_coarse_direction():
    from demo.navigation import TargetObservation

    robot = FakeRobot()
    mission = MissionController()
    mission.targets.update(
        [TargetObservation((5.0, 0.0), conf=0.9, stamp=0.0, source_id=7)],
        0.0,
        mission.frame,
    )
    mission._now = 10.0
    mission.state = "SEARCH"
    mission._search_prior = mission.targets.get_target(
        mission.frame, 10.0, 0
    )
    assert mission._search_prior is not None
    assert mission._search_prior.coarse is True

    vx, yaw = mission.update(
        {"proprio": robot.proprio()}, [], 10.0, 0.02
    )

    assert mission.state == "SEARCH"
    assert vx > 0.0
    assert abs(yaw) <= 0.2


def test_fairness_ignores_an_old_near_target_for_a_farther_pending_target():
    robot = FakeRobot()
    mission = MissionController(fairness_interval=3, fair_min_dist=2.5)
    mission.targets.update(
        [TargetObservation((1.0, 0.0), conf=0.9, stamp=0.0, source_id=600)],
        0.0,
        mission.frame,
    )
    mission.targets.update(
        [TargetObservation((3.5, 0.0), conf=0.9, stamp=1.0, source_id=601)],
        1.0,
        mission.frame,
    )
    near = mission.targets.get_target(mission.frame, 1.0, 0)
    far = mission.targets.get_target(mission.frame, 1.0, 1)
    assert near is not None and far is not None
    assert near.first_seen < far.first_seen

    mission._now = 1.0
    mission.state = "SCAN"
    mission._fairness_due = True
    mission.update({"proprio": robot.proprio()}, [], 1.0, 0.02)

    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == far.obj_id
    assert mission.target.obj_id != near.obj_id


def test_initial_rotation_is_ccw_and_translation_free():
    robot = FakeRobot()
    mission = MissionController(initial_yaw_deg=45.0)
    assert mission.state == "INITIAL_ROTATE"

    dt = 0.02
    first_vx, first_yaw = mission.update(
        {"proprio": robot.proprio()}, [], 0.0, dt
    )
    assert first_vx == 0.0
    assert first_yaw > 0.0
    robot.apply(first_vx, first_yaw, dt)

    for step in range(1, 500):
        sim_time = step * dt
        vx, yaw = mission.update(
            {"proprio": robot.proprio()}, [], sim_time, dt
        )
        robot.apply(vx, yaw, dt)
        if mission.state != "INITIAL_ROTATE":
            break

    assert mission.state == "SCAN"
    assert robot.x == 0.0
    assert robot.y == 0.0
    assert math.radians(44.0) <= robot.yaw <= math.radians(46.0)
    assert mission.scan.step_index == 0


def test_fairness_skips_targets_beyond_max_distance():
    robot = FakeRobot()
    mission = MissionController(
        fairness_interval=3,
        fair_min_dist=2.5,
        fair_max_dist=4.0,
    )
    mission.targets.update(
        [TargetObservation((5.0, 0.0), conf=0.9, stamp=0.0, source_id=700)],
        0.0,
        mission.frame,
    )
    mission.targets.update(
        [TargetObservation((1.0, 0.0), conf=0.9, stamp=1.0, source_id=701)],
        1.0,
        mission.frame,
    )
    far = mission.targets.get_target(mission.frame, 1.0, 0)
    near = mission.targets.get_target(mission.frame, 1.0, 1)
    assert far is not None and near is not None

    mission._now = 1.0
    mission.state = "SCAN"
    mission._fairness_due = True
    mission.update({"proprio": robot.proprio()}, [], 1.0, 0.02)

    # The far target is outside the 4 m band, so the normal nearest target
    # wins and the fairness slot remains pending for a later candidate.
    assert mission.state == "APPROACH"
    assert mission.target is not None
    assert mission.target.obj_id == near.obj_id
    assert mission.fairness_due is True


def test_bin_close_approach_uses_final_goto():
    robot = FakeRobot()
    mission = MissionController(bin_center=(2.0, 0.0))
    assert mission.go_to_bin(0.0) is True

    mission.update(
        {"proprio": robot.proprio()}, [], 0.0, 0.02
    )

    assert mission.state == "APPROACH"
    assert mission.final_goto._goal is not None
    gx, gy = mission.final_goto._goal
    assert gx == pytest.approx(0.4)
    assert gy == pytest.approx(0.0)
