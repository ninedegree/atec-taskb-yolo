"""Offline-verifiable navigation mission state machine.

States:
    INITIAL_ROTATE (optional) -> ACQUIRE -> APPROACH -> SETTLE -> READY_FOR_GRASP
    after task: SCAN -> APPROACH -> ...
    after 18 successful grasps: bucket APPROACH -> SETTLE -> READY_FOR_PLACE -> DONE
    when no fresh target and fewer than 18 successful grasps: SEARCH

The controller consumes perception results already expressed in the current
body frame.  It owns the local map-frame memory, target status, a short
acquisition/local scan schedule, and a DWA/waypoint planner.  It deliberately
does not own arm IK, gripper control, or scoring.

``grasp_success_count`` is the task-completion counter.  ``visited_count`` only
records navigation targets the grasp side has processed; empty/duplicate tracks
can make it larger than the number of real objects.

Navigation normally selects the nearest usable target immediately, so a far
target can be starved by a stream of nearby detections.  To keep that from
lasting forever, after every ``fairness_interval`` successful object grasps the
next SCAN considers the pending target with the oldest ``first_seen`` time and
distance in ``[fair_min_dist, fair_max_dist]`` before nearest-first selection.
The distance band keeps the fairness slot from being spent on a target that
nearest-first would pick anyway or on a target too far for a useful excursion.
``first_seen`` is not reset by re-observation, so a later nearby target cannot
reset the waiting age of a previously seen far target.  A stale or coarse fair target is searched from ``coarse_standoff``;
failure marks it attempted and temporarily rejects it.

When ``initial_yaw_deg`` is nonzero, the robot first turns CCW in place to that
map heading without translation.  The production solution uses 45 degrees so
the first camera frames look toward a corner before normal acquisition.  The
offline default is zero, preserving the existing immediate-selection tests.

The bin uses a 1.6 m center standoff, outside the 1.0 m wall and the DWA
safety envelope.  Within ``bin_final_goto_dist`` the mission switches from DWA
to the obstacle-agnostic ``GotoController``; otherwise the bin wall can trap
DWA just short of its goal indefinitely.

``APPROACH`` is a single-target lock: new detections may add pending targets,
but they cannot replace the target currently being approached.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

from .dwa import DwaController
from .goto import GotoController
from .map_frame import MapFrame
from .obstacles import ObstaclePoint
from .scan import ScanSchedule
from .target_map import BaseTarget, TargetMap, TargetObservation


class MissionController:
    """Navigation state machine for first-target and next-target behavior."""

    def __init__(
        self,
        frame: Optional[MapFrame] = None,
        targets: Optional[TargetMap] = None,
        scan: Optional[ScanSchedule] = None,
        goto: Optional[GotoController] = None,
        final_goto: Optional[GotoController] = None,
        object_standoff: float = 0.47,
        # The bin wall has radius 1.0 m.  A 1.4 m center goal leaves only
        # 0.4 m, which is inside the DWA footprint/safety envelope.
        bin_standoff: float = 1.60,
        bin_final_goto_dist: float = 2.60,
        coarse_standoff: float = 1.20,
        settle_s: float = 0.5,
        settle_speed: float = 0.06,
        bin_center: Optional[tuple[float, float]] = None,
        lost_timeout_s: float = 3.0,
        blind_homing_dist: float = 1.8,
        fairness_interval: int = 4,
        fair_min_dist: float = 2.5,
        fair_max_dist: float = 3.5,
        initial_yaw_deg: float = 0.0,
    ):
        self.frame = frame if frame is not None else MapFrame()
        self.targets = targets if targets is not None else TargetMap()
        self.scan = scan if scan is not None else ScanSchedule()
        self.goto = (
            goto
            if goto is not None
            else DwaController(tol=0.05, yaw_tol=0.35)
        )
        # DWA is reliable for the transit, but its local cost can oscillate in
        # the last metre when the target fills the local window.  Use the
        # simple point controller only for the final centimetres; the DWA
        # still owns obstacle avoidance outside that zone.
        self.final_goto = (
            final_goto
            if final_goto is not None
            else GotoController(tol=0.05, yaw_tol=0.35)
        )
        self.final_approach_dist = 1.2
        self.object_standoff = float(object_standoff)
        self.bin_standoff = float(bin_standoff)
        self.bin_final_goto_dist = float(bin_final_goto_dist)
        self.coarse_standoff = float(coarse_standoff)
        if self.bin_final_goto_dist < self.bin_standoff:
            raise ValueError(
                "bin_final_goto_dist must not be below bin_standoff."
            )
        self.settle_s = float(settle_s)
        self.settle_speed = float(settle_speed)
        self.lost_timeout_s = float(lost_timeout_s)
        self.blind_homing_dist = float(blind_homing_dist)
        self.fairness_interval = int(fairness_interval)
        self.fair_min_dist = float(fair_min_dist)
        self.fair_max_dist = float(fair_max_dist)
        self.initial_yaw_deg = float(initial_yaw_deg)
        if self.fairness_interval < 1:
            raise ValueError("fairness_interval must be at least 1.")
        if self.fair_min_dist < 0.0:
            raise ValueError("fair_min_dist must be non-negative.")
        if self.fair_max_dist < self.fair_min_dist:
            raise ValueError(
                "fair_max_dist must not be below fair_min_dist."
            )
        if not 0.0 <= self.initial_yaw_deg <= 180.0:
            raise ValueError("initial_yaw_deg must be in [0, 180].")
        self.bin_center = (
            None
            if bin_center is None
            else (float(bin_center[0]), float(bin_center[1]))
        )
        self.reset()

    def reset(self) -> None:
        self.frame.reset()
        self.targets.reset()
        if self.bin_center is not None:
            self.targets.set_bin_center(self.bin_center)
        self.scan.reset()
        self.goto.reset()
        self.final_goto.reset()
        self._initial_yaw_target = math.radians(self.initial_yaw_deg)
        self._initial_rotation_active = self.initial_yaw_deg > 1e-6
        self.state = "INITIAL_ROTATE" if self._initial_rotation_active else "ACQUIRE"
        self.target: Optional[BaseTarget] = None
        self._approach_bin = False
        self._settle_t = 0.0
        self._now = 0.0
        self._search_prior: Optional[BaseTarget] = None
        self._search_rejected: dict[int, float] = {}
        self._fairness_due = False
        self._fair_target_id: Optional[int] = None
        self._fair_search_locked = False
        self._visited_ids: set[int] = set()
        self._grasp_rejected: dict[int, float] = {}
        # Navigation completion is not task completion: only a grasp-side
        # success advances this counter and can trigger GO_BIN.
        self.grasp_success_count = 0

    @property
    def pose(self):
        return self.frame.pose

    @property
    def search_prior_id(self) -> Optional[int]:
        return None if self._search_prior is None else int(self._search_prior.obj_id)

    @property
    def fairness_due(self) -> bool:
        return self._fairness_due

    @property
    def fair_target_id(self) -> Optional[int]:
        return self._fair_target_id

    @property
    def visited_count(self) -> int:
        """Unique non-bin targets already marked visited.

        ``TargetMap`` may prune old visited tracks, so the mission keeps a
        persistent id ledger.  The union also accepts tracks marked visited
        directly by tests/external mission code.
        """

        ids = set(self._visited_ids)
        ids.update(
            track.obj_id
            for track in self.targets.tracks
            if track.status == "visited" and not track.is_bin
        )
        return len(ids)

    def _excluded_ids(self) -> set[int]:
        return set(self._grasp_rejected) | set(self._search_rejected)

    def _select(self, include_bin: bool, allow_coarse: bool) -> Optional[BaseTarget]:
        return self.targets.select_next(
            self.frame,
            self._now,
            include_bin=include_bin,
            allow_coarse=allow_coarse,
            exclude=self._excluded_ids(),
        )

    def _select_oldest_pending(self) -> Optional[BaseTarget]:
        return self.targets.select_oldest_pending(
            self.frame,
            self._now,
            include_bin=False,
            exclude=self._excluded_ids(),
            allow_coarse=True,
            min_distance=self.fair_min_dist,
            max_distance=self.fair_max_dist,
        )

    def _clear_grasp_rejections(self) -> None:
        """Allow a failed target to be retried after a new observation.

        A target may have been seen just before a failed grasp, so age alone is
        not enough to distinguish "still visible" from "updated after the
        failure".  The track is released only when its age is smaller than the
        time elapsed since the failure, which implies a newer observation.
        """

        for obj_id, failed_at in tuple(self._grasp_rejected.items()):
            target = self.targets.get_target(
                self.frame,
                self._now,
                obj_id,
                allow_coarse=True,
            )
            if target is None:
                self._grasp_rejected.pop(obj_id, None)
            elif target.age < self._now - failed_at:
                self._grasp_rejected.pop(obj_id, None)

    def _clear_search_rejections(self) -> None:
        """Release a failed search prior after a new observation."""

        for obj_id, failed_at in tuple(self._search_rejected.items()):
            target = self.targets.get_target(
                self.frame,
                self._now,
                obj_id,
                allow_coarse=True,
            )
            if target is None:
                self._search_rejected.pop(obj_id, None)
            elif target.age < self._now - failed_at:
                self._search_rejected.pop(obj_id, None)

    def _is_fresh(self, target: BaseTarget) -> bool:
        """Whether a target may be approached immediately.

        Confidence alone is not enough.  A track can retain confidence after
        the approach layer has declared it lost; selecting it again would
        bounce the mission straight back into ``APPROACH`` and prevent SCAN
        from turning.  Only a recently observed target is fresh, except for
        close targets, where the existing blind-homing behavior is retained.
        """

        distance = math.hypot(target.xy_base[0], target.xy_base[1])
        return (
            target.age <= self.lost_timeout_s
            or distance <= self.blind_homing_dist
        )

    def _select_fresh(
        self, include_bin: bool = False
    ) -> Optional[BaseTarget]:
        """Return the nearest target that is safe to approach now.

        This applies the same recency rule as the lost-target check.  Stale
        but still-confident targets remain in ``TargetMap`` as SCAN/SEARCH
        memory; they are not eligible for an immediate APPROACH.
        """

        targets = self.targets.project(
            self.frame,
            self._now,
            include_bin=include_bin,
            allow_coarse=False,
            exclude=self._excluded_ids(),
        )
        for target in targets:
            if self._is_fresh(target):
                return target
        return None

    def _standoff(self, target: BaseTarget) -> float:
        if target.is_bin:
            return self.bin_standoff
        return self.object_standoff

    def _begin_approach(
        self, target: BaseTarget, sim_time: float, approach_bin: bool = False
    ) -> None:
        self.target = target
        self._approach_bin = bool(approach_bin or target.is_bin)
        self._fair_search_locked = False
        if self._approach_bin or self._fair_target_id != int(target.obj_id):
            self._fair_target_id = None
        self.targets.mark_active(target.obj_id)
        self.goto.set_goal(target.xy_base, sim_time, self._standoff(target))
        self.state = "APPROACH"

    def _enter_scan(self) -> None:
        self.target = None
        self._approach_bin = False
        self._fair_search_locked = False
        self._fair_target_id = None
        self.goto.reset()
        self.final_goto.reset()
        self.scan.reset()
        self.state = "SCAN"

    def _enter_search(
        self,
        prior: Optional[BaseTarget] = None,
        fair_priority: bool = False,
    ) -> None:
        self.target = None
        self._approach_bin = False
        self.goto.reset()
        self.final_goto.reset()
        self._search_prior = prior
        self._fair_search_locked = bool(fair_priority and prior is not None)
        if not fair_priority:
            self._fair_target_id = None
        self.state = "SEARCH"

    def _start_fair_pass(self, target: BaseTarget) -> None:
        """Consume one fairness slot and commit to its target."""

        self._fairness_due = False
        self._fair_target_id = int(target.obj_id)
        if target.coarse or not self._is_fresh(target):
            self._enter_search(target, fair_priority=True)
        else:
            self._begin_approach(target, self._now)

    def _search_failed(self) -> None:
        """Reject a failed search prior and return to local selection."""

        prior = self._search_prior
        if prior is not None:
            obj_id = int(prior.obj_id)
            self._search_rejected[obj_id] = self._now
            self.targets.mark_attempted(obj_id)
            if self._fair_target_id == obj_id:
                self._fair_target_id = None
        self._search_prior = None
        self._fair_search_locked = False
        self._enter_scan()

    def _enter_go_bin(self) -> bool:
        self._fair_target_id = None
        self._fair_search_locked = False
        bin_target = self.targets.get_bin(self.frame, self._now)
        if bin_target is None:
            self._enter_search()
            return False
        self._begin_approach(bin_target, self._now, approach_bin=True)
        return True

    def _update_initial_rotation(self) -> tuple[float, float]:
        """Turn CCW to the initial observation heading before driving.

        The task starts at map yaw zero.  This one-time in-place rotation lets
        the first camera frames look toward the first corner instead of relying
        only on the first nearest-target view.  Translation is deliberately
        zero; the normal SCAN starts after the turn is complete.
        """

        if not self._initial_rotation_active:
            self._enter_scan()
            return 0.0, 0.0

        error = self._initial_yaw_target - self.frame.yaw
        if error <= math.radians(1.0):
            self._initial_rotation_active = False
            self._enter_scan()
            return 0.0, 0.0

        # Positive yaw is CCW.  Stay above the low-level 0.1 rad/s deadband.
        yaw = min(0.4, max(0.12, 1.5 * error))
        return 0.0, yaw

    def _update_scan(self, dt: float) -> tuple[float, float]:
        if self.grasp_success_count >= 18:
            self._enter_go_bin()
            return 0.0, 0.0

        # Bounded starvation fix: a target discovered early must not lose
        # forever to a stream of nearer targets that appear later.
        if self._fairness_due:
            oldest = self._select_oldest_pending()
            if oldest is not None:
                self._start_fair_pass(oldest)
                return 0.0, 0.0

        # Continuous perception: act on the first fresh target instead of
        # completing a full scan to build a one-shot target list.
        target = self._select_fresh(include_bin=False)
        if target is not None:
            self._begin_approach(target, self._now)
            return 0.0, 0.0

        if self.scan.done:
            # A stale or coarse track is only a search prior.  Never drive
            # directly to it after the local 360-degree scan has failed.
            prior = self._select(include_bin=False, allow_coarse=True)
            self._enter_search(prior)
            return 0.0, 0.0

        _, yaw = self.scan.step(dt)
        if self.scan.at_settle:
            target = self._select_fresh(include_bin=False)
            if target is not None:
                self._begin_approach(target, self._now)
                return 0.0, 0.0
        return 0.0, yaw

    def _update_search(
        self, obs: dict, dt: float
    ) -> tuple[float, float]:
        """Move along the last target until it becomes fresh again.

        The direction is the target's current bearing.  Arriving at the prior
        or timing out marks it attempted and returns to SCAN, so the same lost
        point is not selected immediately again.  A stale prior is a search
        direction, not an immediate APPROACH target.

        A fairness search is locked to its prior until arrival or timeout;
        unrelated fresh targets cannot preempt the oldest-pending excursion.
        The fair target itself may still promote to APPROACH when re-observed.
        """

        prior = self._search_prior
        if prior is None:
            return 0.0, 0.0

        current = self.targets.get_target(
            self.frame, self._now, prior.obj_id, allow_coarse=True
        )
        if current is not None:
            prior = current
            self._search_prior = prior

        if self._fair_search_locked:
            if not prior.coarse and self._is_fresh(prior):
                self._begin_approach(prior, self._now)
                return 0.0, 0.0
        else:
            fresh = self._select_fresh(include_bin=False)
            if fresh is not None:
                self._begin_approach(fresh, self._now)
                return 0.0, 0.0

        self.goto.set_goal(
            prior.xy_base,
            self._now,
            self.coarse_standoff,
        )
        vx, yaw, status = self.goto.step(obs, self._now, dt)
        if status in ("arrived", "timeout"):
            self._search_failed()
            return 0.0, 0.0
        return vx, yaw

    def _update_approach(
        self, obs: dict, sim_time: float, dt: float
    ) -> tuple[float, float]:
        if self.target is None:
            self._enter_scan()
            return 0.0, 0.0

        # Single-target lock: look up A by id, never re-select from candidates.
        target = self.targets.get_target(
            self.frame,
            sim_time,
            self.target.obj_id,
            allow_coarse=True,
        )
        if target is None:
            self._enter_scan()
            return 0.0, 0.0
        self.target = target

        # Reference behavior: only abandon a lost target when it is still far
        # away.  Near the blind-homing radius, continue on the last map pose.
        if not target.is_bin:
            distance = math.hypot(target.xy_base[0], target.xy_base[1])
            if (
                target.age > self.lost_timeout_s
                and distance > self.blind_homing_dist
            ):
                self.targets.mark_pending(target.obj_id)
                if self._fair_target_id == int(target.obj_id):
                    # A fairness pass is committed to this target.  Continue
                    # to its last map point instead of letting a newer nearby
                    # target win the immediate rescan.
                    self._enter_search(target, fair_priority=True)
                else:
                    self._enter_scan()
                return 0.0, 0.0

        distance = math.hypot(
            self.target.xy_base[0], self.target.xy_base[1]
        )
        # DWA correctly avoids the bin wall during transit, but that same
        # wall can trap the final bin approach.  Once close enough, use the
        # obstacle-agnostic point controller; the bin standoff keeps the body
        # outside the wall.
        use_final_goto = distance <= self.final_approach_dist or (
            target.is_bin and distance <= self.bin_final_goto_dist
        )
        planner = self.final_goto if use_final_goto else self.goto
        planner.set_goal(
            self.target.xy_base, sim_time, self._standoff(self.target)
        )
        vx, yaw, status = planner.step(obs, sim_time, dt)

        if status == "arrived":
            self.state = "SETTLE"
            self._settle_t = 0.0
            return 0.0, 0.0

        if status == "timeout":
            self.targets.mark_attempted(self.target.obj_id)
            self._enter_scan()
            return 0.0, 0.0

        return vx, yaw

    def _update_settle(self, obs: dict, dt: float) -> tuple[float, float]:
        self._settle_t += float(dt)
        v = obs["proprio"]["base_lin_vel"][0]
        speed = math.hypot(float(v[0]), float(v[1]))
        if self._settle_t >= self.settle_s and speed <= self.settle_speed:
            if self.target is not None and self.target.is_bin:
                self.state = "READY_FOR_PLACE"
            else:
                self.state = "READY_FOR_GRASP"
        return 0.0, 0.0

    def update(
        self,
        obs: dict,
        observations: Optional[Iterable[TargetObservation]],
        sim_time: float,
        dt: float = 0.02,
        obstacles: Optional[Iterable[ObstaclePoint]] = None,
    ) -> tuple[float, float]:
        """Advance the mission and return ``(vx, yaw_rate)``.

        ``obstacles`` is the optional cleaned obstacle set reserved for a
        future local planner.  Raw LiDAR remains available in ``obs["lidar"]``;
        passing ``None`` leaves the previous obstacle set in place.
        """

        dt = max(0.0, float(dt))
        self._now = float(sim_time)
        self.frame.update(obs["proprio"], dt)
        self.targets.update(observations, self._now, self.frame)
        self._clear_grasp_rejections()
        self._clear_search_rejections()
        if obstacles is not None:
            self.goto.set_obstacles(obstacles)

        if self.state in ("READY_FOR_GRASP", "READY_FOR_PLACE", "DONE"):
            return 0.0, 0.0
        if self.state == "INITIAL_ROTATE":
            return self._update_initial_rotation()
        if self.state in ("ACQUIRE", "BOOTSTRAP_SCAN", "SCAN"):
            return self._update_scan(dt)
        if self.state == "APPROACH":
            return self._update_approach(obs, self._now, dt)
        if self.state == "SETTLE":
            return self._update_settle(obs, dt)
        if self.state == "SEARCH":
            return self._update_search(obs, dt)
        return 0.0, 0.0

    def notify_task_done(self, success: bool = True) -> None:
        """Called after grasp or place while the robot is stationary.

        A successful object grasp is the only event that increments
        ``grasp_success_count``.  Reaching 18 successful grasps triggers
        the bucket trip; a navigation target marked visited does not.  A failed
        grasp leaves the count unchanged and temporarily rejects that track.
        """

        target = self.target
        is_bin = bool(target is not None and target.is_bin)

        if target is not None:
            if is_bin:
                self.targets.mark_pending(target.obj_id)
            elif success:
                self.targets.mark_visited(target.obj_id)
                self._visited_ids.add(int(target.obj_id))
                self._grasp_rejected.pop(int(target.obj_id), None)
                self._search_rejected.pop(int(target.obj_id), None)
                self.grasp_success_count += 1
                if (
                    self.grasp_success_count < 18
                    and self.grasp_success_count % self.fairness_interval == 0
                ):
                    self._fairness_due = True
            else:
                self.targets.mark_attempted(target.obj_id)
                self._grasp_rejected[int(target.obj_id)] = self._now

        # A completed bucket placement ends the navigation task only after
        # 18 real grasp successes, not after 18 visited navigation tracks.
        if is_bin and success and self.grasp_success_count >= 18:
            self.target = None
            self._approach_bin = False
            self._fair_target_id = None
            self._fair_search_locked = False
            self.goto.reset()
            self.state = "DONE"
            return

        direction = 1
        if target is not None:
            direction = 1 if target.xy_base[1] >= 0.0 else -1
        self.scan.set_direction(direction)

        self.targets.rebase_translation(self.frame)
        self.target = None
        self._approach_bin = False
        self._search_prior = None
        self._fair_target_id = None
        self._fair_search_locked = False
        self.goto.reset()
        self.final_goto.reset()
        self.scan.reset()

        # The 18th real grasp has finished.  Go to the bucket even if more
        # navigation tracks exist or some visited tracks were empty.
        if not is_bin and success and self.grasp_success_count >= 18:
            self._enter_go_bin()
            return

        self.state = "SCAN"

    def go_to_bin(self, sim_time: float) -> bool:
        """Start a delivery approach using the latest bucket target."""

        bin_target = self.targets.get_bin(self.frame, sim_time)
        if bin_target is None:
            self._enter_search()
            return False
        self._begin_approach(bin_target, sim_time, approach_bin=True)
        return True
