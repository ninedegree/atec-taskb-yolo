"""Task B solution: perception -> navigation -> low-level locomotion.

Perception is the multi-target detector/tracker from the Perception branch.
The tracker publishes only current, confirmed hits in the base frame.  The
navigation layer converts that message with ``PerceptionAdapter`` and owns the
map, target memory, DWA/waypoint planning, and mission state.

The arm is intentionally kept at ``ARM_Q0`` here.  Navigation only consumes a
grasp result; it does not inspect the gripper or score.  For navigation tests,
``TASKB_AUTO_GRASP=1`` (the default) reports successful grasp/place at
``READY_FOR_GRASP`` (or ``READY_FOR_PLACE``) and then moves on.  For a real
handoff, set ``TASKB_AUTO_GRASP=0`` and call ``set_grasp_result(True/False)``
from the arm/grasp layer.  Only successful object grasps increment
``mission.grasp_success_count`` and trigger the bucket trip.  Set
``TASKB_SINGLE_OBJECT=1`` to stop after the first ready target.
"""

from __future__ import annotations

import os

from demo.navigation import (
    MissionController,
    PerceptionAdapter,
    TASK_BIN_CENTER_MAP,
)
from demo.perception.interface import message_from_tracker
from demo.perception.stage2_tracks.tracks import MultiTargetTracker
from taskb_student.constants import ARM_Q0, CONTROL_DT
from taskb_student.low_level import LowLevelController

DEBUG = os.getenv("TASKB_DEBUG", "0") not in ("0", "false", "False", "")
SINGLE_OBJECT = os.getenv("TASKB_SINGLE_OBJECT", "0") not in (
    "0",
    "false",
    "False",
    "",
)
# Navigation-test default: pretend the grasp/place finished on arrival.
AUTO_GRASP = os.getenv("TASKB_AUTO_GRASP", "1") not in (
    "0",
    "false",
    "False",
    "",
)


class AlgSolution:
    def __init__(self, command=(0.0, 0.0, 0.0)):
        self.controller = LowLevelController()
        self.command = tuple(float(c) for c in command)
        self.perception = MultiTargetTracker()
        self.mission = MissionController(
            bin_center=TASK_BIN_CENTER_MAP,
            fairness_interval=4,
            fair_min_dist=2.5,
            fair_max_dist=3.5,
            bin_standoff=1.6,
            bin_final_goto_dist=2.6,
            initial_yaw_deg=45.0,
        )
        self.adapter = PerceptionAdapter(self.mission.frame)
        self.detection_message = message_from_tracker(self.perception)
        self._step = 0
        self._last_state = None
        self._single_reported = False
        self._grasp_result: bool | None = None

    def reset(self):
        self.controller.reset()
        self.perception.reset()
        self.mission.reset()
        self._step = 0
        self._last_state = None
        self._single_reported = False
        self._grasp_result = None
        self.detection_message = message_from_tracker(self.perception)

    def select_command(self, obs, current_score):
        """Legacy interface; the live policy is implemented in ``predicts``."""
        return self.command

    def select_arm_target(self, obs, current_score):
        """Return 6 Z1 joint angles + 1 gripper angle, all in radians."""
        return ARM_Q0

    def set_grasp_result(self, success: bool = True) -> None:
        """Report the result of the current grasp/place attempt.

        The result is consumed on the next ``predicts`` call at a READY state.
        Successful object grasps increment ``mission.grasp_success_count``;
        failures do not.  Navigation never inspects the gripper or score.
        """

        self._grasp_result = bool(success)

    def set_grasp_done(self, done: bool = True) -> None:
        """Backward-compatible wrapper around :meth:`set_grasp_result`."""

        if done:
            self.set_grasp_result(True)
        else:
            self._grasp_result = None

    def predicts(self, obs, current_score):
        self._step += 1
        sim_time = self._step * CONTROL_DT

        self.perception.update(obs, dt=CONTROL_DT)
        self.detection_message = message_from_tracker(self.perception)
        observations = self.adapter.convert(
            self.detection_message, now=sim_time
        )

        vx, yaw = self.mission.update(
            obs,
            observations,
            sim_time,
            dt=CONTROL_DT,
        )

        if self.mission.state in ("READY_FOR_GRASP", "READY_FOR_PLACE"):
            if SINGLE_OBJECT:
                if not self._single_reported:
                    print(
                        f"[single] t={sim_time:.2f}s {self.mission.state} "
                        f"target={None if self.mission.target is None else self.mission.target.obj_id} "
                        f"detections={len(observations)}",
                        flush=True,
                    )
                    self._single_reported = True
                vx, yaw = 0.0, 0.0
            elif self._grasp_result is not None:
                success = self._grasp_result
                self._grasp_result = None
                target_id = (
                    None
                    if self.mission.target is None
                    else self.mission.target.obj_id
                )
                self.mission.notify_task_done(success=success)
                print(
                    f"[nav] t={sim_time:.2f}s {self.mission.state} "
                    f"target={target_id} "
                    f"{'grasp' if success else 'grasp_failed'} -> next "
                    f"visited={self.mission.visited_count} "
                    f"grasp_success={self.mission.grasp_success_count}",
                    flush=True,
                )
                vx, yaw = 0.0, 0.0
            elif AUTO_GRASP:
                target_id = (
                    None
                    if self.mission.target is None
                    else self.mission.target.obj_id
                )
                self.mission.notify_task_done(success=True)
                print(
                    f"[nav] t={sim_time:.2f}s {self.mission.state} "
                    f"target={target_id} done -> next "
                    f"visited={self.mission.visited_count} "
                    f"grasp_success={self.mission.grasp_success_count}",
                    flush=True,
                )
                vx, yaw = 0.0, 0.0

        if DEBUG and (
            self._step % 50 == 0 or self.mission.state != self._last_state
        ):
            target = self.mission.target
            print(
                f"[solution] t={sim_time:6.2f}s state={self.mission.state:16s} "
                f"target={None if target is None else target.obj_id} "
                f"age={None if target is None else round(target.age, 2)} "
                f"dist={None if target is None else round((target.xy_base[0]**2 + target.xy_base[1]**2)**0.5, 2)} "
                f"det={len(observations)} msg={len(self.detection_message['detections'])} "
                f"prior={self.mission.search_prior_id} "
                f"fair={int(self.mission.fairness_due)} "
                f"visited={self.mission.visited_count} "
                f"grasp_success={self.mission.grasp_success_count} "
                f"score={current_score} cmd=({vx:.2f},{yaw:.2f})",
                flush=True,
            )
            self._last_state = self.mission.state

        action = self.controller.step(
            obs["proprio"],
            (vx, 0.0, yaw),
            self.select_arm_target(obs, current_score),
        )
        return {
            "action": action.tolist(),
            "giveup": False,
            "perception": self.detection_message,
        }
