# Navigation tracking layer

抓取侧对接请先阅读 [GRASP_INTERFACE.md](GRASP_INTERFACE.md)：它定义了
`READY_FOR_GRASP` / `READY_FOR_PLACE`、目标快照字段和
`set_grasp_result()` 的时序。本文只描述导航内部设计。

This package implements the navigation mission-memory and offline control
layer:

- `MapFrame`: local map frame initialized at the robot start pose.
- `TargetMap`: static target tracks stored in the local map frame.
- Base-frame observations are transformed into the map frame.
- Targets are projected back into the current body frame for control.
- Each control step merges newly perceived targets and immediately selects a
  usable target; navigation does not wait for a full 360-degree target census.
- A stable `source_id` is used first. Two differing IDs within
  `duplicate_gate` (default 0.25 m) are merged as the same static object; this
  is below the task's 0.4 m object spacing.
- The bucket is a target (`is_bin=True`), not a pose anchor. When the public
  task center is configured, `is_bin` detections update that fixed target and
  cannot move it to the detected bucket wall. Its confidence and position do
  not decay with perception age.
- `rebase_translation()` moves the map origin to the current robot position,
  keeps the map axes, and translates every retained track. Confidence and
  timestamps are not changed.
- `ScanSchedule` provides short in-place scan steps for local acquisition and
  reacquisition. It is not a one-shot mapping pass.
- `DwaController` is the default local planner. It consumes base-frame
  `ObstaclePoint` samples (or raw `obs["lidar"]` when the optional obstacle
  field is empty) and returns `(vx, yaw_rate, status)`. The final 1.2 m uses a
  small `GotoController` for precise stopping; DWA owns the transit/avoidance.
  For the bin, the final `bin_final_goto_dist` (default 2.6 m) also switches to
  `GotoController`, because the bin wall otherwise traps DWA short of the
  target.
- `GotoController` remains available as a simple base-frame fallback planner for
  offline comparison. It stops around 0.47 m from an object by default and
  slows within 1.5 m. The bin uses `bin_standoff` (default 1.6 m), keeping the
  body clear of the 1.0 m-radius wall.
- `MissionController` wires local scan, continuous target addition, a
  single-target `APPROACH` lock, DWA/waypoint approach, settle, visited
  counting, the bucket-trip behavior, `SEARCH`, and `DONE` into a state machine.
- `visited_count` counts unique non-bin navigation targets after the grasp side
  calls `notify_task_done(success=True)`. It is not the task-completion count:
  the 18th visited target does not trigger the bucket trip.
- `grasp_success_count` counts successful object grasps only. Reaching 18
  successful grasps triggers the bucket trip; a failed grasp leaves the count
  unchanged and temporarily rejects that target until it is observed again.
  A completed bucket placement transitions to `DONE` only with 18 successes.
- Coarse or stale tracks are search priors only. A target is fresh for an
  immediate `APPROACH` only when it was observed within `lost_timeout_s`
  (default 3 s), or is close enough for blind homing. After `SCAN`, `SEARCH`
  moves along the last target bearing; it never promotes a stale track back to
  `APPROACH` before it is re-observed.
- Nearest-first has a bounded fairness exception. After every
  `fairness_interval` (default 4) successful object grasps, the next `SCAN`
  prefers the oldest pending target whose distance is in
  `[fair_min_dist, fair_max_dist]` (defaults 2.5–3.5 m). Re-observation
  refreshes `last_seen` but never resets
  `first_seen`, so a newly seen nearby target cannot indefinitely outrank an
  older far target. A stale or coarse fair target is searched from
  `coarse_standoff`; search failure marks it attempted and temporarily rejects
  it.
- `initial_yaw_deg` optionally performs a one-time CCW in-place rotation before
  acquisition. The production solution sets it to 45°; the offline default is
  0°. Translation is zero during this rotation.
- `PerceptionAdapter` validates the perception payload and converts base/world/
  polar detections into `TargetObservation`. The payload contract is documented
  in `docs/perception_contract.md`.
- `ObstaclePoint` and the optional `obstacles` payload field feed `DwaController`.
  Raw `obs["lidar"]` is used as a fallback when no cleaned obstacle set is
  supplied. The Goto fallback does not avoid obstacles.

Usage:

```python
from demo.navigation import MapFrame, TargetMap, TargetObservation

frame = MapFrame()
targets = TargetMap(gate=0.7, duplicate_gate=0.25, decay_s=10.0, alpha=1.0)

# Each control step:
frame.update(obs["proprio"], dt=0.02)
observations = [
    TargetObservation(
        xy_base=(x, y),
        z=z,
        cls="sugar_box",
        conf=0.8,
        is_bin=False,
        stamp=sim_time,
        source_id=track_id,
    )
]
targets.update(observations, sim_time, frame)
# Targets that appear later are added by this same call; no bootstrap census
# is required.

# Navigation consumes a base-frame target.  Missing-target policy in the
# mission layer is: 360-degree SCAN, then SEARCH; coarse is only a search
# prior, not an APPROACH goal.
target = targets.select_next(
    frame, sim_time, include_bin=False, allow_coarse=True
)
if target is not None:
    print(target.xy_base, target.coarse, target.status)

# Mark mission state explicitly.
targets.mark_active(target.obj_id)
targets.mark_visited(target.obj_id)   # after successful grasp/place
# targets.mark_failed(target.obj_id)  # after abandoning a target
# targets.mark_attempted(target.obj_id)  # retry counting

# At a stationary task point:
targets.rebase_translation(frame)
```

Local acquisition / reacquisition scan:

```python
from demo.navigation import ScanSchedule

scan = ScanSchedule(step_deg=60.0, yaw_rate=0.4, settle_s=0.3, max_steps=6)
vx, yaw = scan.step(dt)
# Stop the scan as soon as a usable target is selected.  The scan is only a
# fallback when no target is currently usable; it is not a mapping sweep.
```

Perception payload conversion:

```python
from demo.navigation import PerceptionAdapter

adapter = PerceptionAdapter(frame)
observations = adapter.convert(perception_payload, now=sim_time)
targets.update(observations, sim_time, frame)
```

The adapter accepts `frame_id="base"` or `"world"`, `track_id`, confidence,
`is_bin`, `z_semantics`, and `range`/`bearing` fallback.  See
`docs/perception_contract.md` for the full contract.

Optional cleaned obstacles can be converted separately and passed to the
mission layer:

```python
from demo.navigation import ObstaclePoint

obstacles = adapter.convert_obstacles(perception_payload, now=sim_time)
vx, yaw = mission.update(
    obs, observations, sim_time, dt=0.02, obstacles=obstacles
)
```

`DwaController` consumes this set for obstacle avoidance.  If the set is empty,
the adapter extracts obstacle points from raw `obs["lidar"]`.  The Goto
fallback only stores the set and does not avoid obstacles.

Offline mission loop:

```python
from demo.navigation import MissionController, TASK_BIN_CENTER_MAP

mission = MissionController(bin_center=TASK_BIN_CENTER_MAP, initial_yaw_deg=45.0)
while running:
    vx, yaw = mission.update(obs, observations, sim_time, dt=0.02)
    # feed (vx, 0, yaw) to LowLevelController
    if mission.state == "READY_FOR_GRASP":
        ...  # arm handoff + grasp side
        mission.notify_task_done(success=True)
    if mission.state == "READY_FOR_PLACE":
        ...  # placement side
        mission.notify_task_done(success=True)  # -> DONE after 18 grasps
```

The mission scans 6 × 60° in place, then enters `SEARCH` if no fresh target
exists. `SEARCH` moves toward the selected prior from `coarse_standoff`;
arrival or timeout marks that prior attempted and temporarily rejects it.
Every fourth successful grasp first checks the oldest pending target between
2.5 and 3.5 m away, so a previously seen far target cannot be starved forever
by newer detections without sending the robot after an excessively distant
target. The production solution also turns 45° CCW in place before the first
acquisition and switches to `GotoController` for the final bin approach. There
is no global area-coverage planner yet.

The bucket can be retrieved separately:

```python
bin_target = mission.targets.get_bin(mission.frame, sim_time)
```

`get_bin` only returns a target projection; it never corrects the robot pose.
`rebase_translation` does not reset confidence or `last_seen`.

