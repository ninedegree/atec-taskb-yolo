# Navigation-only truth despawn test

This test mode exists only to validate the navigation loop. It is not part of
the submitted policy and must never be enabled for evaluation.

## Run

```bash
bash scripts/run_gui_test.sh --seconds 600 --navtest --fast --debug
```

The runner attempts a truth-based despawn at `READY_FOR_GRASP` **before**
reporting the grasp result. A successful despawn is a grasp success; a warning
with no removable object is a grasp failure. Only successes increment
`grasp_success_count`. The runner stops at `READY_FOR_PLACE` so the placement
side sees the final navigation pose. `GO_BIN` is triggered by 18 grasp
successes, not by 18 visited navigation tracks.

`--navtest` forces `TASKB_AUTO_GRASP=0`, so the runner supplies the result with
`set_grasp_result(True/False)`.

## Despawn behavior

The object prim is kept alive so the environment can still read all 18 object
slots. Only its state changes:

- root pose is moved far outside the arena (around `(500, 500, 2)`, separated
  per object so despawned bodies cannot pile up);
- linear and angular velocity are zeroed.

The nearest unremoved object must be within `0.5 m` of the target estimate.
Otherwise the attempt is reported as a grasp failure; no scene object is moved.

This is a test-only scene mutation. `demo/solution.py` does not read truth and
does not mutate the scene.

## Known limitation: duplicate tracks are not cleaned

`visited_count` counts navigation `obj_id`s, not physical objects. If one
physical object already has two tracks (for example, a perception ID split
larger than `duplicate_gate`), the first grasp can remove the object and the
second track will fail its despawn. The failure does not increment
`grasp_success_count`; the target is marked attempted/cooldown. The stale track
is not physically cleaned by this test mode.

This mode deliberately does **not** bind tracks to true objects or clean those
duplicates. The runner prints all counters:

```text
[navtest] result=... visited_count=N grasp_success=G unique_despawned=M ...
```

If `G != M`, the test handoff is inconsistent. `visited_count` may legitimately
exceed `grasp_success` because empty tracks are rejected.

`result=PASS` only when navigation reaches `READY_FOR_PLACE` with
`grasp_success_count >= 18`. A run stopped by `--steps`, wall-clock limit, or a
closed simulation is reported as `INCOMPLETE`. Other early termination is
`FAIL`.
