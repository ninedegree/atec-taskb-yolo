"""Evaluate one student Task B episode in Isaac Lab."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taskb_student.constants import JOINT_LOWER, JOINT_UPPER, NUM_OBJECTS, TASK_ID
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Task B placement-only exercise, B2+Z1.")
parser.add_argument("--task", default=TASK_ID, choices=[TASK_ID])
parser.add_argument("--num_envs", type=int, default=1, choices=[1])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=0, help="Optional step limit; 0 runs the episode.")
parser.add_argument("--episode-seconds", type=float, default=1200.0, help="Simulation-time limit.")
parser.add_argument("--max-walltime-s", type=float, default=None, help="Optional real wall-clock limit.")
parser.add_argument("--demo-command", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
parser.add_argument("--real-time", action="store_true")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--diagnostics", type=Path, default=None, help="Optional JSONL state trace; never used as policy input.")
parser.add_argument("--sensor-output", type=Path, default=None, help="Save the first ready lidar/camera snapshot for inspection.")
parser.add_argument("--perception-log", type=Path, default=None, help="Write per-tick perception track diagnostics as JSONL.")
parser.add_argument(
    "--navtest",
    action="store_true",
    help=(
        "Test-only navigation loop: despawn reached objects using simulator "
        "truth, report despawn success/failure as the grasp result, and stop at "
        "READY_FOR_PLACE. Never use for submission."
    ),
)
parser.add_argument("--dump-dir", type=Path, default=None, help="Save camera frames for YOLO training.")
parser.add_argument("--yolo-overlay", type=Path, default=None, help="Write an annotated head-camera mp4 with YOLO boxes.")
parser.add_argument("--yolo-show", action="store_true", help="Show the annotated frames in an OpenCV window.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
if args.steps < 0 or args.episode_seconds <= 0 or (args.max_walltime_s is not None and args.max_walltime_s <= 0):
    parser.error("Time limits must be positive; --steps must be nonnegative.")
if args.device != "cpu":
    parser.error("This PhysX-lidar exercise uses --device cpu for pose readback. RGB-D still renders on the GPU.")
# USD must discover the lidar schema before its registry is first initialized.
args.kit_args += " --enable isaacsim.sensors.physx"
app = AppLauncher(args).app


def save_sensor_snapshot(obs, directory):
    import numpy as np
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    buffers = {}
    for group in ("lidar", "image"):
        for name, tensor in obs.get(group, {}).items():
            array = tensor.detach().cpu().numpy()
            buffers[f"{group}_{name}"] = array
            if group == "image" and name.endswith("rgb"):
                Image.fromarray(array[0, ..., :3].astype(np.uint8)).save(directory / f"{name}.png")
    np.savez_compressed(directory / "sensors.npz", **buffers)
    print(f"[Sensors] saved snapshot: {directory}", flush=True)


# Test-only despawn.  The object prim stays alive so scoring/termination can
# still read all 18 object slots; moving it far outside the arena removes it
# from the cameras, lidar and physics contacts.
NAVTEST_PARK_XYZ = (500.0, 500.0, 2.0)
NAVTEST_MATCH_DIST = 0.5


def _navtest_completed_world_xy(env, target):
    """Approximate the completed object's world XY from robot truth + target."""

    robot = env.unwrapped.scene["robot"]
    position = robot.data.root_pos_w[0].detach().cpu()
    quat = robot.data.root_quat_w[0].detach().cpu()
    px, py = float(position[0]), float(position[1])
    w, x, y, z = (float(value) for value in quat)
    yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    bx, by = target.xy_base
    return (
        px + math.cos(yaw) * bx - math.sin(yaw) * by,
        py + math.sin(yaw) * bx + math.cos(yaw) * by,
    )


def _navtest_despawn(env, target, removed, step, sim_time):
    """Move one completed object far outside the arena and zero its velocity.

    This uses simulator truth and is permitted only for the test runner.  It
    does not clean duplicate navigation tracks; the caller records the
    visited/unique-despawn mismatch for later analysis.
    """

    import torch

    scene = env.unwrapped.scene
    world_xy = _navtest_completed_world_xy(env, target)
    best_index = None
    best_dist = float("inf")
    for index in range(1, NUM_OBJECTS + 1):
        if index in removed:
            continue
        position = scene[f"object_{index}"].data.root_pos_w[0].detach().cpu()
        distance = math.hypot(
            float(position[0]) - world_xy[0],
            float(position[1]) - world_xy[1],
        )
        if distance < best_dist:
            best_index = index
            best_dist = distance

    if best_index is None or best_dist > NAVTEST_MATCH_DIST:
        print(
            f"[navtest] WARNING t={sim_time:.2f}s step={step} "
            f"visited target={target.obj_id} has no unremoved object within "
            f"{NAVTEST_MATCH_DIST:.2f} m (nearest={best_index}, "
            f"distance={best_dist:.2f} m)",
            flush=True,
        )
        return None

    asset = scene[f"object_{best_index}"]
    # Keep despawned objects separated so they cannot pile up and inject
    # artificial contact forces into the physics scene.
    parked = torch.tensor(
        [[
            NAVTEST_PARK_XYZ[0] + 2.0 * best_index,
            NAVTEST_PARK_XYZ[1],
            NAVTEST_PARK_XYZ[2],
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]],
        dtype=torch.float32,
        device=asset.device,
    )
    asset.write_root_state_to_sim(parked)
    removed.add(best_index)
    print(
        f"[navtest] despawn object_{best_index} t={sim_time:.2f}s step={step} "
        f"target={target.obj_id} distance={best_dist:.2f} m "
        f"unique_removed={len(removed)}",
        flush=True,
    )
    return best_index


def play():
    import gymnasium as gym
    import torch

    import taskb_student.registration  # noqa: F401
    from taskb_student.env_cfg import TaskBEnvCfg
    import demo.solution as solution_module

    if args.navtest:
        # Keep the fake grasp handoff under runner control: objects are
        # auto-completed, but READY_FOR_PLACE is held for the final check.
        solution_module.AUTO_GRASP = False
        if solution_module.SINGLE_OBJECT:
            parser.error("--navtest is incompatible with TASKB_SINGLE_OBJECT=1")

    cfg = TaskBEnvCfg(seed=args.seed)
    cfg.sim.device = args.device
    cfg.episode_length_s = args.episode_seconds
    cfg.configure_cameras(args.enable_cameras)
    solution = solution_module.AlgSolution(command=tuple(args.demo_command))
    env = gym.make(args.task, cfg=cfg)
    env.unwrapped._student_debug_sensors = args.debug
    diagnostics = None
    perception_log = None
    overlay_writer = None
    yolo_model = None
    if args.yolo_overlay is not None or args.yolo_show:
        import cv2
        import numpy as np
        from ultralytics import YOLO

        yolo_model = YOLO(str(Path(__file__).resolve().parents[1] / "weights" / "best.pt"))
        if args.yolo_overlay is not None:
            args.yolo_overlay.parent.mkdir(parents=True, exist_ok=True)
            overlay_writer = cv2.VideoWriter(
                str(args.yolo_overlay), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480)
            )
    try:
        obs, _ = env.reset(seed=args.seed)
        solution.reset()
        score = 0.0
        step = 0
        started = time.monotonic()
        low = torch.tensor(JOINT_LOWER, device=env.unwrapped.device)
        high = torch.tensor(JOINT_UPPER, device=env.unwrapped.device)
        dt = env.unwrapped.step_dt
        reason = "simulation_closed"
        sensor_snapshot_saved = False
        start_position = env.unwrapped.scene["robot"].data.root_pos_w[0, :2].clone()
        navtest_removed: set[int] = set()
        navtest_decisions = 0
        navtest_despawn_failures = 0
        if args.diagnostics is not None:
            args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
            diagnostics = args.diagnostics.open("w", encoding="utf-8")
        if args.perception_log is not None:
            args.perception_log.parent.mkdir(parents=True, exist_ok=True)
            perception_log = args.perception_log.open("w", encoding="utf-8")
        camera_seq = 0
        camera_hash = None
        while app.is_running():
            tick = time.monotonic()
            if args.max_walltime_s is not None and tick - started >= args.max_walltime_s:
                reason = "wall_clock_limit"
                break
            with torch.inference_mode():
                response = solution.predicts(obs, score)
                if response.get("giveup", False):
                    reason = "solution_giveup"
                    break
                if perception_log is not None:
                    image = obs.get("image", {}).get("head_rgb")
                    if image is not None:
                        sample = image.detach().cpu()[0, ::16, ::16, :3].numpy()
                        digest = hashlib.blake2b(
                            sample.tobytes(), digest_size=8
                        ).hexdigest()
                        if digest != camera_hash:
                            camera_hash = digest
                            camera_seq += 1
                    target = solution.mission.target
                    record = {
                        "t": round((step + 1) * dt, 3),
                        "step": step + 1,
                        "state": solution.mission.state,
                        "target": None if target is None else int(target.obj_id),
                        "target_age": (
                            None if target is None else round(float(target.age), 3)
                        ),
                        "target_source": (
                            None if target is None else target.source_id
                        ),
                        "visited": int(solution.mission.visited_count),
                        "grasp_success": int(
                            solution.mission.grasp_success_count
                        ),
                        "camera_seq": camera_seq,
                        "detections": [
                            {
                                "id": item.get("track_id"),
                                "range": round(float(item["range"]), 3),
                                "x": round(float(item["xy_base"][0]), 3),
                                "y": round(float(item["xy_base"][1]), 3),
                                "conf": round(float(item["confidence"]), 3),
                                "bin": bool(item.get("is_bin", False)),
                            }
                            for item in solution.detection_message["detections"]
                        ],
                        "tracks": [
                            {
                                "id": int(item.track_id),
                                "status": item.status,
                                "age": round(float(item.age_s), 3),
                                "seen": int(item.seen_count),
                                "range": round(float(item.range_m), 3),
                                "x": round(float(item.xyz_base[0]), 3),
                                "y": round(float(item.xyz_base[1]), 3),
                                "source": item.source,
                            }
                            for item in solution.perception.tracks()
                        ],
                    }
                    perception_log.write(json.dumps(record) + "\n")
                    if (step + 1) % 100 == 0:
                        perception_log.flush()
                if args.navtest:
                    if solution.mission.state == "READY_FOR_GRASP":
                        # Truth-based test handoff: only a successful despawn
                        # counts as a grasp success.  The solution consumes the
                        # result on the next control tick.
                        navtest_decisions += 1
                        target = solution.mission.target
                        if target is None or target.is_bin:
                            navtest_despawn_failures += 1
                            print(
                                f"[navtest] WARNING t={step * dt:.2f}s "
                                f"READY_FOR_GRASP without an object target",
                                flush=True,
                            )
                            solution.set_grasp_result(False)
                        else:
                            removed_index = _navtest_despawn(
                                env,
                                target,
                                navtest_removed,
                                step,
                                step * dt,
                            )
                            grasp_ok = removed_index is not None
                            if not grasp_ok:
                                navtest_despawn_failures += 1
                            solution.set_grasp_result(grasp_ok)
                            print(
                                f"[navtest] grasp_result t={step * dt:.2f}s "
                                f"target={target.obj_id} success={grasp_ok} "
                                f"unique_removed={len(navtest_removed)} "
                                f"grasp_success_before={solution.mission.grasp_success_count}",
                                flush=True,
                            )
                    if solution.mission.state == "READY_FOR_PLACE":
                        # Keep the final navigation pose for the placement side.
                        reason = "navtest_ready_for_place"
                        break
                action = torch.as_tensor(response["action"], dtype=torch.float32, device=env.unwrapped.device)
                if action.numel() != 19 or not torch.isfinite(action).all():
                    raise ValueError("Solution must return 19 finite absolute joint targets, in radians.")
                action = torch.clamp(action.reshape(1, 19), low, high)
                obs, reward, terminated, truncated, _ = env.step(action)
                # RewardManager multiplies rewards by dt; remove it exactly once for integer points.
                increment = float(reward[0].item()) / dt
                score += increment
            step += 1
            state = obs["proprio"]
            root = env.unwrapped.scene["robot"].data.root_pos_w[0]
            root_position = root.detach().cpu().tolist()
            drift = float(torch.linalg.vector_norm(root[:2] - start_position).item())
            arm_actual = state["joint_pos"][0, 12:]
            arm_error = float((arm_actual - action[0, 12:]).abs().max().item())
            arm_speed = float(state["joint_vel"][0, 12:].abs().max().item())
            gravity_z = float(state["projected_gravity"][0, 2].item())
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -gravity_z))))
            if args.sensor_output is not None and not sensor_snapshot_saved and step >= 10:
                images_ready = not args.enable_cameras or all(
                    bool(obs["image"][name].any()) for name in ("head_rgb", "ee_rgb")
                )
                if bool(obs["lidar"]["ready"].all()) and images_ready:
                    save_sensor_snapshot(obs, args.sensor_output)
                    sensor_snapshot_saved = True
            if args.dump_dir is not None and step >= 10 and step % 25 == 0:
                from PIL import Image, ImageDraw
                directory = args.dump_dir / f"seed{args.seed}"
                directory.mkdir(parents=True, exist_ok=True)
                rgb = obs["image"]["head_rgb"][0].detach().cpu().numpy().astype("uint8")[..., :3]
                Image.fromarray(rgb).save(directory / f"{step:06d}.jpg", quality=95)
                depth = obs["image"]["head_depth"][0].detach().cpu().numpy()[..., 0]
                __import__("numpy").save(directory / f"{step:06d}_depth.npy", depth)
                print(f"[dump] step={step} n={len(list(directory.glob('*.jpg')))}", flush=True)
            if (overlay_writer is not None or args.yolo_show) and step % 5 == 0:
                frame = obs["image"]["head_rgb"][0].detach().cpu().numpy()[..., :3].astype("uint8")
                result = yolo_model(np.ascontiguousarray(frame[..., ::-1]), conf=0.25, verbose=False)[0]
                annotated = result.plot()
                if overlay_writer is not None:
                    overlay_writer.write(annotated)
                if args.yolo_show:
                    cv2.imshow("YOLO", annotated)
                    cv2.waitKey(1)
            if diagnostics is not None:
                diagnostics.write(json.dumps({
                    "step": step, "sim_time": step * dt, "wall_time": time.monotonic() - started,
                    "score": score, "root_position": root_position, "xy_drift": drift,
                    "map_pose": [
                        round(float(solution.mission.frame.x), 4),
                        round(float(solution.mission.frame.y), 4),
                        round(float(solution.mission.frame.yaw), 4),
                    ],
                    "tilt_deg": tilt_deg, "arm_error": arm_error, "arm_speed": arm_speed,
                    "joint_positions": state["joint_pos"][0].detach().cpu().tolist(),
                    "joint_targets": action[0].detach().cpu().tolist(),
                    "terminated": bool(terminated[0]), "truncated": bool(truncated[0]),
                }) + "\n")
            if increment > 0.5 or (args.debug and step % 50 == 0):
                print(f"[TaskB] step={step} score={score:.0f}/{NUM_OBJECTS} "
                      f"sim={step * dt:.2f}s wall={time.monotonic() - started:.2f}s "
                      f"root_z={root_position[2]:.3f} drift={drift:.3f} tilt={tilt_deg:.1f}deg "
                      f"arm_error={arm_error:.4f} arm_speed={arm_speed:.3f}", flush=True)
                if args.debug:
                    lidar = obs["lidar"]
                    print(f"[Sensors] lidar={tuple(lidar['ranges'].shape)} "
                          f"ready={bool(lidar['ready'].all())} hits={int(lidar['hit_mask'].sum())} "
                          f"images={list(obs.get('image', {}))}", flush=True)
            if bool(terminated[0]) or bool(truncated[0]):
                reason = "environment_termination_or_timeout"
                break
            if args.steps and step >= args.steps:
                reason = "step_limit"
                break
            if args.real_time:
                remaining = dt - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
        print(f"[TaskB] final_score={score:.0f}/{NUM_OBJECTS} sim={step * dt:.2f}s "
              f"wall={time.monotonic() - started:.2f}s stop={reason}", flush=True)
        if args.navtest:
            unique_removed = len(navtest_removed)
            visited_count = solution.mission.visited_count
            grasp_count = solution.mission.grasp_success_count
            navtest_ok = (
                reason == "navtest_ready_for_place"
                and grasp_count >= NUM_OBJECTS
            )
            if navtest_ok:
                result = "PASS"
            elif reason in ("step_limit", "wall_clock_limit", "simulation_closed"):
                result = "INCOMPLETE"
            else:
                result = "FAIL"
            print(
                f"[navtest] result={result} "
                f"visited_count={visited_count} "
                f"grasp_success={grasp_count} "
                f"unique_despawned={unique_removed} "
                f"decisions={navtest_decisions} "
                f"despawn_failures={navtest_despawn_failures} "
                f"state={solution.mission.state}",
                flush=True,
            )
            if unique_removed != grasp_count:
                print(
                    "[navtest] WARNING unique_despawned and grasp_success "
                    "differ; test handoff is inconsistent.",
                    flush=True,
                )
            if visited_count != grasp_count:
                print(
                    "[navtest] NOTE visited_count differs from grasp_success; "
                    "only grasp_success is used for the bucket decision.",
                    flush=True,
                )
    finally:
        if diagnostics is not None:
            diagnostics.close()
        if perception_log is not None:
            perception_log.flush()
            perception_log.close()
        if overlay_writer is not None:
            overlay_writer.release()
        env.close()


if __name__ == "__main__":
    try:
        play()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False)
