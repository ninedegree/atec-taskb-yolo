"""Stage 3: several object tracks with ids that survive a short absence.

Association is greedy nearest-neighbor in the odometry world frame. A track
becomes confirmed after three consecutive hits. A confirmed track that stays
unseen becomes memorized, and is deleted after the memory window. Measurements
on the drop zone, including its wall, never become object tracks. The drop
goal is the public bin center in the current body frame and is not a track.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from demo.perception.stage0_frames.frames import Odometer, project_base_points
from demo.perception.stage1_detect.detect import (
    Target,
    detect_candidates,
    observation_from_snapshot,
    projection_is_on_yellow,
)
from taskb_student.constants import CONTROL_DT, TARGET_CENTER

ASSOCIATE_GATE_M = 0.25
CONFIRM_HITS = 3
SHORT_HOLD_S = 0.5
MEMORY_S = 50.0
# Object spawns stay at least 2 m from the public center. The wall is at 1 m.
DROP_EXCLUDE_RADIUS_M = 1.5
_OVERLAY_COLORS = ((220, 30, 30), (20, 140, 40), (30, 90, 220), (230, 140, 20))


@dataclass(frozen=True)
class DropGoal:
    """One navigation point for the delivery trip. It has no object id."""

    xyz_base: np.ndarray
    xyz_world: np.ndarray
    bearing_rad: float
    range_m: float


@dataclass
class _Track:
    track_id: int
    xyz_world: np.ndarray
    source: str
    confidence: float
    point_count: int
    seen_count: int
    consecutive: int
    last_seen_s: float
    status: str
    class_name: str = "unknown"


class MultiTargetTracker:
    """Track object candidates. The drop goal is queried separately."""

    def __init__(self):
        self.odometer = Odometer()
        self.reset()

    def reset(self):
        self.odometer.reset()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._time = 0.0
        self.current_bins: list[Target] = []

    def update(self, obs, dt: float = CONTROL_DT) -> list[Target]:
        detections = detect_candidates(obs)
        return self.update_detections(obs["proprio"], detections, dt)

    def update_detections(self, proprio, detections: list[Target], dt: float = CONTROL_DT) -> list[Target]:
        if dt <= 0.0 or not np.isfinite(dt):
            raise ValueError("Tracker dt must be a positive finite number of seconds.")
        self._time += float(dt)
        self.odometer.update(proprio, dt)
        detections, worlds = self._object_detections(detections)
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        pairs = []
        for detection_index, world in enumerate(worlds):
            for track_index, track in enumerate(self._tracks):
                distance = float(np.hypot(world[0] - track.xyz_world[0], world[1] - track.xyz_world[1]))
                if distance <= ASSOCIATE_GATE_M:
                    pairs.append((distance, detection_index, track_index))
        for _, detection_index, track_index in sorted(pairs):
            if detection_index in used_detections or track_index in used_tracks:
                continue
            used_detections.add(detection_index)
            used_tracks.add(track_index)
            self._assign(self._tracks[track_index], detections[detection_index], worlds[detection_index])
        for track_index, track in enumerate(self._tracks):
            if track_index not in used_tracks and track.status == "tentative":
                track.consecutive = 0
        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                self._spawn(detection, worlds[detection_index])
        for track in self._tracks:
            age = self._time - track.last_seen_s
            if track.status == "confirmed" and age > SHORT_HOLD_S:
                track.status = "memorized"
        self._tracks = [track for track in self._tracks if self._keep(track)]
        return self.tracks()

    def tracks(self) -> list[Target]:
        exported = []
        for track in self._tracks:
            body = self.odometer.world_to_base(track.xyz_world)[0]
            confidence = float(track.confidence)
            if track.status == "memorized":
                confidence *= max(0.0, 1.0 - (self._time - track.last_seen_s) / MEMORY_S)
            exported.append(Target(
                xyz_base=body.astype(np.float64),
                bearing_rad=float(math.atan2(body[1], body[0])),
                range_m=float(np.hypot(body[0], body[1])),
                confidence=confidence,
                source=track.source,
                class_name=track.class_name,
                point_count=int(track.point_count),
                track_id=int(track.track_id),
                status=track.status,
                age_s=float(self._time - track.last_seen_s),
                seen_count=int(track.seen_count),
                xyz_world=track.xyz_world.astype(np.float64).copy(),
            ))
        exported.sort(key=lambda item: (item.range_m, item.track_id))
        return exported

    def drop_goal(self) -> DropGoal:
        world = np.array([TARGET_CENTER[0], TARGET_CENTER[1], 0.0], dtype=np.float64)
        body = self.odometer.world_to_base(world)[0]
        return DropGoal(
            xyz_base=body.astype(np.float64),
            xyz_world=world,
            bearing_rad=float(math.atan2(body[1], body[0])),
            range_m=float(np.hypot(body[0], body[1])),
        )

    def confirmed(self) -> list[Target]:
        return [item for item in self.tracks() if item.status == "confirmed"]

    def memorized(self) -> list[Target]:
        return [item for item in self.tracks() if item.status == "memorized"]

    def _object_detections(self, detections: list[Target]) -> tuple[list[Target], list[np.ndarray]]:
        kept = []
        worlds = []
        bins = []
        for item in detections:
            world = self.odometer.base_to_world(item.xyz_base)[0]
            if _in_drop_zone(world):
                bins.append(_bin_detection(item, world))
                continue
            kept.append(item)
            worlds.append(world)
        self.current_bins = bins
        return kept, worlds

    def _keep(self, track: _Track) -> bool:
        if _in_drop_zone(track.xyz_world):
            return False
        age = self._time - track.last_seen_s
        limit = SHORT_HOLD_S if track.status == "tentative" else MEMORY_S
        return age <= limit

    def _assign(self, track: _Track, detection: Target, world: np.ndarray):
        track.xyz_world = np.asarray(world, dtype=np.float64).copy()
        track.source = detection.source
        track.class_name = detection.class_name
        track.confidence = detection.confidence
        track.point_count = detection.point_count
        track.seen_count += 1
        track.consecutive += 1
        track.last_seen_s = self._time
        if track.status in ("confirmed", "memorized") or track.consecutive >= CONFIRM_HITS:
            if track.track_id < 0:
                track.track_id = self._next_id
                self._next_id += 1
            track.status = "confirmed"

    def _spawn(self, detection: Target, world: np.ndarray):
        self._tracks.append(_Track(
            track_id=-1,
            xyz_world=np.asarray(world, dtype=np.float64).copy(),
            source=detection.source,
            class_name=detection.class_name,
            confidence=detection.confidence,
            point_count=detection.point_count,
            seen_count=1,
            consecutive=1,
            last_seen_s=self._time,
            status="tentative",
        ))


def _bin_detection(detection: Target, world: np.ndarray) -> Target:
    return Target(
        xyz_base=np.asarray(detection.xyz_base, dtype=np.float64).copy(),
        bearing_rad=float(detection.bearing_rad),
        range_m=float(detection.range_m),
        confidence=float(detection.confidence),
        source=detection.source,
        point_count=int(detection.point_count),
        track_id=-1,
        status="candidate",
        age_s=0.0,
        seen_count=1,
        xyz_world=np.asarray(world, dtype=np.float64).copy(),
    )


def _in_drop_zone(world: np.ndarray) -> bool:
    center = np.asarray(TARGET_CENTER, dtype=np.float64)
    horizontal = float(np.hypot(world[0] - center[0], world[1] - center[1]))
    return horizontal <= DROP_EXCLUDE_RADIUS_M


def assess_snapshot(directory: Path, repeats: int = CONFIRM_HITS) -> tuple[str, str, list[Target]]:
    """Confirm every object visible in one standing snapshot."""
    archive = np.load(directory / "sensors.npz")
    obs = observation_from_snapshot(archive)
    tracker = MultiTargetTracker()
    confirmed = []
    for _ in range(repeats):
        confirmed = tracker.update(obs)
    confirmed = [item for item in confirmed if item.status == "confirmed"]
    if len(confirmed) < 2:
        return "FAIL", f"已确认目标 {len(confirmed)} 个，阶段 2 至少需要 2 个。", confirmed
    missed = []
    visible = 0
    rgb = obs["image"]["head_rgb"]
    intrinsics = obs["image"]["head_intrinsics"]
    image = np.asarray(rgb)
    if image.ndim == 4:
        image = image[0]
    height, width = image.shape[:2]
    for item in confirmed:
        pixels_u, pixels_v, depth_z = project_base_points(
            np.asarray(item.xyz_base, dtype=np.float64).reshape(1, 3), intrinsics,
        )
        in_view = (
            np.isfinite(pixels_u[0] + pixels_v[0] + depth_z[0])
            and depth_z[0] > 0.0
            and 0 <= pixels_u[0] < width
            and 0 <= pixels_v[0] < height
        )
        if not in_view:
            continue
        visible += 1
        yellow = projection_is_on_yellow(item, rgb, intrinsics)
        if yellow < 10 or not (0.5 <= item.range_m <= 5.0):
            missed.append(item.track_id)
    if visible < 2:
        return "FAIL", f"画面内已确认目标 {visible} 个，阶段 2 至少需要 2 个。", confirmed
    again = [item.track_id for item in tracker.update(obs) if item.status == "confirmed"]
    ids = [item.track_id for item in confirmed]
    stable = again == ids
    passed = not missed and stable
    detail = (
        f"confirmed={len(confirmed)} ids={ids} "
        + ", ".join(
            f"#{item.track_id}:{item.range_m:.2f}m/{item.source}" for item in confirmed
        )
        + f"。画面内 {visible} 个。标准：画面内至少 2 个已确认目标落在黄色物体上，再读一帧编号不变。"
    )
    if missed:
        detail += f" 未通过投影或距离的编号：{missed}。"
    if not stable:
        detail += f" 编号从 {ids} 变成 {again}。"
    return ("PASS" if passed else "FAIL"), detail, confirmed


def write_overlay(rgb, tracks: list[Target], intrinsics, path: Path):
    image = np.asarray(rgb)
    if image.ndim == 4:
        image = image[0]
    canvas = Image.fromarray(image[..., :3].astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for item in tracks:
        pixels_u, pixels_v, _ = project_base_points(np.asarray(item.xyz_base, dtype=np.float64).reshape(1, 3), intrinsics)
        center = (float(pixels_u[0]), float(pixels_v[0]))
        color = _OVERLAY_COLORS[(item.track_id - 1) % len(_OVERLAY_COLORS)]
        radius = 14
        draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline=color, width=3)
        draw.text((center[0] + 16, center[1] - 8), str(item.track_id), fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="在一帧停稳快照上检查多目标航迹。")
    parser.add_argument("--snapshot", type=Path, default=Path("runs/sensors"))
    parser.add_argument("--output", type=Path, default=Path("runs/perception/multi_target"))
    args = parser.parse_args(argv)
    if not (args.snapshot / "sensors.npz").is_file():
        print(f"[tracks] status=INCONCLUSIVE 未找到 {args.snapshot / 'sensors.npz'}")
        return 2
    status, detail, tracks = assess_snapshot(args.snapshot)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = np.load(args.snapshot / "sensors.npz")
    if tracks:
        write_overlay(archive["image_head_rgb"], tracks, archive["image_head_intrinsics"], args.output / "tracks_overlay.png")
        (args.output / "tracks.json").write_text(
            json.dumps([item.to_dict() for item in tracks], indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[tracks] overlay={args.output / 'tracks_overlay.png'}")
    print(f"[tracks] status={status} {detail}")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
