"""Static-target tracking in a local map frame.

Design:
  * target positions are stored in the local map frame;
  * the robot pose is dead-reckoned in the same frame;
  * a base-frame observation is transformed into map coordinates;
  * observations are associated to tracks by stable source ID first, then by a
    position gate;
  * a small duplicate gate merges split IDs that clearly describe the same
    static object, without merging two objects at the task's 0.4 m spacing;
  * when a target is not observed, its map position is unchanged and its
    position confidence decays linearly to zero over ``decay_s`` seconds;
  * confidence controls position trust, not whether an unvisited object still
    belongs to the mission.  Confirmed pending targets remain selectable as
    coarse waypoints even after confidence reaches zero;
  * ``first_seen`` records when a track first appeared and is not refreshed by
    later observations.  ``select_oldest_pending()`` uses it for bounded
    starvation fairness; it is not a global/field localization claim;
  * the bucket is just a target with ``is_bin=True``.  This module does not
    use it as a pose anchor.  When a fixed public bucket center is configured,
    every ``is_bin`` observation updates that fixed target and cannot move it
    to the detected bucket wall;
  * ``rebase_translation()`` moves the map origin to the current robot
    position without rotating the map axes, and translates every retained
    track by the same offset.  Confidence and timestamps, including
    ``first_seen``, are unchanged.

No global truth, object state, or simulator pose is read here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional

from .map_frame import MapFrame


@dataclass
class TargetObservation:
    """One perception result in the current body frame."""

    xy_base: tuple[float, float]
    z: float = 0.0
    cls: str = "unknown"
    conf: float = 1.0
    is_bin: bool = False
    stamp: float = 0.0
    source_id: Optional[int] = None


@dataclass
class TargetTrack:
    """A static target estimate in the local map frame."""

    obj_id: int
    x: float
    y: float
    z: float = 0.0
    cls: str = "unknown"
    is_bin: bool = False
    last_conf: float = 1.0
    last_seen: float = 0.0
    first_seen: float = 0.0
    hits: int = 1
    confirmed: bool = False
    collected: bool = False
    status: str = "pending"  # pending | active | visited | failed
    attempts: int = 0
    source_id: Optional[int] = None

    def age(self, now: float) -> float:
        return max(0.0, float(now) - self.last_seen)

    def confidence(self, now: float, decay_s: float) -> float:
        if decay_s <= 0.0:
            return max(0.0, min(1.0, self.last_conf))
        age = self.age(now)
        factor = max(0.0, 1.0 - age / float(decay_s))
        return max(0.0, min(1.0, self.last_conf * factor))

    @property
    def selectable(self) -> bool:
        return (
            self.confirmed
            and not self.collected
            and self.status in ("pending", "active")
        )


@dataclass(frozen=True)
class BaseTarget:
    """A target projected into the current body frame."""

    obj_id: int
    xy_base: tuple[float, float]
    z: float
    cls: str
    conf: float
    is_bin: bool
    age: float
    status: str = "pending"
    coarse: bool = False
    source_id: Optional[int] = None
    first_seen: float = 0.0


class TargetMap:
    """Map-frame target tracks with gating, mission status, and rebasing.

    Parameters
    ----------
    gate:
        Maximum map-frame distance for associating an observation with an
        existing track when one side has no stable source ID.
    duplicate_gate:
        Maximum distance for treating two differing stable IDs as the same
        static object.  This is deliberately smaller than the task's minimum
        0.4 m object spacing so adjacent real objects are not merged.
    decay_s:
        Linear position-confidence decay horizon.  At ``age == decay_s``
        confidence is zero.  The reference framework uses 10 s for its coast
        window.
    min_conf:
        Confidence below which a target is considered a coarse waypoint.
    alpha:
        Measurement update gain.  ``1.0`` uses the new observation directly;
        lower values smooth jitter.
    max_age:
        Age after which unconfirmed, visited, or failed tracks are removed.
        Confirmed pending/active tracks are retained even when their position
        confidence reaches zero, so every discovered object can still be
        visited.
    max_attempts:
        Attempt count at which ``mark_attempted()`` moves a track to failed.
    """

    def __init__(
        self,
        gate: float = 0.7,
        decay_s: float = 10.0,
        min_conf: float = 0.2,
        alpha: float = 1.0,
        max_age: Optional[float] = None,
        max_attempts: int = 2,
        duplicate_gate: float = 0.25,
    ):
        if gate <= 0.0:
            raise ValueError("gate must be positive.")
        if duplicate_gate <= 0.0:
            raise ValueError("duplicate_gate must be positive.")
        if duplicate_gate > gate:
            raise ValueError("duplicate_gate must not exceed gate.")
        if decay_s <= 0.0:
            raise ValueError("decay_s must be positive.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1].")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self.gate = float(gate)
        self.duplicate_gate = float(duplicate_gate)
        self.decay_s = float(decay_s)
        self.min_conf = float(min_conf)
        self.alpha = float(alpha)
        self.max_age = float(2.0 * decay_s if max_age is None else max_age)
        self.max_attempts = int(max_attempts)
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, TargetTrack] = {}
        self._next_id = 0
        self._bin_center: Optional[tuple[float, float]] = None

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def tracks(self) -> tuple[TargetTrack, ...]:
        return tuple(self._tracks.values())

    @property
    def pending(self) -> tuple[TargetTrack, ...]:
        """Confirmed, unvisited targets, including zero-confidence ones."""

        return tuple(t for t in self._tracks.values() if t.selectable)

    def _new_id(self) -> int:
        obj_id = self._next_id
        self._next_id += 1
        return obj_id

    def set_bin_center(
        self,
        xy_map: tuple[float, float],
        conf: float = 1.0,
        stamp: float = 0.0,
    ) -> TargetTrack:
        """Pin the bucket target to the public task center.

        The task publishes the bucket center as a constant, while perception
        sees the bucket wall.  Once this center is configured, ``is_bin``
        observations are snapped here instead of moving the target to the
        wall.  The target remains an ordinary mission target, not a pose
        anchor.
        """

        x, y = float(xy_map[0]), float(xy_map[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("bin center must be finite.")
        self._bin_center = (x, y)
        confidence = max(0.0, min(1.0, float(conf)))

        bins = [
            track
            for track in self._tracks.values()
            if track.is_bin and not track.collected
        ]
        if not bins:
            track = TargetTrack(
                obj_id=self._new_id(),
                x=x,
                y=y,
                z=0.0,
                cls="bin",
                is_bin=True,
                last_conf=confidence,
                last_seen=float(stamp),
                first_seen=float(stamp),
                hits=1,
                confirmed=True,
                status="pending",
                source_id=None,
            )
            self._tracks[track.obj_id] = track
            return track

        # Keep one canonical bucket track even if the first detections were
        # made before the fixed center was configured.
        track = bins[0]
        track.x = x
        track.y = y
        track.last_conf = max(track.last_conf, confidence)
        track.confirmed = True
        if track.status not in ("active", "pending"):
            track.status = "pending"
        for other in bins[1:]:
            if other.status == "active":
                track.status = "active"
            self._tracks.pop(other.obj_id, None)
        return track

    def _already_used_near(
        self,
        mx: float,
        my: float,
        is_bin: bool,
        used: set[int],
    ) -> bool:
        """Reject a same-frame duplicate before it creates a second track."""

        for obj_id in used:
            track = self._tracks.get(obj_id)
            if track is None or track.is_bin != is_bin:
                continue
            if math.hypot(track.x - mx, track.y - my) <= self.duplicate_gate:
                return True
        return False

    def _find_match(
        self,
        mx: float,
        my: float,
        is_bin: bool,
        used: set[int],
        source_id: Optional[int] = None,
    ) -> Optional[TargetTrack]:
        # A stable perception ID is authoritative when the contract guarantees
        # it is unique.  If it is absent, fall back to the larger position gate.
        if source_id is not None:
            for track in self._tracks.values():
                if track.obj_id in used:
                    continue
                if track.collected or track.is_bin != is_bin:
                    continue
                if track.status not in ("pending", "active"):
                    continue
                if track.source_id == source_id:
                    return track

        best: Optional[TargetTrack] = None
        best_d = math.inf
        for track in self._tracks.values():
            if track.obj_id in used:
                continue
            if track.collected or track.is_bin != is_bin:
                continue
            if track.status not in ("pending", "active"):
                continue
            # Two different stable IDs normally mean two objects.  Merge them
            # only inside the small duplicate gate, which is below the task's
            # minimum 0.4 m object spacing.
            if (
                source_id is not None
                and track.source_id is not None
                and track.source_id != source_id
            ):
                limit = self.duplicate_gate
            else:
                limit = self.gate
            d = math.hypot(track.x - mx, track.y - my)
            if d <= limit and d < best_d:
                best = track
                best_d = d
        return best

    def update(
        self,
        observations: Iterable[TargetObservation],
        sim_time: float,
        frame: MapFrame,
    ) -> tuple[TargetTrack, ...]:
        """Apply base-frame observations and prune expired tracks."""

        now = float(sim_time)
        used: set[int] = set()

        for obs in observations or ():
            if not math.isfinite(float(obs.xy_base[0])) or not math.isfinite(
                float(obs.xy_base[1])
            ):
                continue
            conf = max(0.0, min(1.0, float(obs.conf)))
            stamp = float(obs.stamp) if float(obs.stamp) > 0.0 else now
            if obs.is_bin and self._bin_center is not None:
                # Perception marks the bucket wall; the task center is fixed.
                mx, my = self._bin_center
            else:
                mx, my = frame.base_to_map(obs.xy_base)

            track = self._find_match(
                mx,
                my,
                bool(obs.is_bin),
                used,
                source_id=obs.source_id,
            )
            if track is None:
                if self._already_used_near(
                    mx, my, bool(obs.is_bin), used
                ):
                    continue
                track = TargetTrack(
                    obj_id=self._new_id(),
                    x=float(mx),
                    y=float(my),
                    z=float(obs.z),
                    cls=str(obs.cls),
                    is_bin=bool(obs.is_bin),
                    last_conf=conf,
                    last_seen=stamp,
                    first_seen=stamp,
                    hits=1,
                    confirmed=conf >= 0.8,
                    status="pending",
                    source_id=obs.source_id,
                )
                self._tracks[track.obj_id] = track
                used.add(track.obj_id)
                continue

            # Ignore out-of-order measurements.
            if stamp + 1e-9 < track.last_seen:
                continue

            used.add(track.obj_id)
            a = self.alpha
            track.x = (1.0 - a) * track.x + a * float(mx)
            track.y = (1.0 - a) * track.y + a * float(my)
            track.z = float(obs.z)
            if obs.cls and obs.cls != "unknown":
                track.cls = str(obs.cls)
            track.last_conf = conf
            track.last_seen = stamp
            track.hits += 1
            if obs.source_id is not None and track.source_id is None:
                track.source_id = obs.source_id
            track.confirmed = (
                track.confirmed or track.hits >= 2 or conf >= 0.8
            )

        self.prune(now)
        return self.tracks

    def prune(self, now: float) -> None:
        """Prune false positives and finished tracks.

        Confirmed pending/active tracks are never removed for age alone: an
        unvisited object must remain in mission memory even if its position
        confidence has decayed to zero.
        """

        now = float(now)
        for obj_id, track in list(self._tracks.items()):
            age = now - track.last_seen
            if track.status in ("visited", "failed"):
                if age > self.max_age:
                    del self._tracks[obj_id]
            elif not track.confirmed:
                if age > self.max_age:
                    del self._tracks[obj_id]
            # confirmed pending/active: retain until visited/failed.

    def project(
        self,
        frame: MapFrame,
        now: float,
        include_bin: bool = True,
        exclude: Iterable[int] = (),
        min_conf: Optional[float] = None,
        allow_coarse: bool = False,
    ) -> list[BaseTarget]:
        """Project selectable targets into the current body frame.

        With ``allow_coarse=True``, confirmed pending/active targets whose
        position confidence is below ``min_conf`` are still returned with
        ``coarse=True``.  Their map position is the last known location and
        should be used only as a search prior.
        """

        threshold = self.min_conf if min_conf is None else float(min_conf)
        excluded = set(int(x) for x in exclude)
        out: list[BaseTarget] = []
        for track in self._tracks.values():
            if track.obj_id in excluded or not track.selectable:
                continue
            if not include_bin and track.is_bin:
                continue
            if track.is_bin and self._bin_center is not None:
                # The public bucket center is a task constant.  Its position
                # does not decay with perception age and cannot become coarse.
                conf = 1.0
            else:
                conf = track.confidence(now, self.decay_s)
            coarse = conf < threshold
            if coarse and not allow_coarse:
                continue
            bx, by = frame.map_to_base((track.x, track.y))
            out.append(
                BaseTarget(
                    obj_id=track.obj_id,
                    xy_base=(bx, by),
                    z=track.z,
                    cls=track.cls,
                    conf=conf,
                    is_bin=track.is_bin,
                    age=track.age(now),
                    status=track.status,
                    coarse=coarse,
                    source_id=track.source_id,
                    first_seen=track.first_seen,
                )
            )
        out.sort(key=lambda t: math.hypot(t.xy_base[0], t.xy_base[1]))
        return out

    def select_nearest(
        self,
        frame: MapFrame,
        now: float,
        include_bin: bool = True,
        exclude: Iterable[int] = (),
        min_conf: Optional[float] = None,
        allow_coarse: bool = False,
    ) -> Optional[BaseTarget]:
        """Return the nearest selectable target, optionally including coarse."""

        targets = self.project(
            frame,
            now,
            include_bin=include_bin,
            exclude=exclude,
            min_conf=min_conf,
            allow_coarse=allow_coarse,
        )
        return targets[0] if targets else None

    def select_next(
        self,
        frame: MapFrame,
        now: float,
        include_bin: bool = False,
        exclude: Iterable[int] = (),
        allow_coarse: bool = True,
    ) -> Optional[BaseTarget]:
        """Select the next mission target.

        Priority:
          1. the current active target;
          2. the nearest target whose position is still fresh;
          3. the nearest confirmed pending target, even if coarse.
        """

        targets = self.project(
            frame,
            now,
            include_bin=include_bin,
            exclude=exclude,
            allow_coarse=allow_coarse,
        )
        for target in targets:
            if target.status == "active":
                return target
        for target in targets:
            if not target.coarse:
                return target
        if allow_coarse:
            for target in targets:
                if target.coarse:
                    return target
        return None

    def select_oldest_pending(
        self,
        frame: MapFrame,
        now: float,
        include_bin: bool = False,
        exclude: Iterable[int] = (),
        allow_coarse: bool = True,
        min_distance: float = 0.0,
        max_distance: Optional[float] = None,
    ) -> Optional[BaseTarget]:
        """Return the oldest pending target inside a distance band.

        ``first_seen`` is deliberately preserved across re-observations, so a
        nearby target that appears later cannot reset the waiting age of a
        previously discovered far target.  ``min_distance`` keeps the fairness
        slot from being spent on a target that nearest-first would select
        anyway; ``max_distance`` keeps a target too far for a useful excursion
        from taking the slot.  The usable band is
        ``[min_distance, max_distance]``.  Ties fall back to the nearest one.
        """

        targets = self.project(
            frame,
            now,
            include_bin=include_bin,
            exclude=exclude,
            allow_coarse=allow_coarse,
        )
        pending = []
        for target in targets:
            if target.status != "pending":
                continue
            distance = math.hypot(target.xy_base[0], target.xy_base[1])
            if distance < float(min_distance):
                continue
            if max_distance is not None and distance > float(max_distance):
                continue
            pending.append(target)
        if not pending:
            return None
        return min(
            pending,
            key=lambda target: (
                target.first_seen,
                math.hypot(target.xy_base[0], target.xy_base[1]),
            ),
        )

    def get_bin(self, frame: MapFrame, now: float) -> Optional[BaseTarget]:
        """Return the nearest bin target, if any.  This is not a pose anchor."""

        for target in self.project(
            frame, now, include_bin=True, allow_coarse=True
        ):
            if target.is_bin:
                return target
        return None

    def get_target(
        self,
        frame: MapFrame,
        now: float,
        obj_id: int,
        allow_coarse: bool = True,
    ) -> Optional[BaseTarget]:
        """Project one locked target by id, bypassing re-selection.

        This is the single-target lock used by ``APPROACH``.  New detections
        may add other tracks, but they cannot replace the locked target here.
        """

        track = self._tracks.get(int(obj_id))
        if track is None or track.collected or not track.selectable:
            return None
        if track.is_bin and self._bin_center is not None:
            conf = 1.0
        else:
            conf = track.confidence(now, self.decay_s)
        coarse = conf < self.min_conf
        if coarse and not allow_coarse:
            return None
        bx, by = frame.map_to_base((track.x, track.y))
        return BaseTarget(
            obj_id=track.obj_id,
            xy_base=(bx, by),
            z=track.z,
            cls=track.cls,
            conf=conf,
            is_bin=track.is_bin,
            age=track.age(now),
            status=track.status,
            coarse=coarse,
            source_id=track.source_id,
            first_seen=track.first_seen,
        )

    def mark_active(self, obj_id: int) -> None:
        """Make exactly one target active; demote any previous lock."""

        track = self._tracks.get(int(obj_id))
        if track is None or not track.selectable:
            return
        for other in self._tracks.values():
            if other.obj_id != track.obj_id and other.status == "active":
                other.status = "pending"
        track.status = "active"

    def mark_pending(self, obj_id: int) -> None:
        """Return a track to the pending mission pool.

        Useful for the bucket: after one delivery it remains a valid target,
        unlike a collected object.
        """

        track = self._tracks.get(int(obj_id))
        if track is not None and not track.collected:
            track.status = "pending"

    def mark_visited(self, obj_id: int) -> None:
        track = self._tracks.get(int(obj_id))
        if track is not None:
            track.status = "visited"
            track.collected = True

    def mark_collected(self, obj_id: int) -> None:
        """Compatibility alias for a completed object/bin task."""

        self.mark_visited(obj_id)

    def mark_failed(self, obj_id: int) -> None:
        track = self._tracks.get(int(obj_id))
        if track is not None:
            track.status = "failed"
            track.attempts += 1

    def mark_attempted(self, obj_id: int) -> None:
        """Count one failed approach/scan without necessarily dropping it.

        The track remains pending until ``max_attempts`` is reached, then it is
        marked failed.  This lets the mission retry an object once while still
        guaranteeing eventual progress.
        """

        track = self._tracks.get(int(obj_id))
        if track is None:
            return
        track.attempts += 1
        if track.attempts >= self.max_attempts:
            track.status = "failed"
        else:
            track.status = "pending"

    def rebase_translation(self, frame: MapFrame) -> tuple[float, float]:
        """Move the map origin to the current robot position, keeping axes.

        Every retained track is translated by the same offset.  Map yaw,
        track confidence, status, and last-seen times are unchanged.  The
        robot pose in the new frame is ``(0, 0, current_yaw)``.
        """

        ox, oy = frame.x, frame.y
        for track in self._tracks.values():
            track.x -= ox
            track.y -= oy
        if self._bin_center is not None:
            self._bin_center = (
                self._bin_center[0] - ox,
                self._bin_center[1] - oy,
            )
        frame.x = 0.0
        frame.y = 0.0
        return ox, oy
