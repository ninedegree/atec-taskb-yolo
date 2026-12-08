"""Short in-place scan schedule for local acquisition and reacquisition.

The scheduler only produces zero-translation yaw commands.  The mission layer
is expected to update perception/target memory on every tick and stop the scan
as soon as a usable target is selected.  It is not a one-shot mapping sweep.
"""

from __future__ import annotations

import math


class ScanSchedule:
    """Scan in fixed angular steps with a short settle window.

    Parameters
    ----------
    step_deg:
        Angular step per scan segment, in degrees.  The default 60 deg matches
        a camera FOV of roughly 70 deg with a small overlap.
    yaw_rate:
        In-place yaw rate, rad/s.
    settle_s:
        Time spent stationary after each step for perception to settle.
    max_steps:
        Number of steps before the scan is exhausted.
    direction:
        +1 for left/CCW, -1 for right/CW.
    """

    def __init__(
        self,
        step_deg: float = 60.0,
        yaw_rate: float = 0.4,
        settle_s: float = 0.3,
        max_steps: int = 6,
        direction: int = 1,
    ):
        if not 0.0 < step_deg <= 180.0:
            raise ValueError("step_deg must be in (0, 180].")
        if yaw_rate <= 0.0:
            raise ValueError("yaw_rate must be positive.")
        if settle_s < 0.0:
            raise ValueError("settle_s must be non-negative.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.step_rad = math.radians(float(step_deg))
        self.yaw_rate = float(yaw_rate)
        self.settle_s = float(settle_s)
        self.max_steps = int(max_steps)
        self.direction = 1 if direction >= 0 else -1
        self.reset()

    def reset(self) -> None:
        self._phase = "turn"
        self._turn_remaining = self.step_rad / self.yaw_rate
        self._settle_remaining = 0.0
        self._step_index = 0
        self._done = False

    def set_direction(self, direction: int) -> None:
        """Set the scan direction and restart the schedule."""

        self.direction = 1 if direction >= 0 else -1
        self.reset()

    @property
    def done(self) -> bool:
        return self._done

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def phase(self) -> str:
        return "done" if self._done else self._phase

    @property
    def at_settle(self) -> bool:
        """True while the robot is stationary between scan steps."""

        return not self._done and self._phase == "settle"

    def step(self, dt: float) -> tuple[float, float]:
        """Advance by ``dt`` seconds and return ``(vx, yaw_rate)``."""

        dt = float(dt)
        if self._done or dt <= 0.0:
            return 0.0, 0.0

        if self._phase == "turn":
            remaining = dt
            if self._turn_remaining > remaining:
                self._turn_remaining -= remaining
                return 0.0, self.direction * self.yaw_rate

            # Finish the turn and enter settle for the remainder of this tick.
            remaining -= self._turn_remaining
            self._turn_remaining = 0.0
            self._phase = "settle"
            self._settle_remaining = self.settle_s
            if remaining > 0.0:
                return self._advance_settle(remaining)
            return 0.0, 0.0

        if self._phase == "settle":
            return self._advance_settle(dt)

        return 0.0, 0.0

    def _advance_settle(self, dt: float) -> tuple[float, float]:
        if self._settle_remaining > dt:
            self._settle_remaining -= dt
            return 0.0, 0.0

        leftover = dt - self._settle_remaining
        self._settle_remaining = 0.0
        self._step_index += 1

        if self._step_index >= self.max_steps:
            self._done = True
            return 0.0, 0.0

        self._phase = "turn"
        self._turn_remaining = self.step_rad / self.yaw_rate
        if leftover > 0.0:
            # Continue into the next turn, but keep the command simple.
            consume = min(leftover, self._turn_remaining)
            self._turn_remaining -= consume
            if self._turn_remaining <= 1e-12:
                self._phase = "settle"
                self._settle_remaining = self.settle_s
                return 0.0, 0.0
            return 0.0, self.direction * self.yaw_rate
        return 0.0, 0.0

    def __repr__(self) -> str:
        return (
            f"ScanSchedule(phase={self.phase}, step={self._step_index}/"
            f"{self.max_steps}, at_settle={self.at_settle})"
        )
