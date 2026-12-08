"""Optional obstacle observations for the navigation layer.

The navigation layer can always consume raw ``obs["lidar"]`` itself.  This
module only reserves the interface for perception to supply a cleaned/fused
obstacle set later.  It intentionally does not decide how obstacles are
detected or filtered.

Coordinates are the current body frame: x forward, y left, z up, metres.
A point has an optional inflation radius; a DWA adapter can treat it as a
small circle.  The interface is deliberately independent of the final local
planner.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class ObstaclePoint:
    """One cleaned obstacle sample in the current body frame."""

    xy_base: tuple[float, float]
    radius: float = 0.0
    height: Optional[float] = None
    confidence: float = 1.0
    source: str = "perception"
    stamp: Optional[float] = None

    def __post_init__(self) -> None:
        x, y = float(self.xy_base[0]), float(self.xy_base[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("obstacle xy_base must be finite.")
        if not math.isfinite(float(self.radius)) or self.radius < 0.0:
            raise ValueError("obstacle radius must be finite and non-negative.")
        if self.height is not None and not math.isfinite(float(self.height)):
            raise ValueError("obstacle height must be finite or None.")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("obstacle confidence must be in [0, 1].")
        if self.stamp is not None and not math.isfinite(float(self.stamp)):
            raise ValueError("obstacle stamp must be finite or None.")
