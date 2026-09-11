"""Label schema the teacher must emit. Anything failing validation is dropped, not patched."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Maneuver = Literal[
    "straight", "turn_left", "turn_right", "brake",
    "overtake_left", "overtake_right", "recover",
]

MANEUVER_CLASSES: list[str] = list(Maneuver.__args__)  # type: ignore[attr-defined]

# Flip pairs used when horizontal-flip augmentation is on.
MANEUVER_FLIP = {
    "turn_left": "turn_right", "turn_right": "turn_left",
    "overtake_left": "overtake_right", "overtake_right": "overtake_left",
}


class TeacherLabel(BaseModel):
    """One labeled sample. Ego frame: +x forward, +y left, origin at rear axle at t0."""

    sample_id: str
    session: str
    t_ns: int

    maneuver: Maneuver
    waypoints: list[tuple[float, float]] = Field(min_length=1)
    target_speed: float
    racing_line_hint: Literal["left", "right", "center"] = "center"
    reasoning: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("waypoints")
    @classmethod
    def _monotonic_forward(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        xs = [p[0] for p in v]
        if any(b < a - 0.05 for a, b in zip(xs, xs[1:])):
            raise ValueError("waypoints must not move backwards in the ego frame")
        return v

    @field_validator("target_speed")
    @classmethod
    def _sane_speed(cls, v: float) -> float:
        if not 0.0 <= v <= 10.0:
            raise ValueError(f"target_speed {v} outside plausible F1/10th range")
        return v


def passes_quality(label: TeacherLabel, cfg: dict) -> tuple[bool, str]:
    """Cheap post-validation gates from configs/teacher/*.yaml -> quality."""
    q = cfg.get("quality", {})
    if label.target_speed > q.get("reject_if_speed_gt", 8.0):
        return False, "speed_too_high"
    jump = q.get("max_waypoint_jump", 0.6)
    for (x0, y0), (x1, y1) in zip(label.waypoints, label.waypoints[1:]):
        if ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 > jump:
            return False, "waypoint_jump"
    return True, "ok"
