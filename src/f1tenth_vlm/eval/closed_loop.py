"""Closed-loop eval in f1tenth_gym. Open-loop ADE is necessary but not sufficient —
a policy can have low ADE and still leave the track, so gate deploys on this.

TODO: wire to f1tenth_gym once the student trains.
"""
from __future__ import annotations

METRICS = ["lap_time_s", "laps_completed", "collisions", "mean_speed", "track_deviation_m"]


def rollout(policy, track: str, n_laps: int = 3, seed: int = 0) -> dict:
    raise NotImplementedError("install f1tenth_gym and wire the student policy here")
