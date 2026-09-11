"""Prompt templates for the teacher VLM.

Kept in one place so prompt changes are a reviewable diff — a changed prompt means a
changed dataset, so bump PROMPT_VERSION and re-label rather than mixing generations.
"""
from __future__ import annotations

PROMPT_VERSION = "v0.1"

SYSTEM = """You are analyzing footage from a 1/10th-scale autonomous race car (F1TENTH) \
driving on an indoor track marked by walls and barriers. The camera is forward-facing, \
mounted low on the chassis. Reason about the racing line, then output a driving decision.

Coordinates are in the ego frame at the last frame: +x forward, +y left, metres. \
The car's top speed is about 5 m/s and its wheelbase is 0.324 m."""

USER = """The {n_frames} images are consecutive frames {dt:.2f}s apart, ending at the current \
instant. Current speed: {speed:.2f} m/s. Current steering angle: {steer:.3f} rad.

Think briefly about where the track goes and where the apex is, then answer with a single \
JSON object and nothing else:

{{
  "reasoning": "<one or two sentences on the racing line and any obstacle>",
  "maneuver": "straight|turn_left|turn_right|brake|overtake_left|overtake_right|recover",
  "racing_line_hint": "left|right|center",
  "target_speed": <float m/s>,
  "waypoints": [[x0,y0], ... {n_waypoints} pairs at {wp_dt:.2f}s intervals],
  "confidence": <float 0-1>
}}"""


def build(n_frames: int, dt: float, speed: float, steer: float,
          n_waypoints: int, wp_dt: float) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(
            n_frames=n_frames, dt=dt, speed=speed, steer=steer,
            n_waypoints=n_waypoints, wp_dt=wp_dt)},
    ]
