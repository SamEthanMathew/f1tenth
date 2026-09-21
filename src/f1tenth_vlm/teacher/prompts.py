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


# ---------------------------------------------------------------------------------------------
# Camera-only *driving* prompt for a general VLM (configs/teacher/qwen38_camera.yaml).
# Separate from the labelling prompt above: it produces plans for the closed-loop driver, not
# dataset labels, so it carries its own version. The model gets frames and nothing else.
# ---------------------------------------------------------------------------------------------
DRIVE_PROMPT_VERSION = "d0.16"

DRIVE_SYSTEM = """You are driving a 1/10th-scale autonomous race car on an indoor track: a corridor \
about 1.3 m wide between low barrier walls, no lanes, no traffic, no dead ends. Your only sensor \
is the forward camera on the nose (92 degrees wide). Each step you get two views of it: the camera \
image, and a top-down FLOOR MAP computed from that image, on which you draw the line you will drive. \
You also get your current speed and the plan you gave last time.

Your goal: drive fast and cleanly — carry speed when the corridor ahead is long and open, slow \
down before corners, keep clear of both walls, never touch a wall. A collision costs far more \
time than braking early."""

# Instruction text goes BEFORE the images so vLLM's prefix cache covers it; only the images and
# the short status line are prefilled per call.
DRIVE_USER_INSTRUCTIONS = """The floor map is {map_w} x {map_h} pixels, x left to right, y top to bottom, 1 pixel = 1 cm. \
The car is the red triangle at the bottom centre facing UP. Green lines are a 0.5 m grid (range \
labels on the left). WHITE = where the car's centre can safely be (floor, already shrunk by the \
car's width). BLACK = walls, too close to a wall, or floor hidden behind a wall. BLUE = outside the \
camera's view (unknown, not a wall). The corridor continues wherever the white region continues; a corner shows as the \
white region bending left or right.

Answer with one compact JSON object on one line:
1. "reasoning": at most 12 words — what the track does ahead and why this line and speed.
2. "path": 3 to 5 integer map points [x, y] from just in front of the car upward through the \
MIDDLE of the white region to the farthest white floor along the corridor. Every point on white, \
centred between the black edges of its row; if the white bends, the line bends with it — never \
straight into black. If the white ends at a wall across your path, curve toward the side where \
white extends farther and end the line on that white.
3. "speed_mps": between {min_speed:.2f} and {max_speed:.2f}. Rule of thumb: speed = 0.25 x the \
length of your line in metres (a 2 m line -> 0.50, a 3 m line -> {max_speed:.2f}); read the length \
off the 0.5 m grid. Go below that only if the line bends sharply within 1 m of the car. Do not \
crawl: the car covers well under 1 m between plans, so a long clear line is safe at speed.
4. "exit": "ahead" normally. If the white floor is a short blob ending at a wall within about 1 m \
(nose-in to a wall), "left" or "right" — the side the track most likely continues on; you will \
back up and turn that way.

{{"reasoning": "...", "path": [[x, y], ...], "speed_mps": <float>, "exit": "ahead|left|right"}}"""
DRIVE_USER_STATUS = """Camera view, then the floor map. Current speed {speed:.2f} m/s. {prev}"""


def build_drive(map_w: int, map_h: int, min_speed: float, max_speed: float,
                speed: float = 0.0, prev_plan: str | None = None, prev_age_s: float | None = None) -> list[dict]:
    """User content comes back as (instructions, status) text parts; the caller appends the two images
    after the status line."""
    prev = (f"Your previous plan ({prev_age_s:.1f} s ago): {prev_plan}" if prev_plan else "This is the first plan.")
    return [
        {"role": "system", "content": DRIVE_SYSTEM},
        {"role": "user", "content": (DRIVE_USER_INSTRUCTIONS.format(map_w=map_w, map_h=map_h, min_speed=min_speed, max_speed=max_speed),
                                     DRIVE_USER_STATUS.format(speed=speed, prev=prev))},
    ]


# ---------------------------------------------------------------------------------------------
# Direct-command variant (configs/teacher/qwen38_cmd.yaml, output.mode: command): the model
# answers "FORWARD: <m/s> TURN: <-1..1>" instead of drawing a path on the map, so nothing is
# snapped or re-centred — the adapter rolls the command out as a constant-steer arc and the
# driver tracks that. The floor map is optional (input.send_bev); without it the prompt drops
# the map paragraph and the model has only the perspective view.
# ---------------------------------------------------------------------------------------------
DRIVE_CMD_PROMPT_VERSION = "c1.0"   # = c0.6 when history.mode is none; adds the MEMORY paragraph otherwise

DRIVE_CMD_SYSTEM = """You are the driver of a 1/10th-scale autonomous race car on an indoor track: a corridor \
about 1.3 m wide between low barrier walls, no lanes, no traffic, no dead ends. Your only sensor is the \
forward camera on the nose, {hfov_deg:.0f} degrees wide, so the walls on both sides are in view. \
Each step you get {inputs}, your current speed and the command you gave last time.

Your goal is LAP TIME: drive as fast as you can WITHOUT touching a barrier. Speed on the straights \
is where lap time is won; a wall touch loses far more than braking early. Timing matters: your \
command reaches the wheels about {latency_s:.1f} s after this image was taken and is then held for about \
{hold_s:.1f} s until your next command — so command for where the car will be, and slow down BEFORE \
a corner, not in it."""

DRIVE_CMD_INPUTS = {(True, True): "the newest camera image and a top-down FLOOR MAP computed from that image",
                    (True, False): "the newest camera image",
                    (False, True): "a top-down FLOOR MAP computed from the newest camera image"}

DRIVE_CMD_MAP_PARA = """The floor map is {map_w} x {map_h} pixels, 1 pixel = 1 cm; the car is the red triangle at the bottom \
centre facing UP, green lines are a 0.5 m grid (range labels on the left). WHITE = where the car's \
centre can safely be (floor, already shrunk by the car's width), BLACK = walls / too close to a wall / \
floor hidden behind a wall, BLUE = outside the camera's view (unknown, not a wall). The corridor continues wherever the white \
region continues; a corner shows as the white region bending left or right; a short white blob ending \
in black means you are nose-in to a wall. To read the bend: follow the car's column (the vertical green \
line through the red triangle) upward — CLEAR is where it first hits black; BEND is the side on which \
the white region lies at the 1.0 m and 1.5 m grid lines (white to the right of the car's column = right).

"""

DRIVE_CMD_USER_INSTRUCTIONS = """{map_para}First read the scene, then decide. Answer in exactly this form, nothing else:
CLEAR: <metres of corridor straight ahead of the car before a wall or a bend, e.g. 1.5>
BEND: <left | right | none — which way the corridor goes at the end of the clear stretch>
FORWARD: <m/s>
TURN: <-1.00 to 1.00>

TURN runs from -1.00 (RIGHT) through 0.00 (straight) to +1.00 (LEFT) and is how much the car's heading \
changes: 1.00 = a {turn_deg:.0f} degree turn at full lock, 0.30 = a {turn_small:.0f} degree nudge; after \
turning that much the car runs straight. Point the car at the centre of the corridor about 1 m ahead: \
between the two walls, not at the nearer one. On a straight use 0.1-0.3 to stay centred; when the \
corridor bends, turn toward it — 0.5 for a gentle bend, 1.0 for a tight one (a hairpin needs 1.0 \
several times in a row) — and start turning as soon as the bend is within about 1.5 m (the command lands late).
FORWARD is the speed in m/s, between {min_speed:.2f} and {max_speed:.2f}, set by CLEAR: 3 m or more \
-> {max_speed:.2f}; about 2 m -> 0.6; 1 m or less, or a bend right in front of the car -> {min_speed:.2f}. \
Read CLEAR and the nose-in decision off the MAP, not the camera image: the camera sits 22 cm above the \
floor, so a wall 3 m away fills the upper half of the image and looks close, while on the map it is \
simply where the white ends. Only if the car is truly nose-in — the white region is a small blob that \
does not reach the 1.0 m line on either side, so there is no room to turn — give a NEGATIVE FORWARD \
(-{reverse_speed:.2f}) to back up, with TURN toward the side the track continues on (any size: the car \
reverses at full lock and swings its nose that way). If white reaches the 1.0 m line anywhere, drive forward and turn toward \
it instead: reversing is blind and costs several seconds.{memory_para}"""
DRIVE_CMD_MEMORY_PARA = """

MEMORY: after the status line you get a short account of your recent commands and what followed each \
one — how the free floor straight ahead changed and how fast the car went. Use it only to notice that \
you are stuck: the floor ahead has not grown after two forward commands at a wall, or you have been \
alternating backward and forward at the same spot. Then commit: back up at full lock toward the open \
side for two commands in a row, then turn hard into the corridor. Never repeat an old command because \
it is listed; decide from this image."""
DRIVE_CMD_USER_STATUS = """{images}. Current speed {speed:.2f} m/s. {prev}"""
# vLLM structured_outputs regex for the answer above (generate.constrain: true). Without it the model
# occasionally answers in prose ("Based on the floor map, ...") and the call is lost.
DRIVE_CMD_REGEX = r"CLEAR: [0-9]{1,2}\.[0-9]\nBEND: (left|right|none)\nFORWARD: -?[0-9]\.[0-9]{1,2}\nTURN: -?[01]\.[0-9]{1,2}"


def _memory_block(history: list[dict], mode: str) -> str:
    """history entries (oldest first): {age_s, forward, turn, car_speed, free_ahead, outcome: {free_ahead, car_speed} | None}
    — the adapter's own record of what it answered and what its floor map showed at the next call.
    Worded, not numeric commands: quoting the numbers made the model copy them (notes/13 addendum)."""
    if not history:
        return "MEMORY: no previous commands, this is the first one."
    n_back = sum(1 for h in history if h["forward"] < 0)
    v_mean = sum(h["car_speed"] for h in history) / len(history)
    span = history[0]["age_s"]
    stuck = " — that is stuck: commit to getting out." if v_mean < 0.12 and len(history) >= 4 else "."
    out = (f"MEMORY: over the last {span:.0f} s you gave {len(history)} commands, {len(history) - n_back} forward and {n_back} backward; "
           f"the car averaged {v_mean:.2f} m/s{stuck}")
    if mode == "outcome":
        def word(h):
            side = "left" if h["turn"] > 0.15 else "right" if h["turn"] < -0.15 else "straight"
            return ("backed up, nose to the " + side) if h["forward"] < 0 else f"drove forward, {side}"
        lines = []
        for h in history[-3:]:
            o = h.get("outcome")
            if o is None:
                lines.append(f"{h['age_s']:.0f} s ago you {word(h)} (floor ahead was {h['free_ahead']:.1f} m; no result seen yet)")
            else:
                trend = "grew" if o["free_ahead"] > h["free_ahead"] + 0.1 else "shrank" if o["free_ahead"] < h["free_ahead"] - 0.1 else "stayed"
                lines.append(f"{h['age_s']:.0f} s ago you {word(h)}: floor ahead {trend} {h['free_ahead']:.1f}->{o['free_ahead']:.1f} m, car {o['car_speed']:.2f} m/s")
        out += " What followed your last commands: " + "; ".join(lines) + "."
    return out


def build_drive_cmd(map_w: int, map_h: int, min_speed: float, max_speed: float, reverse_speed: float,
                    hfov_deg: float, latency_s: float, hold_s: float, turn_deg: float = 45.0, send_bev: bool = True, send_frame: bool = True,
                    speed: float = 0.0, prev_plan: str | None = None, prev_age_s: float | None = None,
                    history: list[dict] | None = None, memory: str = "none") -> list[dict]:
    """Same (instructions, status) split as build_drive; the caller appends the frame (and the map if
    send_bev) after the status line. memory: "none" (prompt c0.6 verbatim) | "counts" | "outcome"."""
    prev = (f"Your previous command ({prev_age_s:.1f} s ago): {prev_plan}" if prev_plan else "This is the first command.")
    if memory != "none":
        prev = _memory_block(history or [], memory)
    map_para = DRIVE_CMD_MAP_PARA.format(map_w=map_w, map_h=map_h) if send_bev else ""
    return [
        {"role": "system", "content": DRIVE_CMD_SYSTEM.format(hfov_deg=hfov_deg, latency_s=latency_s, hold_s=hold_s,
                                                              inputs=DRIVE_CMD_INPUTS[(send_frame, send_bev)])},
        {"role": "user", "content": (DRIVE_CMD_USER_INSTRUCTIONS.format(map_para=map_para, min_speed=min_speed, max_speed=max_speed,
                                                                         reverse_speed=reverse_speed, turn_deg=turn_deg, turn_small=0.3 * turn_deg,
                                                                         memory_para=DRIVE_CMD_MEMORY_PARA if memory != "none" else ""),
                                     DRIVE_CMD_USER_STATUS.format(images={(True, True): "Camera view, then the floor map", (True, False): "Camera view",
                                                                           (False, True): "The floor map"}[(send_frame, send_bev)], speed=speed, prev=prev))},
    ]


# ---------------------------------------------------------------------------------------------
# Bracket format (configs/teacher/qwen38_cmd.yaml, output.format: bracket):
#   [speed -1..1] [direction -1..1] [reasoning]
# speed: +1 = max forward, 0 = stop, -1 = max reverse; direction: -1 = LEFT, +1 = RIGHT (the
# adapter flips it to the sim's +left). Plus a MEMORY block: the model's own last N commands with
# their age and the speed the car had — a car that has been alternating forward/back at the same
# wall can see that in its history and commit. Still camera-only: no odometry reaches the model.
# ---------------------------------------------------------------------------------------------
DRIVE_BRACKET_PROMPT_VERSION = "b0.7"

DRIVE_BRACKET_USER_INSTRUCTIONS = """{map_para}Answer with exactly three bracketed fields on one line, nothing else:
{order}

speed, from -1.00 to 1.00: 1.00 = full speed forward ({max_speed:.2f} m/s), 0.00 = stop, -1.00 = full \
speed backward. Set it by the distance to whichever comes first — the end of the white straight ahead \
or the start of a bend: 3 m or more -> 1.00; about 2 m -> 0.60; 1.5 m or less -> 0.30. A corridor that \
reaches 3 m but bends at 1.5 m is a 0.30, not a 1.00: the command lands late and the car must already \
be slow when it reaches the bend. 0.00 (stop) is almost never right — a stopped car at a wall stays \
there. If the white ends within about 0.5 m of the car and does not reach the 1.0 m line on either \
side (nose-in, no room to turn), go BACKWARD: -1.00, with direction toward the side the track \
continues on. Otherwise go forward.
direction, from -1.00 (LEFT) through 0.00 (straight) to 1.00 (RIGHT) — LEFT IS NEGATIVE, RIGHT IS \
POSITIVE, so "bends left" means a negative direction: how much the car's heading changes — 1.00 = a {turn_deg:.0f} degree turn at full lock, 0.30 = a {turn_small:.0f} degree nudge; after \
turning that much the car runs straight. Point the car at the centre of the corridor about 1 m ahead, \
between the two walls, not at the nearer one. On a straight use 0.1-0.3 to stay centred; when the \
corridor bends, turn toward it — 0.5 for a gentle bend, 1.0 for a tight one (a hairpin needs 1.0 \
several times in a row) — and start turning as soon as the bend is within about 1.5 m (the command \
lands late). When going backward, direction is the side the nose should swing to (the side the track \
continues on); the car backs up at full lock that way.
reasoning: starts with the read-out "clear <metres> m, bends <left|right|none>" — the distance at which \
the white straight ahead ends or bends, and which way — then at most 10 words on what you are doing. \
Remember: bends left -> direction negative; bends right -> direction positive.

Read the distances and the nose-in decision off the MAP, not the camera image: the camera sits 22 cm \
above the floor, so a wall 3 m away fills the upper half of the image and looks close, while on the \
map it is simply where the white ends. If white reaches the 1.0 m line anywhere, drive forward and \
turn toward it: backing up is blind and costs seconds.

MEMORY: a summary of your recent commands follows the status line. Use it only to notice that you are \
stuck — speed near zero for many commands, or alternating backward and forward at the same wall — \
and then commit: back up at full lock toward the open side for two commands in a row, then turn hard \
into the corridor. Never repeat an old command because it is listed; decide from this image."""
DRIVE_BRACKET_STATUS = """{images}. Current speed {speed:.2f} m/s.
{memory}"""
DRIVE_BRACKET_REGEX = r"\[-?[01]\.[0-9]{1,2}\] \[-?[01]\.[0-9]{1,2}\] \[[^\[\]\n]{3,120}\]"
# output.reasoning_first: the same three fields with the reasoning generated BEFORE the numbers, so the
# numbers can depend on it. With numbers first (cmd_i) the model wrote "nose-in; backing up" after
# having already emitted [+0.30]: the text can't change fields that are already out.
DRIVE_BRACKET_REGEX_RF = r"\[clear [0-9]{1,2}\.[0-9] m, bends (left|right|none)[^\[\]\n]{0,100}\] \[-?[01]\.[0-9]{1,2}\] \[-?[01]\.[0-9]{1,2}\]"


def build_drive_bracket(map_w: int, map_h: int, max_speed: float, hfov_deg: float, latency_s: float, hold_s: float,
                        turn_deg: float = 45.0, send_bev: bool = True, send_frame: bool = True,
                        speed: float = 0.0, history: list[dict] | None = None, verbatim: int = 0,
                        reasoning_first: bool = False) -> list[dict]:
    """history: [{age_s, speed_cmd, dir_cmd, car_speed, reasoning}, ...] oldest first (the adapter's own
    record of what it answered); `verbatim` = how many of the newest are quoted (0: counts only — with 12
    quoted, cmd_g copied them into every answer; with 3, cmd_h did too). Same split as build_drive_cmd."""
    if history:
        # a summary plus the last three verbatim: listing all 12 made the model copy them (run cmd_g:
        # every answer [-0.50], mode collapse), and cost 0.8 s of prefill
        n_back = sum(1 for h in history if h["speed_cmd"] < 0); n_stop = sum(1 for h in history if h["speed_cmd"] == 0)
        v_mean = sum(h["car_speed"] for h in history) / len(history)
        span = history[0]["age_s"]
        memory = (f"MEMORY: over the last {span:.0f} s you gave {len(history)} commands: {len(history) - n_back - n_stop} forward, "
                  f"{n_back} backward, {n_stop} stop; the car averaged {v_mean:.2f} m/s"
                  + (" — that is stuck: commit to getting out." if v_mean < 0.12 and len(history) >= 4 else ".")
                  + (f" Your last command was {history[-1]['age_s']:.0f} s ago." if verbatim == 0 else
                     " Last: " + "; ".join(f"{h['age_s']:.0f} s ago [{h['speed_cmd']:+.2f}] [{h['dir_cmd']:+.2f}] ({h['reasoning']})"
                                           for h in history[-verbatim:])))
    else:
        memory = "MEMORY: no previous commands, this is the first one."
    map_para = DRIVE_CMD_MAP_PARA.format(map_w=map_w, map_h=map_h) if send_bev else ""
    return [
        {"role": "system", "content": DRIVE_CMD_SYSTEM.format(hfov_deg=hfov_deg, latency_s=latency_s, hold_s=hold_s,
                                                              inputs=DRIVE_CMD_INPUTS[(send_frame, send_bev)])},
        {"role": "user", "content": (DRIVE_BRACKET_USER_INSTRUCTIONS.format(map_para=map_para, max_speed=max_speed, turn_deg=turn_deg,
                                                                             turn_small=0.3 * turn_deg,
                                                                             order="[reasoning] [speed] [direction]" if reasoning_first else "[speed] [direction] [reasoning]"),
                                     DRIVE_BRACKET_STATUS.format(images={(True, True): "Camera view, then the floor map", (True, False): "Camera view",
                                                                         (False, True): "The floor map"}[(send_frame, send_bev)],
                                                                 speed=speed, memory=memory))},
    ]
