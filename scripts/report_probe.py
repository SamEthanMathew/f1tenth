import base64, json, html
from pathlib import Path
import numpy as np
S = Path("/tmp/claude-2718723/-usr1-home-semathew-f1tenth/95de994a-b410-476b-81fa-c5b12058aef7/scratchpad")
R = Path("runs")
def img(p, alt, cap=None, cls=""):
    b = base64.b64encode(Path(p).read_bytes()).decode()
    ext = "jpeg" if str(p).endswith(".jpg") else "png"
    return f'<figure class="{cls}"><img src="data:image/{ext};base64,{b}" alt="{html.escape(alt)}">' + (f"<figcaption>{cap}</figcaption>" if cap else "") + "</figure>"
tab = json.load(open(R/"probe_sim_ftg01_report/summary.json"))["table"]
drv = json.load(open(R/"teacher_drive_a/summary.json"))
order = ["CTRV","CV","P0x10/raw","P1x10/raw","P0x10/blank","P0x10/mask","P0x10/crop","P1x10/crop","P1x10/mask","P0x5/raw","P0x1/raw","P0x1/blank","P0x1/mask","P0x1/crop","P1x1/raw","P2x1/raw"]
rows = {t["config"]: t for t in tab}
def cls_for(c): return "base" if c in ("CTRV","CV") else ""
trs = "".join(f'<tr class="{cls_for(c)}"><td>{c}</td><td>{rows[c]["ade_1s"]:.3f}</td><td>{rows[c]["ade_2s"]:.3f}</td><td>{rows[c]["ade_3s"]:.3f}</td><td>{rows[c]["ade_6s"]:.2f}</td><td>{rows[c]["fde_2s"]:.2f}</td></tr>' for c in order if c in rows)
coc = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in drv["coc_top"].items())
page = f"""<title>Alpamayo Sim Probe</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{{--bg:#f4f6f8;--surface:#ffffff;--ink:#171b21;--ink2:#4a5561;--line:#d5dbe2;--teal:#1b6e8c;--red:#c4402a;--green:#2e8b57;--amber:#b7791f;--tealbg:#e6f1f5;--redbg:#f9e9e5;--greenbg:#e6f3ec}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#15191e;--surface:#1d2229;--ink:#e8ecf0;--ink2:#a3adb8;--line:#333b45;--teal:#5fb3d3;--red:#e8735c;--green:#5cc48a;--amber:#e0a83a;--tealbg:#1c2f38;--redbg:#3a2420;--greenbg:#1d3328}}}}
:root[data-theme="dark"]{{--bg:#15191e;--surface:#1d2229;--ink:#e8ecf0;--ink2:#a3adb8;--line:#333b45;--teal:#5fb3d3;--red:#e8735c;--green:#5cc48a;--amber:#e0a83a;--tealbg:#1c2f38;--redbg:#3a2420;--greenbg:#1d3328}}
body{{background:var(--bg);color:var(--ink);font-family:"IBM Plex Sans",system-ui,sans-serif;font-size:16px;line-height:1.55;padding-inline:20px;padding-block:32px 80px;margin:0}}
.wrap{{max-width:1080px;margin:0 auto}}
h1,h2,h3{{font-family:"IBM Plex Sans Condensed","IBM Plex Sans",sans-serif;font-weight:600;text-wrap:balance;line-height:1.15;margin:0}}
h1{{font-size:2.4rem;letter-spacing:-.01em}} h2{{font-size:1.5rem;margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line)}} h3{{font-size:1.1rem;margin-top:1.6rem}}
p,li{{max-width:70ch}} p{{margin:.7rem 0}}
.eyebrow{{font-family:"IBM Plex Mono",monospace;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2)}}
.meta{{font-family:"IBM Plex Mono",monospace;font-size:.82rem;color:var(--ink2);margin-top:.6rem}}
.strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:1.6rem 0}}
.kpi{{background:var(--surface);border:1px solid var(--line);padding:14px 16px}}
.kpi .v{{font-family:"IBM Plex Mono",monospace;font-size:1.7rem;font-weight:500;font-variant-numeric:tabular-nums;line-height:1.1}}
.kpi .l{{font-size:.8rem;color:var(--ink2);margin-top:4px}}
.kpi.bad .v{{color:var(--red)}} .kpi.ok .v{{color:var(--green)}} .kpi.teal .v{{color:var(--teal)}}
.verdict{{border-left:4px solid var(--red);background:var(--redbg);padding:14px 18px;margin:1.4rem 0}}
.verdict p{{margin:.4rem 0}}
.note{{border-left:4px solid var(--teal);background:var(--tealbg);padding:12px 18px;margin:1.2rem 0}}
.go{{border-left:4px solid var(--green);background:var(--greenbg);padding:12px 18px;margin:1.2rem 0}}
figure{{margin:1.4rem 0;background:var(--surface);border:1px solid var(--line);padding:8px}}
figure img{{max-width:100%;display:block;margin:0 auto}}
figcaption{{font-size:.85rem;color:var(--ink2);padding:8px 6px 2px;max-width:none}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:760px){{.two{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}}
.tw{{overflow-x:auto;margin:1rem 0;background:var(--surface);border:1px solid var(--line)}}
th,td{{text-align:left;padding:7px 12px;border-bottom:1px solid var(--line)}} th{{font-family:"IBM Plex Mono",monospace;font-size:.75rem;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2)}}
td:not(:first-child),th:not(:first-child){{text-align:right;font-family:"IBM Plex Mono",monospace}}
tr.base td{{color:var(--green);font-weight:500}}
code,pre{{font-family:"IBM Plex Mono",monospace;font-size:.85em}} pre{{background:var(--surface);border:1px solid var(--line);padding:12px;overflow-x:auto}}
ol,ul{{padding-left:1.3rem}} li{{margin:.3rem 0}}
.legend{{font-size:.85rem;color:var(--ink2)}}
</style>
<div class="wrap">
<div class="eyebrow">f1tenth-vlm · teacher probe · phase 1 gate</div>
<h1>Can Alpamayo-1.5 drive the RoboRacer sim?</h1>
<div class="meta">nvidia/Alpamayo-1.5-10B @ 7aba829 · AutoDRIVE RoboRacer sim on Riddle (RTX 4090 #1) · session sim_ftg01 (300 s, 3,324 frames, 290 m) · 2026-09-13</div>

<div class="strip">
<div class="kpi teal"><div class="v">0.216 m</div><div class="l">teacher best minADE@1 s (P0, ego×10, raw)</div></div>
<div class="kpi ok"><div class="v">0.187 m</div><div class="l">constant-turn-rate extrapolation, same instants — <b>better</b></div></div>
<div class="kpi bad"><div class="v">0.213 m</div><div class="l">teacher fed <b>blank grey images</b> — same as real frames</div></div>
<div class="kpi bad"><div class="v">58</div><div class="l">collisions in 150 s when the teacher drives (autopilot: 6 in 300 s)</div></div>
<div class="kpi"><div class="v">0.70 s</div><div class="l">latency per call, 20.9 GB peak, one 4090</div></div>
</div>

<div class="verdict"><p><b>Verdict: zero-shot, the teacher's <em>trajectory</em> is ego-history extrapolation, not vision.</b> On this sim its planned path is no better than a constant-turn-rate guess from 1.6 s of odometry, and it scores identically when shown blank images. Driving the car with it produces a collision every 2.6 s.</p>
<p><b>But the reasoning head does see the track.</b> Once the sim's chase-camera artefact (our own car filling the frame) is masked out, the chain-of-causation text names a curve on 33 of 37 real corners and picks the correct side 78% of the time. Vision reaches the language, not the action expert — at this scale and image quality.</p></div>

<h2>1 · What was run</h2>
<p>Phase 1 of <code>notes/10_roadmap.md</code>: before labelling anything at scale, check whether the teacher transfers to 1/10-scale footage (risk R1). Since no car data exists yet, everything here is from the AutoDRIVE sim.</p>
<ol>
<li><b>Teacher stood up.</b> <code>scripts/00_teacher_env.sh</code> builds the venv and pins the weights. Smoke test: 14 s load, 20.9 GB peak, 0.5–1.4 s per call on GPU 1. A straight 2 m/s synthetic history yields a straight 2 m/s plan, confirming the +x-forward ego frame and the ego-scale trick.</li>
<li><b>Autopilot written</b> (<code>sim/nodes/ftg_autopilot.py</code>) because nobody was at the keyboard: lidar gap-following + wall-centering with a PI speed loop on odometry. Three sim quirks had to be measured on the way, all now in code: steering <code>+1 = right</code>; the lidar array is <em>reversed</em> (index 0 = +135°, left); and the sim zeroes throttle unless commands arrive faster than the 11 Hz sensor tick (we republish at 30 Hz). Throttle→speed is steep (0.3 → 3 m/s) with a static-friction floor ≈ 0.1.</li>
<li><b>Recorded 300 s</b> at ~1 m/s with occasional deliberate wobbles (6 collisions, 290 m, ~11 laps), extracted with <code>configs/data/sim_autodrive.yaml</code>.</li>
<li><b>Open-loop probe</b> (<code>scripts/02b_teacher_probe.sh</code>): 50 instants × {{3 nav prompts}} × {{ego ×1, ×5, ×10}} × {{raw, masked, cropped, blank}} frames; scored against the odometry future over 64 steps, plus two physics baselines computed from the same 1.6 s history.</li>
<li><b>Closed-loop drive</b> (<code>scripts/02c_teacher_server.sh</code> + <code>sim/nodes/teacher_driver.py</code>): the teacher is queried every ~0.7 s; pure pursuit tracks its latest plan at 30 Hz; capped at 0.8 m/s. 150 s, bag + JSONL logged.</li>
</ol>

<h2>2 · The camera is a chase cam</h2>
<p>The sim's <code>front_camera</code> topic is 192×108 and mounted behind and above the car: our own chassis occupies the bottom 55% of every frame. This is not switchable from the sim menu (the "Driver's Eye" toggle only changes the window, not the sensor). The teacher reads it as a lead vehicle.</p>
{img(S/"frames_grid.png","four raw sim frames","Raw <code>front_camera</code> frames from four different instants. The car body, lidar puck and wheels are static in the image; the track ahead lives in the top ~40%.")}
{img(S/"mask_vis2.png","raw frame vs hood-masked frame","Left: raw. Right: the <code>mask</code> mode paints a fixed ego-car region a flat dark grey, like a dashcam hood. <code>crop</code> keeps only the rows above the car. Mask file: <code>configs/data/sim_ego_mask.png</code>.")}

<h2>3 · Open-loop: the teacher vs physics</h2>
<p>Every teacher configuration sits above both dashed baselines at every horizon. CTRV (constant turn rate + speed over the last 0.5 s) is the strongest predictor on this track. Prompt text (P0 none / P1 racing line / P2 + scale context) changes nothing; ego-scale ×10 helps the teacher a little (it makes 1 m/s look like 10 m/s to a model trained on road speeds) but never closes the gap.</p>
{img(R/"probe_sim_ftg01_report/error_vs_horizon.png","error vs horizon","Median displacement error vs odometry, 50 instants. Dashed = physics from history only.")}
<div class="tw"><table><thead><tr><th>config (prompt × ego-scale / frames)</th><th>ADE@1 s</th><th>ADE@2 s</th><th>ADE@3 s</th><th>ADE@6.4 s</th><th>FDE@2 s</th></tr></thead><tbody>{trs}</tbody></table></div>
<p class="legend">Metres, median over 50 instants, minADE where N&gt;1 (all runs here are N=1; N=4 samples OOMs on a single 4090 next to the sim — needs <code>device_map</code> across both). Green rows are the no-model baselines.</p>
{img(R/"probe_sim_ftg01_report/ade_box.png","ADE box plots","Distributions at 1 / 2 / 3 s. Note how tight the blank-image run is to the raw run.")}
{img(R/"probe_sim_ftg01_report/corner_scatter.png","per-instant teacher vs CTRV","Per instant: teacher ADE against CTRV ADE, coloured by how much the car actually turns in the next 2 s. Points above the diagonal are instants where physics wins — that's most of them, including the sharp corners (yellow) where vision should have mattered most.")}

<h3>An example instant</h3>
<div class="two">
{img(R/"probe_sim_ftg01/overlay_P0x1_001365.png","raw overlay","Raw frames, P0 ×1. CoC: 'Keep distance to the lead vehicle since it is directly ahead in our lane.' The plan (blue) goes straight; the car (green) turns right.")}
{img(R/"probe_sim_ftg01_crop/overlay_P0x10_001365.png","crop overlay","Same instant, cropped frames, P0 ×10. The CoC now talks about the curve — and the plan still goes straight.")}
</div>

<h2>4 · What the reasoning says</h2>
<p>Term frequency in the chain-of-causation text per frame mode. With raw frames it is "lead vehicle" 96–100% of the time; masked or cropped, that vanishes and "adapt speed for the … curve" takes over.</p>
{img(R/"probe_sim_ftg01_report/coc_terms.png","CoC term frequencies","Fraction of the 50 traces mentioning each term, per config.")}
<div class="tw"><table><thead><tr><th>P1 ×10 run</th><th>real corners (&gt;12° over 2 s)</th><th>says "curve": hit</th><th>false alarm</th><th>miss</th><th>L/R named</th><th>correct side</th></tr></thead><tbody>
<tr><td>raw frames</td><td>37 / 50</td><td>2</td><td>3</td><td>35</td><td>5</td><td>5</td></tr>
<tr><td>masked</td><td>37 / 50</td><td>32</td><td>13</td><td>5</td><td>45</td><td>34 (76%)</td></tr>
<tr><td>cropped</td><td>37 / 50</td><td>33</td><td>12</td><td>4</td><td>46</td><td>36 (78%)</td></tr>
</tbody></table></div>
<div class="note"><p><b>This is the one positive signal in the probe.</b> The language head reacts to what is visible (and gets the side of the bend right well above chance), while the trajectory it emits is unchanged. For the paper this is a clean, small finding: the reasoning tokens carry visual information that the action expert isn't using out of distribution — which argues for distilling <em>decisions and reasoning</em> from the teacher rather than its trajectories, unless the action expert is adapted (E6c).</p></div>

<h2>5 · Closed loop: how the car reacts</h2>
<p>With the teacher planning and pure pursuit executing, the car "laps" only because the barriers funnel it. Collision every 2.6 s on average; the autopilot's rate on the same track was one per 50 s with wobbles deliberately injected.</p>
<div class="strip">
<div class="kpi"><div class="v">{drv['calls']}</div><div class="l">teacher calls in {drv['secs']:.0f} s</div></div>
<div class="kpi bad"><div class="v">{drv['own_collisions_per_min']:.1f}/min</div><div class="l">collisions (autopilot: {drv['ref_collisions_per_min']:.1f}/min)</div></div>
<div class="kpi"><div class="v">{drv['path_m']:.0f} m</div><div class="l">distance covered, mean {drv['speed_mean']:.2f} m/s</div></div>
<div class="kpi"><div class="v">{drv['cross_track_median']:.2f} m</div><div class="l">median distance from the plan being tracked</div></div>
</div>
{img(R/"teacher_drive_a/map.png","closed-loop map","Grey: the autopilot's laps. Coloured: the teacher-driven path, red × = collisions. Blue: the first 2 s of a sample of the teacher's plans — several exit the track outright.")}
{img(R/"teacher_drive_a/timeline.png","closed-loop timeline","Speed, steering, distance-to-plan and nearest-wall over the run. Red lines are collisions. The teacher's implied speed spikes (up to 22 m/s) come right after collisions corrupt the ego history it extrapolates from.")}
{img(R/"teacher_drive_a/plans.png","plan vs executed","Six instants: the 6.4 s plan (blue) vs what the car did in the following 6.4 s (red), over the reference laps (grey).")}
<div class="tw"><table><thead><tr><th>chain-of-causation while driving</th><th>count</th></tr></thead><tbody>{coc}</tbody></table></div>

<h2>6 · What this means for the plan</h2>
<ul>
<li><b>R1 (scale transfer) is confirmed as the dominant risk</b>, and it is worse than "degraded": on this input the trajectory head contributes nothing beyond history. Do not label a dataset with the zero-shot teacher's trajectories.</li>
<li><b>Two confounds are the sim's fault, not the model's</b>, and both go away on the real car: the 192×108 chase-cam (real RealSense: 640×480+, truly forward) and the 120° vs ~69° FOV mismatch. The blank-image result means even the top strip of track carried no usable geometry for the action expert — so higher-resolution first-person frames are the first thing to test, not more prompting.</li>
<li><b>Ego-scale ×10 stays on</b> (best of the three at every horizon, free).</li>
<li><b>Promote E6c (SFT of the action expert on odometry-labelled laps) from "fallback" to the default path</b> for trajectory labels. The recipes repo supports it; labels are free.</li>
<li><b>Reasoning/decision distillation gets a boost</b>: with masking, the teacher's decisions and side-of-bend are usable now. The E3 ablation (decisions, reasoning embedding) is no longer contingent on the trajectory head working.</li>
<li><b>Baselines belong in every table</b>: CV and CTRV from history are the honest floor for any open-loop trajectory number in this project, including the student's.</li>
</ul>
<div class="go"><p><b>Next actions, in order.</b> (1) Real car recording — one lap is enough to rerun this probe on real 640×480 frames (<code>scripts/02b_teacher_probe.sh &lt;session&gt;</code>). (2) If real frames still lose to CTRV, run the SFT recipe on the odometry future of the FTG laps and rerun. (3) Meanwhile use the masked teacher for decision labels only and proceed with E1a/E2a student baselines on sim, since the pipeline through extraction now works end to end.</p></div>

<h2>Appendix · reproduce</h2>
<pre>scripts/00_teacher_env.sh                                   # venv + weights (once)
scripts/02a_teacher_smoke.sh                                # load + synthetic forward pass
docker cp sim/nodes/ftg_autopilot.py autodrive_devkit:/tmp/ && \\
  docker exec autodrive_devkit /entrypoint.sh python3 /tmp/ftg_autopilot.py --secs 318 --reset --wobble --speed 1.1
scripts/01a_record_sim.sh sim_ftg01 300                     # in parallel with the autopilot
PYTHONPATH=src ~/alpamayo1.5/.venv/bin/python -m f1tenth_vlm.data.extract --config configs/data/sim_autodrive.yaml --session sim_ftg01
scripts/02b_teacher_probe.sh sim_ftg01 --k 50                                        # raw grid
scripts/02b_teacher_probe.sh sim_ftg01 --k 50 --frame-mode crop --name probe_sim_ftg01_crop --configs P0x1,P0x10,P1x10
scripts/02b_teacher_probe.sh sim_ftg01 --k 50 --frame-mode blank --name probe_sim_ftg01_blank --configs P0x1,P0x10
PYTHONPATH=src ~/alpamayo1.5/.venv/bin/python -m f1tenth_vlm.teacher.probe_report --session sim_ftg01
scripts/02c_teacher_server.sh                               # then, in the container:
python3 /tmp/teacher_driver.py --secs 150 --reset --ego-scale 10 --max-speed 0.8 --log /tmp/teacher_drive_a.jsonl
PYTHONPATH=src ~/alpamayo1.5/.venv/bin/python -m f1tenth_vlm.teacher.drive_report</pre>
<p class="legend">Data: <code>data/interim/sim_ftg01</code>, <code>data/interim/sim_teacher01</code> (gitignored). Results: <code>runs/probe_sim_ftg01*/</code> (results.jsonl, preds.npz, overlays), <code>runs/teacher_drive_a/</code> (log.jsonl + figures). Probe instants are seeded (seed 0) so every run scores the same 50 t0s.</p>
</div>
"""
Path(S/"alpamayo_sim_probe.html").write_text(page)
print(len(page)/1e6, "MB")

def vid(src, cap):
    return f'<figure class="vid"><video controls preload="metadata" playsinline src="{src}"></video><figcaption>{cap}</figcaption></figure>'
videos = """
<h2 id="videos">0 · Videos</h2>
<p>Four clips. The two screen recordings are the sim window (chase view) captured live; the data video is composed from the recorded bag and the driver log; the slideshow steps through all 50 open-loop instants.</p>
<div class="two">
""" + vid("video/screen_teacher.mp4", "<b>Sim window while Alpamayo-1.5 drives</b> (62 s, ego×10, raw frames, 0.8 m/s cap). 30 collisions in this clip; the car progresses only because the barriers funnel it.") \
    + vid("video/screen_autopilot.mp4", "<b>Sim window with the lidar autopilot</b> (45 s, 1.1 m/s, no wobbles) — the reference driver that recorded the probe data. 4 collisions in this clip.") + """
</div>
""" + vid("video/closed_loop_data.mp4", "<b>Closed-loop data view</b> of the 150 s teacher run: left, the 192×108 <code>front_camera</code> (×3); right, the map — grey autopilot laps, purple path, cyan = the teacher's current 6.4 s plan (yellow = first 1 s), red × = collisions — with the latency and chain-of-causation of each call.") \
    + vid("video/openloop_slideshow.mp4", "<b>Open-loop slideshow</b>, 50 instants × 1.6 s. Top row: raw frames, P0 ego×10. Bottom row: the same instant with the ego car cropped out. Grey = 1.6 s history, green = what the car did (odometry), blue = the teacher's plan. Watch the CoC text change from 'lead vehicle' to 'curve' while the blue line stays straight.")
page2 = page.replace("<title>Alpamayo Sim Probe</title>", "<title>Alpamayo Sim Probe — Videos</title>")
page2 = page2.replace('.legend{', 'figure.vid video{width:100%;display:block;background:#000}\n.legend{')
page2 = page2.replace('<h2>1 · What was run</h2>', videos + '\n<h2>1 · What was run</h2>')
page2 = "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">" + page2.replace("<title>", "<title>", 1)
head_end = page2.index("</style>") + len("</style>")
page2 = page2[:head_end] + "</head><body>" + page2[head_end:] + "</body></html>"
out = Path("runs/report/alpamayo_sim_probe_videos.html"); out.write_text(page2)
print("wrote", out, round(len(page2)/1e6, 2), "MB")
