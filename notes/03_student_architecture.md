# 03 — Student architecture: TinyDrive-Flow

The student mirrors the teacher's two-part structure — a perception/"reasoning" trunk and a
generative action head — at roughly 1/1000 the size. The mirroring is not cosmetic: it gives
each distillation signal a natural landing spot (decisions and reasoning embedding → the latent
bottleneck; trajectory samples → the flow head).

```
 camera (B,T,3,128,224) ─▶ ResNet-18 (ImageNet) ─▶ 256 ─┐
 lidar  (B,T,1080)      ─▶ 1D-CNN (existing)     ─▶ 128 ─┼─▶ concat ─▶ GRU(256) over T=4 ─▶ h_T (256)
 proprio (B,T,2)        ─▶ MLP                   ─▶ 32  ─┘                                     │
                                                                                               ▼
                                                     K=4 learned queries ─▶ 2-layer cross-attn over {h_1..h_T, per-modality feats} ─▶ z (K×128)
                                                                                               │
                        ┌──────────────────────────────┬──────────────────────────────┬────────┴─────────────────────────────┐
                        ▼                              ▼                              ▼                                      ▼
               maneuver head (7)             racing-line head (3)          reasoning proj (128→d_t)              anchored flow head
               [train-only]                  [train-only]                  cos to teacher embed [train-only]     anchor logits (A) + velocity net
                                                                                                                  2–4 Euler steps ─▶ waypoints (10,2)
                                                                                                                  speed head (1)
```

## Blocks

### Perception
- **Camera**: ResNet-18, ImageNet-pretrained, input 224×128 (keeps 16:9-ish, cheap). Global
  pool → 256. 11.2M params — this is most of the 15M budget. If the budget is tight after
  the head is added, the swap is RegNetX-400MF (~5M) or a width-0.5 ResNet-18; both are
  TensorRT-clean. Do **not** reach for ViTs at this size; they lose to convnets on Orin at
  these resolutions and are annoying under TRT fp16.
- **Lidar**: existing `LidarEncoder` (1D conv stack, 1080 beams downsampled ×4 → 128). Keep.
  End2Race's "sigmoid spatial pressure" normalisation (`1/(1+exp(k(r−r0)))` per beam, so near
  walls saturate to 1) is a one-line alternative to our `clamp/10` — include as a minor
  ablation, it's free.
- **Proprio**: speed, steer → 32. Keep.

### Temporal
GRU(256) over T=4 history frames. Keep. A transformer over 4 tokens adds nothing. We use
both the final state `h_T` and the per-step states as keys for the latent bottleneck.

### Latent "reasoning" bottleneck `z`
K=4 learned query vectors (dim 128), 2 layers of cross-attention over the T GRU states plus
the T per-modality features (so the queries can attend to lidar vs camera separately), then
self-attention among the K queries. Output `z ∈ R^{K×128}`, ~0.3M params.

This is the student's analogue of the teacher's CoC tokens. It exists so that the
training-only heads (below) shape a representation the action head then consumes — the same
mechanism as DiMA's BEAM tokens and Senna-2's feature-level alignment, just tiny.

Ablation knob: `latent.enabled: false` → heads attach directly to `h_T` (the current
scaffold).

### Training-only heads on `z` (dropped at export)
- `maneuver`: 7-way CE against the (geometrically derived) teacher maneuver.
- `racing_line_hint`: 3-way CE.
- `reasoning_proj`: Linear(K·128 → d_t), cosine loss to the teacher's mean-pooled reasoning
  hidden state. d_t ≈ 4096 for the Qwen3-VL-8B backbone; project the *teacher* side down to
  512 with a fixed random or PCA projection first so the student head stays small and the
  target isn't a needle in 4096-d.

### Action head: anchored flow matching
- **Anchors**: A=8 (try 16) trajectories (10×2) from k-means over all teacher samples in the
  train set, in the ego frame, speed-normalised (see `04`). Stored in the checkpoint as a
  buffer; exported with the model. This is Hydra-MDP's "planning vocabulary" and
  DiffusionDrive's "anchored Gaussian" in one.
- **Anchor classifier**: MLP(z → A logits). At inference pick argmax (or top-k for
  multi-hypothesis debugging).
- **Velocity net** `v_θ(a_τ, τ, z, anchor_id)`: 3-layer MLP, hidden 256, inputs = flattened
  noisy trajectory (20) + sinusoidal τ embedding + flattened z + anchor embedding. ~0.5M
  params.
- **Inference**: `a_0 = anchor + σ·ε`, truncated schedule from τ=τ0 (DiffusionDrive uses a
  truncated start rather than τ=0 pure noise), S=2–4 Euler steps → `a_1` = 10 waypoints.
  Each step is one tiny MLP forward. Cost ≈ S × 0.2 ms on Orin.
- **Speed head**: Linear(z → 1), m/s. Waypoint spacing already encodes speed, but the
  pure-pursuit controller wants an explicit target and it stabilises training.

Ablation knobs: `heads.action: regression | anchor_cls | anchored_flow`, `n_anchors`,
`flow_steps`, `flow_tau0`.

### Not in the model
The safety block (`deploy/ros_node.py`): lidar e-stop cone, steer-rate limit, dead-man
timeout. Hand-written, after the net, never learned, never "simplified."

## Budget

| Block | Params | Orin Nano fp16 TRT (est.) |
|---|---|---|
| ResNet-18 @ 224×128, ×4 frames (batched) | 11.2M | 3–4 ms (or cache the 3 past frames' features across ticks → ~1 ms) |
| Lidar 1D-CNN ×4 | 0.1M | <0.5 ms |
| GRU + proprio | 0.6M | <0.3 ms |
| Latent bottleneck | 0.3M | <0.3 ms |
| Flow head (4 steps) + anchor cls + speed | 0.6M | ~1 ms |
| **Total** | **~12.8M** | **~6 ms** ⇒ 50 Hz with margin |

Training-only heads (~0.6M with the 512-d reasoning proj) are excluded from the deployed
count. Measure, don't trust the estimates: `06_export.sh` must print params and TRT latency
and fail the run if `max_params_m`/`max_latency_ms` are exceeded.

**Feature caching**: the camera backbone runs on 4 frames per tick but 3 of them were seen
last tick. Cache per-frame features in the ROS node and only run the backbone on the newest
frame. That cuts camera cost 4× and is the difference between comfortable and marginal at
50 Hz. Export the backbone and the rest as two ONNX graphs to make this trivial.

## Forward pass (pseudocode)

```python
def forward(image, scan, proprio, n_steps=4):
    B, T = image.shape[:2]
    f_cam = cam(image.flatten(0,1)).view(B,T,-1)          # (B,T,256)
    f_lid = lidar(scan.flatten(0,1)).view(B,T,-1)         # (B,T,128)
    f_pro = proprio_mlp(proprio)                          # (B,T,32)
    seq, _ = gru(cat([f_cam, f_lid, f_pro], -1))          # (B,T,256)
    z = bottleneck(queries, keys=cat([seq, f_cam, f_lid])) # (B,K,128)

    anchor_logits = anchor_cls(z)                         # (B,A)
    a = anchors[anchor_logits.argmax(-1)] + sigma*randn   # (B,10,2)
    for tau in linspace(tau0, 1, n_steps+1)[:-1]:
        a = a + (1/n_steps) * v_theta(a, tau, z, anchor_id)
    return dict(waypoints=a, speed=speed_head(z), anchor_logits=anchor_logits,
                maneuver_logits=man_head(z), line_logits=line_head(z), z=z)
```

At export, `randn` is replaced by zeros (deterministic mean-of-mode) unless we deliberately
want stochastic driving; `man_head`, `line_head`, `reasoning_proj` are pruned.

## Interface to the controller

Output is 10 ego-frame waypoints at 0.1 s spacing + target speed. `ros_node.py` runs pure
pursuit on the waypoints with lookahead scaled by speed, clamps to `max_steer_rad`, then
applies the safety block. This is D2: the net never emits actuator commands directly, so the
same checkpoint drives sim and car.
