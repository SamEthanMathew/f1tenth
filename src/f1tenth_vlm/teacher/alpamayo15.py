"""Alpamayo-1.5 adapter: our frames + odometry -> model input dict -> trajectories + CoC.

Runs inside the alpamayo1.5 venv (scripts/00_teacher_env.sh), not the f1tenth env, so this
module imports nothing else from f1tenth_vlm. Contract mirrors alpamayo1_5.load_physical_aiavdataset:

  image_frames    uint8 (N_cams, 4, 3, H, W)     frames at t0-0.3, -0.2, -0.1, 0 s; no normalisation
  camera_indices  int64 (N_cams,)                1 = front wide 120 deg
  ego_history_xyz f32   (1, 1, 16, 3)            16 poses @ 0.1 s ending at t0, in the t0 frame
  ego_history_rot f32   (1, 1, 16, 3, 3)         R_t0^-1 R_t
  output pred_xyz       (1, n_sets, n_samples, 64, 3) in the t0 frame, 0.1 s spacing
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

FRONT_WIDE = 1
N_HIST = 16
N_FRAMES = 4


def _rz(yaw: np.ndarray) -> np.ndarray:
    """(T,) yaw -> (T,3,3) rotation about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def preprocess_frames(frames: np.ndarray, mode: str = "raw", mask: np.ndarray | None = None,
                      hood_rgb=(38, 38, 38)) -> np.ndarray:
    """Handle the sim's chase-style 'front camera' where the ego car fills the bottom of the frame.
    raw: as-is.  mask: paint the ego-car pixels a flat dark 'hood' colour.  crop: keep rows above the car."""
    if mode == "raw":
        return frames
    if mode == "blank":                      # control: no visual information at all
        return np.full_like(frames, 110)
    if mask is None:
        raise ValueError("mask required for frame_mode mask/crop")
    if mode == "mask":
        out = frames.copy(); out[:, mask > 0] = np.array(hood_rgb, np.uint8); return out
    if mode == "crop":
        top = int(np.flatnonzero(mask.any(1)).min()); return np.ascontiguousarray(frames[:, :top])
    raise ValueError(mode)


def load_mask(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    import cv2
    return (cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def to_local(xyz: np.ndarray, yaw: np.ndarray, t0: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """World poses -> ego frame at index t0. xyz (T,3), yaw (T,). Returns (xyz_local, rot_local)."""
    r0_inv = _rz(np.array([-yaw[t0]]))[0]
    xyz_local = (r0_inv @ (xyz - xyz[t0]).T).T
    rot_local = r0_inv[None] @ _rz(yaw)
    return xyz_local.astype(np.float32), rot_local.astype(np.float32)


@dataclass
class TeacherResult:
    pred_xyz: np.ndarray            # (n_samples, 64, 3), ego frame at t0, metres (ego_scale undone)
    cot: list[str]                  # one reasoning string per sample
    latency_s: float
    peak_mem_gb: float
    meta: dict = field(default_factory=dict)


class Alpamayo15Teacher:
    def __init__(self, repo_id: str = "nvidia/Alpamayo-1.5-10B", revision: str | None = None,
                 device: str = "cuda:1", device_map: str | None = None):
        self.repo_id, self.revision, self.device, self.device_map = repo_id, revision, device, device_map
        self.model = self.processor = None

    def load(self) -> None:
        from alpamayo1_5 import helper
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

        kw = dict(dtype=torch.bfloat16, revision=self.revision, attn_implementation="sdpa")
        if self.device_map:
            self.model = Alpamayo1_5.from_pretrained(self.repo_id, device_map=self.device_map, **kw)
        else:
            self.model = Alpamayo1_5.from_pretrained(self.repo_id, **kw).to(self.device)
        self.model.eval()
        self.processor = helper.get_processor(self.model.tokenizer)
        self._helper = helper

    def build_batch(self, frames: np.ndarray, hist_xyz: np.ndarray, hist_yaw: np.ndarray,
                    nav_text: str | None = None, ego_scale: float = 1.0) -> dict:
        """frames uint8 (4,H,W,3) oldest->newest; hist_xyz (16,3) world; hist_yaw (16,) rad."""
        assert frames.shape[0] == N_FRAMES and hist_xyz.shape[0] == N_HIST, (frames.shape, hist_xyz.shape)
        img = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)   # (4,3,H,W) uint8
        cam_idx = torch.tensor([FRONT_WIDE], dtype=torch.int64)
        xyz_l, rot_l = to_local(hist_xyz, hist_yaw)
        xyz_l = xyz_l * ego_scale                      # RQ6 mitigation: make 1/10-scale motion look full-size

        msgs = self._helper.create_message(img, camera_indices=cam_idx, nav_text=nav_text)
        tok = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False, continue_final_message=True,
            return_dict=True, return_tensors="pt")
        batch = {
            "tokenized_data": tok,
            "ego_history_xyz": torch.from_numpy(xyz_l)[None, None],
            "ego_history_rot": torch.from_numpy(rot_l)[None, None],
        }
        dev = self.device if not self.device_map else "cuda"
        return self._helper.to_device(batch, dev)

    @torch.no_grad()
    def predict(self, batch: dict, n_samples: int = 1, temperature: float = 0.6, top_p: float = 0.98,
                max_gen: int = 256, ego_scale: float = 1.0, seed: int = 0) -> TeacherResult:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, _rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=batch, top_p=top_p, temperature=temperature, num_traj_samples=n_samples,
                max_generation_length=max_gen, return_extra=True)
        lat = time.perf_counter() - t
        pred = xyz[0, 0].float().cpu().numpy() / ego_scale         # (n_samples, 64, 3)
        cot = [str(c) for c in np.asarray(extra["cot"]).reshape(-1)]
        peak = max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30
        return TeacherResult(pred, cot, lat, peak)


def smoke(device: str = "cuda:1", device_map: str | None = None, revision: str | None = None) -> None:
    """Synthetic 192x108 frames + straight 2 m/s history. Proves the model loads and runs on a 4090."""
    t = Alpamayo15Teacher(revision=revision, device=device, device_map=device_map)
    t0 = time.perf_counter(); t.load(); print(f"loaded in {time.perf_counter()-t0:.0f}s")
    print("params (B):", sum(p.numel() for p in t.model.parameters()) / 1e9)

    h, w = 108, 192
    yy = np.linspace(0, 255, h, dtype=np.float32)[:, None].repeat(w, 1)
    frames = np.stack([np.stack([yy, yy * 0.6, np.full_like(yy, 90)], -1)] * 4).astype(np.uint8)
    ts = np.arange(-15, 1) * 0.1
    hist_xyz = np.stack([2.0 * ts, np.zeros_like(ts), np.zeros_like(ts)], -1)   # 2 m/s straight
    hist_yaw = np.zeros(N_HIST)

    for scale in (1.0, 10.0):
        b = t.build_batch(frames, hist_xyz, hist_yaw, nav_text=None, ego_scale=scale)
        r = t.predict(b, n_samples=1, ego_scale=scale)
        print(f"\n--- ego_scale={scale}: {r.latency_s:.1f}s, peak {r.peak_mem_gb:.1f} GB, pred {r.pred_xyz.shape}")
        print("first 10 waypoints (x,y):\n", np.round(r.pred_xyz[0, :10, :2], 2))
        print("CoC:", r.cot[0][:600])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--device-map", default=None, help="e.g. auto, to split across both GPUs")
    p.add_argument("--revision", default=None)
    a = p.parse_args()
    smoke(a.device, a.device_map, a.revision)
