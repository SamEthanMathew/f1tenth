"""TinyDrive — the deployed student. Small enough for 50 Hz on a Jetson."""
from __future__ import annotations

import torch
import torch.nn as nn


class LidarEncoder(nn.Module):
    """1D conv over the laser scan. Cheap, and it gives the student geometry the camera lacks."""

    def __init__(self, beams: int, downsample: int, hidden: int):
        super().__init__()
        self.downsample = downsample
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(64, hidden, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.out_dim = hidden

    def forward(self, scan: torch.Tensor) -> torch.Tensor:  # (B, beams)
        x = scan[:, :: self.downsample].unsqueeze(1)
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0).clamp(0.0, 10.0) / 10.0
        return self.net(x)


class TinyDrive(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.modalities = m["modalities"]
        feat = 0

        if "camera" in self.modalities:
            import torchvision
            bb = getattr(torchvision.models, m["camera_backbone"])(weights="DEFAULT")
            in_f = bb.fc.in_features
            bb.fc = nn.Linear(in_f, m["camera_out_dim"])
            self.camera = bb
            feat += m["camera_out_dim"]

        if "lidar" in self.modalities:
            le = m["lidar_encoder"]
            self.lidar = LidarEncoder(le["beams"], le["downsample"], le["hidden"])
            feat += self.lidar.out_dim

        # Proprioception: current speed + steer. Tiny, but it stabilises the speed head.
        self.proprio = nn.Sequential(nn.Linear(2, 32), nn.ReLU(inplace=True))
        feat += 32

        t = m["temporal"]
        self.gru = nn.GRU(feat, t["hidden"], batch_first=True)
        h = t["hidden"]

        hd = m["heads"]
        self.wp_head = nn.Linear(h, hd["waypoints"]["n"] * hd["waypoints"]["dim"])
        self.speed_head = nn.Linear(h, hd["speed"]["dim"])
        self.man_head = nn.Linear(h, hd["maneuver"]["n_classes"])
        self.n_wp, self.wp_dim = hd["waypoints"]["n"], hd["waypoints"]["dim"]

    def forward(self, image=None, scan=None, proprio=None):
        """image (B,T,3,H,W) · scan (B,T,beams) · proprio (B,T,2)"""
        ref = image if image is not None else scan
        B, T = ref.shape[:2]
        feats = []

        if "camera" in self.modalities:
            feats.append(self.camera(image.flatten(0, 1)).view(B, T, -1))
        if "lidar" in self.modalities:
            feats.append(self.lidar(scan.flatten(0, 1)).view(B, T, -1))
        feats.append(self.proprio(proprio.flatten(0, 1)).view(B, T, -1))

        seq, _ = self.gru(torch.cat(feats, dim=-1))
        h = seq[:, -1]
        return {
            "waypoints": self.wp_head(h).view(B, self.n_wp, self.wp_dim),
            "speed": self.speed_head(h).squeeze(-1),
            "maneuver_logits": self.man_head(h),
        }

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
