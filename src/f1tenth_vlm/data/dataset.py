"""Torch Dataset over packed shards. Teacher labels are the supervision."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..teacher.schema import MANEUVER_CLASSES, MANEUVER_FLIP


class F1TenthDistillDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", history: int = 4,
                 augment: dict | None = None):
        self.root = Path(root)
        self.history = history
        self.augment = augment or {}
        index = self.root / f"{split}.jsonl"
        if not index.exists():
            raise FileNotFoundError(f"{index} — run stage 4 (make pack) first")
        with index.open() as f:
            self.samples = [json.loads(line) for line in f]
        self.cls_to_idx = {c: i for i, c in enumerate(MANEUVER_CLASSES)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        image = self._load_frames(s["frames"][-self.history:])          # (T,3,H,W)
        scan = torch.tensor(s["scan_stack"][-self.history:], dtype=torch.float32)
        proprio = torch.tensor(s["proprio"][-self.history:], dtype=torch.float32)
        wp = torch.tensor(s["waypoints"], dtype=torch.float32)
        man = self.cls_to_idx[s["maneuver"]]

        if self.augment.get("horizontal_flip") and torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[-1])
            scan = torch.flip(scan, dims=[-1])
            wp[:, 1] *= -1
            man = self.cls_to_idx[MANEUVER_FLIP.get(s["maneuver"], s["maneuver"])]

        out = {
            "image": image, "scan": scan, "proprio": proprio,
            "waypoints": wp,
            "target_speed": torch.tensor(s["target_speed"], dtype=torch.float32),
            "maneuver": torch.tensor(man, dtype=torch.long),
            "confidence": torch.tensor(s.get("confidence", 1.0), dtype=torch.float32),
        }
        if "human_steer" in s:
            out["human_steer"] = torch.tensor(s["human_steer"], dtype=torch.float32)
        return out

    def _load_frames(self, paths: list[str]) -> torch.Tensor:
        import torchvision.io as io
        import torchvision.transforms.functional as TF
        frames = [TF.convert_image_dtype(io.read_image(str(self.root / p)), torch.float32)
                  for p in paths]
        return torch.stack(frames)
