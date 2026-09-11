"""Distillation objective: teacher labels dominate, human demo regularises."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distill_loss(pred: dict, batch: dict, weights: dict,
                 confidence_weighting: bool = True) -> tuple[torch.Tensor, dict]:
    conf = batch.get("confidence")
    w = conf.view(-1, 1, 1) if (confidence_weighting and conf is not None) else 1.0

    parts: dict[str, torch.Tensor] = {}
    parts["waypoints_l1"] = (F.l1_loss(pred["waypoints"], batch["waypoints"],
                                       reduction="none") * w).mean()
    parts["speed_l1"] = F.l1_loss(pred["speed"], batch["target_speed"])
    parts["maneuver_ce"] = F.cross_entropy(pred["maneuver_logits"], batch["maneuver"])

    if "human_steer" in batch:
        # Implied steer from the first waypoint's lateral offset, vs. what the human did.
        implied = torch.atan2(pred["waypoints"][:, 0, 1], pred["waypoints"][:, 0, 0].clamp(min=1e-3))
        parts["human_drive_l1"] = F.l1_loss(implied, batch["human_steer"])

    total = sum(weights.get(k, 0.0) * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
