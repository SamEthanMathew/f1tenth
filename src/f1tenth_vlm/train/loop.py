"""Stage 5: distill the student. Single-GPU, bf16, nothing exotic."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import resolve
from ..data.dataset import F1TenthDistillDataset
from ..student.losses import distill_loss
from ..student.model import TinyDrive

log = logging.getLogger(__name__)


def train(cfg: dict, dataset_root: str, run: str) -> Path:
    t, dev = cfg["train"], cfg["train"]["device"]
    torch.manual_seed(t["seed"])

    ds_tr = F1TenthDistillDataset(dataset_root, "train",
                                  cfg["model"]["temporal"]["history"], cfg.get("augment"))
    ds_va = F1TenthDistillDataset(dataset_root, "val", cfg["model"]["temporal"]["history"])
    dl_tr = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True,
                       num_workers=t["num_workers"], pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=t["batch_size"], num_workers=t["num_workers"])

    model = TinyDrive(cfg).to(dev)
    budget = cfg["budget"]["max_params_m"] * 1e6
    if model.n_params() > budget:
        raise ValueError(f"TinyDrive has {model.n_params()/1e6:.1f}M params, budget is "
                         f"{budget/1e6:.0f}M — shrink the backbone or raise budget.max_params_m")
    log.info("student: %.2fM params", model.n_params() / 1e6)

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])

    ckpt_dir = resolve(t["ckpt_root"]) / run
    run_dir = resolve(t["run_root"]) / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(t["epochs"]):
        model.train()
        t0 = time.time()
        for step, batch in enumerate(dl_tr):
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=t["amp"] == "bf16"):
                pred = model(batch["image"], batch["scan"], batch["proprio"])
                loss, parts = distill_loss(pred, batch, cfg["distill"]["loss_weights"],
                                           cfg["distill"]["teacher_confidence_weighting"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            if step % t["log_every"] == 0:
                log.info("ep %d step %d loss %.4f %s", epoch, step, float(loss), parts)
        sched.step()

        val = evaluate(model, dl_va, cfg, dev)
        log.info("ep %d val %s (%.1fs)", epoch, val, time.time() - t0)
        (run_dir / "metrics.jsonl").open("a").write(json.dumps({"epoch": epoch, **val}) + "\n")

        if val["ade"] < best:
            best = val["ade"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch},
                       ckpt_dir / "tinydrive_best.pt")
    return ckpt_dir / "tinydrive_best.pt"


@torch.no_grad()
def evaluate(model, dl, cfg, dev) -> dict:
    """ADE/FDE on waypoints + maneuver accuracy. Open-loop only — see eval/closed_loop.py."""
    model.eval()
    ade = fde = acc = n = 0.0
    for batch in dl:
        batch = {k: v.to(dev) for k, v in batch.items()}
        pred = model(batch["image"], batch["scan"], batch["proprio"])
        err = (pred["waypoints"] - batch["waypoints"]).norm(dim=-1)
        b = err.shape[0]
        ade += float(err.mean(dim=1).sum()); fde += float(err[:, -1].sum())
        acc += float((pred["maneuver_logits"].argmax(-1) == batch["maneuver"]).sum()); n += b
    return {"ade": ade / n, "fde": fde / n, "maneuver_acc": acc / n}
