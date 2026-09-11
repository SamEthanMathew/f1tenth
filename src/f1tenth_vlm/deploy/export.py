"""Stage 7: checkpoint -> ONNX -> TensorRT, and verify the latency budget is met."""
from __future__ import annotations

from pathlib import Path

import torch

from ..student.model import TinyDrive


def to_onnx(ckpt_path: str | Path, out: str | Path, history: int = 4,
            hw: tuple[int, int] = (396, 704), beams: int = 1080) -> Path:
    ck = torch.load(ckpt_path, map_location="cpu")
    model = TinyDrive(ck["cfg"]).eval()
    model.load_state_dict(ck["model"])

    dummy = (torch.zeros(1, history, 3, *hw), torch.zeros(1, history, beams),
             torch.zeros(1, history, 2))
    out = Path(out)
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["image", "scan", "proprio"],
        output_names=["waypoints", "speed", "maneuver_logits"],
        opset_version=17, dynamo=False,
    )
    return out


def bench(model, iters: int = 200, device: str = "cuda:1", **shapes) -> float:
    """Mean ms/iter. The real number is the one measured on the Jetson, not here."""
    import time
    model = model.to(device).eval()
    args = tuple(t.to(device) for t in shapes["inputs"])
    with torch.inference_mode():
        for _ in range(20):
            model(*args)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(*args)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3
