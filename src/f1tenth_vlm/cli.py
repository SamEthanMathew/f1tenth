"""`f1tenth-vlm <command>` — thin CLI over the pipeline stages."""
from __future__ import annotations

import logging

import typer

from . import config

app = typer.Typer(add_completion=False, help="Alpamayo-2 -> TinyDrive pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@app.command()
def info() -> None:
    """Print resolved paths, configs found, and GPU state."""
    import torch
    typer.echo(f"repo:   {config.REPO_ROOT}")
    for f in sorted((config.REPO_ROOT / "configs").rglob("*.yaml")):
        typer.echo(f"config: {f.relative_to(config.REPO_ROOT)}")
    typer.echo(f"cuda:   {torch.cuda.is_available()} "
               f"({torch.cuda.device_count()} device(s))")


@app.command()
def train(student: str = "configs/student/tinydrive.yaml",
          dataset: str = "data/datasets/track_default",
          run: str = "dev") -> None:
    from .train.loop import train as _train
    ckpt = _train(config.load(student), str(config.resolve(dataset)), run)
    typer.echo(f"best checkpoint: {ckpt}")


@app.command()
def export(ckpt: str, out: str = "checkpoints/dev/tinydrive.onnx") -> None:
    from .deploy.export import to_onnx
    typer.echo(f"wrote {to_onnx(ckpt, config.resolve(out))}")


if __name__ == "__main__":
    app()
