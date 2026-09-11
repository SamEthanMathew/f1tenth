"""Alpamayo-2 teacher client.

Resolution order for weights:
  1. model.repo_id @ model.revision  (the real Alpamayo-2 release — pin it in the config)
  2. model.fallback.local_dir        (Cosmos-Reason2-2B already on disk)
  3. model.fallback.repo_id          (download)

STATUS: loading + generation path is written against the Qwen2.5-VL-style
AutoModelForImageTextToText interface that the Cosmos-Reason family uses. Verify against
the actual Alpamayo-2 model card before trusting stage-3 output.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.S)


@dataclass
class TeacherOutput:
    raw: str
    parsed: dict | None
    ok: bool
    reason: str = "ok"


def extract_json(text: str) -> dict | None:
    """VLMs like to wrap JSON in prose or fences. Take the outermost object."""
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class Alpamayo2Teacher:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = None
        self.processor = None

    def _resolve_source(self) -> tuple[str, str | None]:
        m = self.cfg["model"]
        fb = m.get("fallback", {})
        local = fb.get("local_dir")
        # Prefer the pinned real model; fall back so the pipeline is runnable today.
        if m.get("revision"):
            return m["repo_id"], m["revision"]
        if local and Path(local).exists():
            log.warning("Alpamayo-2 not pinned; using fallback %s", local)
            return local, None
        return fb.get("repo_id", m["repo_id"]), None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        src, rev = self._resolve_source()
        m = self.cfg["model"]
        dtype = getattr(torch, m.get("dtype", "bfloat16"))
        self.processor = AutoProcessor.from_pretrained(src, revision=rev, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            src, revision=rev, torch_dtype=dtype, trust_remote_code=True,
            attn_implementation=m.get("attn_implementation", "sdpa"),
        ).to(m.get("device", "cuda:0")).eval()
        log.info("teacher loaded from %s", src)

    def label_clip(self, frames, speed: float, steer: float, wp_cfg: dict) -> TeacherOutput:
        """frames: list[PIL.Image] ordered oldest -> newest."""
        import torch

        from . import prompts

        if self.model is None:
            raise RuntimeError("call load() first")

        inp = self.cfg["input"]
        msgs = prompts.build(
            n_frames=len(frames),
            dt=inp["frame_stride"] / 30.0,
            speed=speed, steer=steer,
            n_waypoints=wp_cfg["n_waypoints"], wp_dt=wp_cfg["dt"],
        )
        # Images ride along with the user turn; processor handles the vision tokens.
        msgs[-1]["content"] = [{"type": "image", "image": im} for im in frames] + \
                              [{"type": "text", "text": msgs[-1]["content"]}]

        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        batch = self.processor(text=[text], images=frames, return_tensors="pt").to(self.model.device)

        g = self.cfg["generate"]
        with torch.inference_mode():
            out = self.model.generate(
                **batch, max_new_tokens=g["max_new_tokens"],
                do_sample=g["temperature"] > 0, temperature=g["temperature"], top_p=g["top_p"],
            )
        gen = out[0][batch["input_ids"].shape[1]:]
        raw = self.processor.decode(gen, skip_special_tokens=True)
        parsed = extract_json(raw)
        return TeacherOutput(raw=raw, parsed=parsed, ok=parsed is not None,
                             reason="ok" if parsed else "no_json")
