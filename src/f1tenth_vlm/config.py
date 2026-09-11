"""Config loading. YAML in configs/ is the single source of truth for knobs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open() as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path from a config value."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
