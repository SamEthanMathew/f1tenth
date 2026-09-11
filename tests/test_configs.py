from pathlib import Path

import yaml

from f1tenth_vlm.config import REPO_ROOT
from f1tenth_vlm.teacher.schema import MANEUVER_CLASSES


def test_all_configs_parse():
    files = list((REPO_ROOT / "configs").rglob("*.yaml"))
    assert files
    for f in files:
        assert yaml.safe_load(f.read_text()) is not None, f


def test_maneuver_head_matches_schema():
    cfg = yaml.safe_load((REPO_ROOT / "configs/student/tinydrive.yaml").read_text())
    assert cfg["model"]["heads"]["maneuver"]["n_classes"] == len(MANEUVER_CLASSES)


def test_horizon_matches_waypoint_head():
    data = yaml.safe_load((REPO_ROOT / "configs/data/track_default.yaml").read_text())
    student = yaml.safe_load((REPO_ROOT / "configs/student/tinydrive.yaml").read_text())
    assert data["horizon"]["n_waypoints"] == student["model"]["heads"]["waypoints"]["n"]
