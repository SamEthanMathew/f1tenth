import pytest
from pydantic import ValidationError

from f1tenth_vlm.teacher.schema import TeacherLabel, passes_quality
from f1tenth_vlm.teacher.client import extract_json


def _label(**kw):
    base = dict(sample_id="s0", session="sess00", t_ns=0, maneuver="straight",
                waypoints=[(0.3 * i, 0.0) for i in range(1, 11)], target_speed=2.5)
    base.update(kw)
    return TeacherLabel(**base)


def test_valid_label():
    assert _label().maneuver == "straight"


def test_rejects_backwards_waypoints():
    with pytest.raises(ValidationError):
        _label(waypoints=[(1.0, 0.0), (0.2, 0.0)])


def test_rejects_absurd_speed():
    with pytest.raises(ValidationError):
        _label(target_speed=42.0)


def test_quality_gate_catches_waypoint_jump():
    lab = _label(waypoints=[(0.0, 0.0), (5.0, 0.0)])
    ok, reason = passes_quality(lab, {"quality": {"max_waypoint_jump": 0.6}})
    assert not ok and reason == "waypoint_jump"


def test_extract_json_from_prose():
    assert extract_json('sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json("no json here") is None
