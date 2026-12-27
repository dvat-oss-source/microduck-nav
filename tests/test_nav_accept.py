"""tools.nav_accept: reserved seeds, repeatable trials, and how a trial is failed or lost.

Run: cd ~/projects/microduck-nav && python -m pytest tests/test_nav_accept.py -q
(the microduck_rl .venv has no pytest: put one on PYTHONPATH; set MICRODUCK_ROOT as for test_sim.py)
Only development seeds (0-9) are run.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV))

from tools import nav_accept as na  # noqa: E402

EXPORTS = NAV / "training/runs/exports"
KICK = EXPORTS / "kick_from_walk/c03_model_1998/kick_from_walk.onnx"
SQUAT = EXPORTS / "deep_squat/c10_model_1998/deep_squat.onnx"


def _need(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"no export {path}")
    return path


@pytest.mark.parametrize("seed", [2000, 2009])
def test_reserved_seeds_are_refused(seed, tmp_path):
    with pytest.raises(SystemExit, match="reserved"):
        na.main(["deep_squat", str(SQUAT), "--seeds", str(seed), "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="reserved"):
        na.run("deep_squat", "training", [1000, seed], 1, onnx=SQUAT)
    assert not list(tmp_path.iterdir())
    na.check_seeds([seed], final=True)          # only the check: no reserved seed is simulated


def test_variation_is_repeatable_and_in_range():
    a = na.draw_trials(3, 16)
    assert a == na.draw_trials(3, 16) and a[:2] == na.draw_trials(3, 2) and a != na.draw_trials(4, 16)
    for d in a:
        assert 6.5 <= d["vin"] <= 8.2 and 0.0 <= d["vin_drop_gain"] <= 0.2
        for v, key in zip(d["walk_cmd"], ("vx", "vy", "wz")):
            assert na.CMD_RANGE[key][0] <= v <= na.CMD_RANGE[key][1]
        assert na.WALK_STEPS[0] <= d["walk_steps"] <= na.WALK_STEPS[1]
        assert max(abs(v) for v in d["ball_noise"]) <= na.BALL_NOISE_M
    assert len({d["walk_steps"] for d in a}) > 4 and len({d["sim_seed"] for d in a}) == 16


@pytest.mark.parametrize("dynamics", ["training", "infer"])
def test_two_equal_runs_give_equal_results(dynamics):
    args = ("kick_from_walk", dynamics, [0], 2)
    a = na.run(*args, onnx=_need(KICK))
    b = na.run(*args, onnx=KICK)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # the order of the trials does not change a trial
    r = na.Runner("kick_from_walk", dynamics, onnx=KICK)
    draws = na.draw_trials(0, 2)
    second = r.trial(draws[1])[0]
    assert na.ev._clean(second) == a["trials"][1]


def test_kick_trial_parts_and_ball():
    report = na.run("kick_from_walk", "training", [0], 2, onnx=_need(KICK))
    base = na.run("kick_from_walk", "training", [0], 2, baseline=True)
    for t, b in zip(report["trials"], base["trials"]):
        assert t["start_sha1"] == b["start_sha1"]               # the same state at the decision
        assert t["values"]["mid_stride_start"] is True
        assert t["changes"]["walk_to_skill"] == dict(mode="midstride", result="ok", duration_s=0.0)
        assert b["changes"]["walk_to_skill"]["mode"] == "settle"
        assert b["values"]["time_to_strike_s"] > b["changes"]["walk_to_skill"]["duration_s"]
        for x in (t, b):
            assert x["ball"]["moved_before_contact_m"] <= na.BALL_STILL_M
            assert x["ball"]["first_contact"]["body"] and x["ball"]["first_contact"]["time_s"] > 0
    paired = na.run("kick_from_walk", "training", [0], 2, onnx=KICK, baseline_report=base)
    assert paired["acceptance"]["mean_limits"]["time_vs_stop_then_kick_s"]["value"] < 0
    assert paired["accepted"] is False                          # 2 trials are not 160


def test_a_timeout_of_the_change_fails_the_trial():
    r = na.Runner("deep_squat", "training", onnx=_need(SQUAT))
    draw = na.draw_trials(0, 1)[0]
    good = r.trial(draw)[0]
    assert good["passed"], good["failures"]
    r.s.switch_policy = lambda key, mode="settle", **kw: False
    bad = r.trial(draw)[0]
    assert not bad["passed"] and bad["lost"] is None
    assert bad["failures"] == ["change walk to skill: timeout", "change skill to walk: timeout"]


@pytest.mark.parametrize("part", ["walk_before", "walk_after"])
def test_a_fall_in_any_part_is_a_lost_trial(part):
    r = na.Runner("deep_squat", "training", onnx=_need(SQUAT))
    step = r._step

    def push(command):
        if r.part == part and r.t_steps % 500 < 500:
            q = r.s.data.qpos
            a = math.radians(100)
            q[r.s.fj_qadr + 3:r.s.fj_qadr + 7] = [math.cos(a / 2), math.sin(a / 2), 0, 0]
        return step(command)

    r._step = push
    t = r.trial(na.draw_trials(0, 1)[0])[0]
    assert t["lost"].startswith("fall") and t["fall_part"] == part and not t["passed"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
