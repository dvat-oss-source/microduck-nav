"""tools.distill_accept: the judging rules, the refusals and one tiny nav.sim run.

    python -m tests.test_distill_accept

Also runs under pytest. Set MICRODUCK_ROOT as for test_sim.py. The last test simulates one trial per
policy in nav.sim with an untrained student (development seed 0).
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV))

from tools import distill_accept as da  # noqa: E402
from training import distill  # noqa: E402

TWO = ("walk", "deep_squat")


def _exits(fn, *words):
    try:
        fn()
    except (SystemExit, ValueError) as exc:
        for word in words:
            assert word in str(exc), f"{word!r} is not in {exc}"
        return
    raise AssertionError("no error")


def _row(passes, lost=0, trials=160, means=()):
    return da.score(passes, trials, lost=lost, failed_mean_limits=list(means))


def test_skill_rule(tmp_path):
    teacher = _row(160)
    good = da.judge_skill(teacher, _row(152, lost=2))
    assert good["pass"] and good["ratio_to_teacher"] == 0.95 and good["max_lost"] == 2
    assert not da.judge_skill(teacher, _row(151))["pass"]
    assert not da.judge_skill(teacher, _row(160, lost=3))["pass"]
    assert not da.judge_skill(teacher, _row(160, means=["ball_speed_peak_m_s"]))["pass"]
    # 95% of the teacher, not of the trials: 95% of 100 is 95.
    assert da.judge_skill(_row(100, lost=1), _row(95, lost=3))["pass"]
    assert not da.judge_skill(_row(100), _row(94))["pass"]
    # A teacher without a success gives no reference.
    assert not da.judge_skill(_row(0), _row(0))["criteria_met"]
    # A short run can meet the rule but cannot pass.
    short = da.judge_skill(_row(16, trials=16), _row(16, trials=16))
    assert short["criteria_met"] and not short["pass"]
    lo, hi = _row(152)["wilson95"]
    assert abs(lo - 0.904) < 1e-3 and abs(hi - 0.974) < 1e-3


def _rows(n, failed=0, lost=0):
    return [dict(passed=i >= failed, lost=i < lost) for i in range(n)]


def test_change_rule(tmp_path):
    assert da.judge_change(_rows(160, failed=8, lost=2))["pass"]
    assert not da.judge_change(_rows(160, failed=9))["pass"]
    assert not da.judge_change(_rows(160, failed=3, lost=3))["pass"]
    short = da.judge_change(_rows(16))
    assert short["criteria_met"] and not short["pass"]
    assert not da.judge_change(_rows(16, failed=1))["criteria_met"]
    assert not da.judge_change([])["criteria_met"]


def test_navsim_changes_by_the_part_of_the_fall(tmp_path):
    def trial(part=None, to="ok", back="ok"):
        return dict(fall_part=part, lost=part and "fall at 1.00 s",
                    changes=dict(walk_to_skill=dict(result=to), skill_to_walk=dict(result=back)))

    trials = [trial(), trial("skill", back="not reached"), trial("walk_after"),
              trial(to="timeout")]
    got = da.navsim_changes(trials)
    assert [r["passed"] for r in got["walk_to_skill"]] == [True, False, True, False]
    assert [r["lost"] for r in got["walk_to_skill"]] == [False, True, False, False]
    assert [r["passed"] for r in got["skill_to_walk"]] == [True, False, False, True]
    assert [r["lost"] for r in got["skill_to_walk"]] == [False, False, True, False]


def test_mjlab_changes_by_the_frame_of_the_loss(tmp_path):
    chain = distill.Chain("deep_squat", None, None, seed=3)
    chain.back_k = np.array([10, 10, 10, 10])
    chain.end_k = np.array([20, 20, 20, 20])
    chain.timeout = dict(walk_to_skill=np.array([False, False, False, True]),
                         skill_to_walk=np.zeros(4, dtype=bool))
    fell = np.zeros((30, 4), dtype=bool)
    fell[5, 1] = fell[15, 2] = fell[25, 0] = True  # env 0 falls after its episode
    trials = chain.trials(dict(fell=fell, other=np.zeros_like(fell)))
    assert [t["walk_to_skill"]["passed"] for t in trials] == [True, False, True, False]
    assert [t["walk_to_skill"]["lost"] for t in trials] == [False, True, False, False]
    assert [t["skill_to_walk"]["passed"] for t in trials] == [True, False, False, True]
    assert [t["skill_to_walk"]["lost"] for t in trials] == [False, False, True, False]


def test_walk_scores_compare_the_same_trials(tmp_path):
    def trial(env, lin, yaw=0.1, lost=None):
        return dict(seed=0, env=env, command=[0.3, 0.0, 0.0], lost=lost,
                    velocity_error_m_s=lin, yaw_error_rad_s=yaw)

    margin = da.WALK_MARGIN["velocity_error_m_s"]
    teacher = [trial(0, 0.04), trial(1, 0.06), trial(2, None, None, "fall at 0.50 s")]
    # The last one is compared with the teacher's mean of 0.05.
    student = [trial(0, 0.039 + margin), trial(1, 0.061 + margin), trial(2, 0.049 + margin)]
    t, s = da.walk_scores(teacher, student)
    assert (t["passes"], t["lost"], s["passes"], s["lost"]) == (2, 1, 2, 0)
    assert abs(t["mean_velocity_error_m_s"] - 0.05) < 1e-9
    _, s = da.walk_scores(teacher, [trial(0, 0.04, 0.3), trial(1, 0.04, lost="fall"), trial(2, None)])
    assert s["passes"] == 0 and s["lost"] == 1
    _exits(lambda: da.walk_scores(teacher, student[::-1]), "same walk trials")


def _checkpoint(path, skills):
    net = distill.Student(skills)
    distill.save(path, net, torch.optim.AdamW(net.parameters()), 0, None)
    return path


def test_refusals_happen_before_any_simulation(tmp_path):
    ckpt = _checkpoint(tmp_path / "student.pt", TWO)
    out = tmp_path / "out"
    base = [str(ckpt), "--out-dir", str(out)]
    for seed in ("4000", "1000,4009"):
        _exits(lambda: da.main([*base, "--skills", "walk,deep_squat", "--seeds", seed]), "reserved")
    _exits(lambda: da.main([*base, "--skills", "walk,bow_deep"]), "no teacher", "bow_deep")
    _exits(lambda: da.main([*base, "--skills", "deep_squat,kick_from_walk"]), "walk")
    assert not out.exists()
    _exits(lambda: da.main([*base, "--skills", "deep_squat,walk"]),
           "Incompatible skill mapping", "walk,deep_squat")
    assert not list(out.rglob("*.onnx")) and not (out / "report.json").exists()


def test_small_navsim_run_writes_a_complete_report(tmp_path):
    torch.manual_seed(0)
    ckpt = _checkpoint(tmp_path / "student.pt", TWO)
    out = tmp_path / "out"
    args = [str(ckpt), "--skills", "walk,deep_squat", "--seeds", "0", "--trials-per-seed", "1",
            "--sims", "navsim", "--dynamics", "infer", "--out-dir", str(out)]
    da.main(args)
    report = json.loads((out / "report.json").read_text())
    assert report["skill_order"] == list(TWO) and report["seeds"] == [0]
    assert report["command"].startswith("MICRODUCK_ROOT=")
    assert len(report["checkpoint"]["sha256"]) == 64
    for who in ("student", "teacher"):
        assert set(report["onnx"][who]) == set(TWO)
        assert all(len(v["sha256"]) == 64 for v in report["onnx"][who].values())
    for skill in TWO:
        row = report["skills"][skill]["navsim_infer"]
        for who in ("student", "teacher"):
            assert row[who]["trials"] == 1 and len(row[who]["wilson95"]) == 2
        assert "ratio_to_teacher" in row and not row["pass"]
    squat = report["skills"]["deep_squat"]["navsim_infer"]
    assert squat["student"]["walker_sha256"] == report["onnx"]["student"]["walk"]["sha256"]
    changes = report["changes"]["deep_squat"]["navsim_infer"]
    assert set(changes) == set(da.CHANGES) and changes["walk_to_skill"]["trials"] == 1
    assert not report["pass"] and not report["criteria_met"]  # mjlab was not run
    _exits(lambda: da.main(args), "exists")


TESTS = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                fn(Path(tmp))
                print("PASS", fn.__name__, flush=True)
            except Exception:
                failed += 1
                print("FAIL", fn.__name__, flush=True)
                traceback.print_exc()
    print("all passed" if not failed else f"{failed} failed", flush=True)
    sys.exit(1 if failed else 0)
