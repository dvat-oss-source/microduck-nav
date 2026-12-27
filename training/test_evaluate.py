"""Tests of the trial metrics and pass marks on made-up arrays with known answers.

    python -m training.test_evaluate
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np

from . import evaluate as ev
from . import marks

DT = 0.02


def make_R(T, n=1, period=0.0, **per_env):
    """A rollout in which nothing happens: standing still, both feet down, no contacts."""
    t = (np.arange(T)[:, None] + 1) * DT
    R = dict(
        ok=np.ones((T, n), bool), fell=np.zeros((T, n), bool), other=np.zeros((T, n), bool),
        nonfinite=np.zeros((T, n), bool), tilt=np.zeros((T, n)), roll=np.zeros((T, n)),
        pitch=np.zeros((T, n)), trunk_z=np.full((T, n), ev.STAND_Z), xy=np.zeros((T, n, 2)),
        yaw_b=np.zeros((T, n)), vxy_b=np.zeros((T, n, 2)), tip_z=np.full((T, n), 0.2),
        tip_w=np.zeros((T, n)), tip_trunk=np.zeros((T, n, 3)), feet_z=np.zeros((T, n, 2)),
        feet_c=np.ones((T, n, 2), bool), head_c=np.zeros((T, n), bool),
        belly=np.zeros((T, n), bool),
        phase=np.repeat((t / period) % 1.0 if period else 0 * t, n, axis=1),
        ball_p=np.zeros((T, n, 3)), ball_v=np.zeros((T, n, 3)),
        kick_dir=np.tile([1.0, 0.0], (T, n, 1)), period=period, dt=DT,
        load_g=np.full(n, np.nan), from_bank=np.ones(n, bool), skill_start=np.zeros(n, int),
        start_x=np.zeros(n), start_y=np.zeros(n), ball_x=np.zeros(n), ball_y=np.zeros(n))
    R.update(per_env)
    return R


def fall(R, i, frame):
    R["fell"][frame, i] = True
    R["ok"][frame:, i] = False


def records(task, R, seed=1000):
    n = R["ok"].shape[1]
    return ev.trial_records(task, R, DT, seed, [{} for _ in range(n)])


def test_fall_is_lost_and_stays_in_the_denominator():
    R = make_R(400, 2, period=4.0)
    drop = 0.05 * ((R["phase"] >= 0.3) & (R["phase"] <= 0.7))
    R["trunk_z"] = ev.STAND_Z - drop
    fall(R, 1, 250)  # in the second cycle, after its first one was good
    good, lost = records("deep_squat", R)
    assert good["passed"] and good["lost"] is None, good["failures"]
    assert not lost["passed"] and lost["lost"] == "fall at 5.02 s", lost["lost"]
    assert lost["values"]["standing_cycle_end_fraction"] == 0.5
    acc = marks.acceptance("deep_squat", [good, lost], {}, {})
    assert (acc["passes"], acc["trials"], acc["lost"]) == (1, 2, 1) and not acc["pass"]


def test_empty_measurement_is_null_and_fails():
    R = make_R(300, 1, period=4.0)
    R["ok"][:] = False  # no live frame at all
    R["other"][0] = True
    for task in ("deep_squat", "bow_deep", "dance_steps", "lie_down", "pick_from_walk",
                 "carry_walk", "kick_from_walk", "turn_fast"):
        (t,) = records(task, R)
        assert t["lost"].startswith("other termination") and not t["passed"], task
        for m in marks.limits(task):
            if m["per"] == "per trial" and m["name"] in ("mid_stride_start",
                                                         "standing_cycle_end_fraction"):
                continue  # measured even for a lost trial (bank row; "does not stand")
            if m["per"] == "per trial":
                assert not t["checks"][m["name"]], (task, m["name"], t["values"])
    (t,) = records("pick_from_walk", R)
    assert t["values"]["mouth_height_m"] is None and t["values"]["trunk_drift_m"] is None
    assert any("mouth_height_m: no measurement" in f for f in t["failures"])
    json.dumps(t, allow_nan=False)
    assert not marks.check(None, marks.limits("deep_squat")[0])
    assert not marks.check({}, marks.limits("deep_squat")[0])


def test_backward_bow_fails():
    for sign, passes in ((+1, True), (-1, False)):
        R = make_R(400, 1, period=4.0)
        R["pitch"][:] = sign * math.radians(25)
        R["pitch"][np.abs(R["phase"] - 0.5) > 0.2] = 0.0  # upright at the cycle ends
        (t,) = records("bow_deep", R)
        assert abs(t["values"]["hold_pitch_deg"]["cycle1"] - sign * 25) < 1e-6
        assert t["passed"] is passes, t["failures"]


def test_one_frame_spike_is_not_a_squat():
    R = make_R(400, 1, period=4.0)
    R["trunk_z"][[99, 299], 0] = ev.STAND_Z - 0.05
    (t,) = records("deep_squat", R)
    assert t["values"]["hold_in_band_s"] == {"cycle1": DT, "cycle2": DT}
    assert not t["checks"]["hold_in_band_s"]
    # The old one-frame maximum calls this a 5 cm squat.
    assert abs(ev._per_env(ev.STAND_Z - R["trunk_z"], R["ok"], np.max)[0] - 0.05) < 1e-9


def dance(swap: bool):
    """6 s at 1.2 s per cycle: each foot rises 24 mm in its half (or in the wrong one)."""
    R = make_R(300, 1, period=1.2)
    beat = np.sin(2 * np.pi * R["phase"][:, 0])
    z = 0.024 * np.stack([np.clip(beat, 0, None), np.clip(-beat, 0, None)], 1)
    if swap:
        z = z[:, ::-1]
    R["feet_z"][:, 0] = z
    R["feet_c"][:, 0] = z < 0.001
    (t,) = records("dance_steps", R)
    return t


def test_dance_foot_order():
    right, wrong = dance(False), dance(True)
    assert right["values"]["lifts_on_beat_fraction"] == 1.0, right["values"]
    assert right["passed"], right["failures"]
    assert wrong["values"]["lifts_on_beat_fraction"] == 0.0
    assert wrong["failures"] == ["lifts_on_beat_fraction: 0.0 (need >= 0.9 fraction)"]


def test_carry_load_groups():
    """Two seeds of 4 envs: index % 3 over the joined seeds mixes loads; by_load does not."""
    runs, trials = [], []
    for seed in (1000, 1001):
        load = np.array([10.0, 25.0, 40.0, 10.0])
        R = make_R(500, 4, load_g=load)
        R["vxy_b"][..., 0] = load / 100  # 0.10, 0.25, 0.40 m/s: the value names the load
        R["tip_trunk"][::2, :, 0] = 0.004  # +-2 mm about the mean
        runs.append(R)
        trials += records("carry_walk", R, seed)
    joined = ev._concat(runs)
    assert joined["load_g"].shape == (8,) and joined["ok"].shape == (500, 8)
    joined.update(names=[], act=np.zeros((500, 8, 15)))
    out = ev.carry_metrics(joined, DT)
    for g, envs in ((10, 4), (25, 2), (40, 2)):
        got = out["by_load"][f"{g}g"]
        assert got["envs"] == envs and abs(got["forward_velocity_mean_m_s"] - g / 100) < 1e-9
        assert abs(got["mouth_excursion_mm_peak"] - 2.0) < 1e-9
    assert out["payload_40g"]["envs"] == 2  # old key: indices 2 and 5 are a 40 g and a 25 g env
    assert abs(out["payload_40g"]["forward_velocity_mean_m_s"] - 0.325) < 1e-9
    acc = marks.acceptance("carry_walk", trials, {}, {}, baseline=trials)
    assert {k: v["trials"] for k, v in acc["loads"].items()} == {"10g": 4, "25g": 2, "40g": 2}
    assert acc["loads"]["10g"]["passes"] == 0 and acc["loads"]["25g"]["passes"] == 2
    assert acc["loads"]["25g"]["mean_limits"]["velocity_error_vs_walker"]["value"] == 1.0
    no_base = marks.acceptance("carry_walk", trials, {}, {})
    assert not no_base["loads"]["25g"]["mean_limits"]["velocity_error_vs_walker"]["passed"]


def kick(strike_frame, n=1, disp=0.5):
    R = make_R(300, n)
    R["ball_v"][strike_frame:strike_frame + 50, :, 0] = 1.0
    R["ball_p"][strike_frame:, :, 0] = np.minimum(np.arange(300 - strike_frame) * DT, disp)[:, None]
    return R


def test_kick_values_and_time_gain():
    (t,) = records("kick_from_walk", kick(9))
    v = t["values"]
    assert abs(v["time_to_strike_s"] - 0.2) < 1e-9 and abs(v["ball_displacement_m"] - 0.5) < 1e-9
    assert v["ball_displacement_angle_deg"] == 0.0 and t["passed"], t["failures"]
    (slow,) = records("kick_from_walk", kick(59))
    acc = marks.acceptance("kick_from_walk", [t], {}, {}, baseline=[slow])
    gain = acc["mean_limits"]["time_vs_stop_then_kick_s"]
    assert abs(gain["value"] + 1.0) < 1e-9 and gain["passed"]
    none = marks.acceptance("kick_from_walk", [t], {}, {})["mean_limits"]
    assert none["time_vs_stop_then_kick_s"]["value"] is None
    assert not none["time_vs_stop_then_kick_s"]["passed"]
    (miss,) = records("kick_from_walk", make_R(300))
    assert miss["values"]["ball_displacement_m"] is None and not miss["passed"]
    (cold,) = records("kick_from_walk", dict(kick(9), from_bank=np.zeros(1, bool)))
    assert cold["failures"] == ["mid_stride_start: False (need >= 1 bool)"]


def test_overall_needs_160_trials_and_152_passes():
    base = records("kick_from_walk", kick(59))[0]
    ok = records("kick_from_walk", kick(9))[0]
    miss = records("kick_from_walk", make_R(300))[0]

    def verdict(passed, failed):
        return marks.acceptance("kick_from_walk", [ok] * passed + [miss] * failed, {}, {},
                                baseline=[base] * 160)

    assert verdict(152, 8)["pass"] and not verdict(151, 9)["pass"]
    assert not verdict(152, 0)["pass"] and not verdict(160, 8)["pass"]
    lo, hi = verdict(152, 8)["wilson95"]
    assert round(lo, 3) == 0.904 and round(hi, 3) == 0.974


def test_turn_that_never_reaches_90_has_no_drift():
    R = make_R(1000)
    (t,) = records("turn_fast", R)
    assert t["values"]["drift_per_90_m"] is None and not t["checks"]["drift_per_90_m"]
    assert t["values"]["segments_reaching_90_fraction"] == 0.0
    R["yaw_b"][:, 0] = ev._turn_frames(1000, DT)  # follows the command exactly
    (t,) = records("turn_fast", R)
    assert t["passed"], t["failures"]
    assert t["values"]["drift_per_90_m"] == 0.0  # measured, so 0.0 is right
    agg = ev.summarize("turn_fast", dict(R, names=[], act=np.zeros((1000, 1, 15)),
                                         cmd_yaw=ev._turn_frames(1000, DT)[:, None],
                                         rew=np.zeros((1000, 1, 0)), jlim=np.zeros((1000, 1))), DT)
    means = marks.acceptance("turn_fast", [t], agg, {})["mean_limits"]
    assert all(m["passed"] for m in means.values()), means


def test_pick_drift_and_cycle():
    R = make_R(400, 1, period=4.0)
    R["tip_z"][100, 0] = 0.02
    R["tip_z"][300, 0] = 0.01  # second cycle: not this trial's pick
    R["xy"][50:, 0, 0] = 0.015
    (t,) = records("pick_from_walk", R)
    v = t["values"]
    assert v["mouth_height_m"] == 0.02 and abs(v["time_to_lowest_mouth_s"] - 101 * DT) < 1e-9
    assert abs(v["trunk_drift_m"] - 0.015) < 1e-12 and t["passed"], t["failures"]


def test_report_is_not_overwritten():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.json"
        assert ev.report_paths(out, False) == Path(d) / "x.trace.npz"
        out.write_text("{}")
        try:
            ev.report_paths(out, False)
        except SystemExit as e:
            assert "--overwrite" in str(e)
        else:
            raise AssertionError("replaced a report")
        ev.report_paths(out, True)


def test_every_limit_has_the_required_fields():
    for m in marks.MARKS:
        assert {"policy", "name", "limit", "unit", "per"} <= set(m)
        assert m["per"] in ("per trial", "mean") and m["policy"] in ev.TRIALS
    assert set(marks.MAX_LOST) == set(ev.TRIALS) == {m["policy"] for m in marks.MARKS}


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} tests passed")
