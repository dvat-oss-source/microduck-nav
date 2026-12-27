"""The approved limits of the eight single-skill policies (training/reports/pass_marks.md,
approved 2026-12-26) and the rules that judge an evaluation against them.

Do not change a number without a new approval.

"per trial": every trial must meet it to pass. "mean": one value for the whole run (a mean,
median or fraction over trials). A missing measurement (None) always fails.
"""

from __future__ import annotations

import numpy as np

from nav.stats import wilson_ci

TRIALS_REQUIRED = 160  # seeds 2000-2009 x 16; carry_walk: 160 for each load
MIN_PASSES = 152
MAX_LOST = dict(turn_fast=2, kick_from_walk=1, carry_walk=4, pick_from_walk=0, lie_down=1,
                deep_squat=0, bow_deep=0, dance_steps=1)


def _m(policy, name, op, limit, unit, per, **extra):
    return dict(policy=policy, name=name, op=op, limit=limit, unit=unit, per=per, **extra)


TRIAL, MEAN = "per trial", "mean"
_STANDING = lambda p: [  # "standing at >= 95% of cycle ends": each trial, and all cycle ends
    _m(p, "standing_cycle_end_fraction", ">=", 0.95, "fraction", TRIAL),
    _m(p, "standing_cycle_end_fraction", ">=", 0.95, "fraction", MEAN),
]
MARKS = [
    # turn_fast. Net yaw and drift are per trial and also the mean of each command segment
    # (evidence rows 2, 3, 6 and 8).
    _m("turn_fast", "net_yaw_ratio", "in", [0.90, 1.10], "ratio", TRIAL),
    _m("turn_fast", "net_yaw_ratio_reversal", "in", [0.85, 1.10], "ratio", TRIAL),
    _m("turn_fast", "segments_reaching_90_fraction", ">=", 1.0, "fraction", TRIAL),
    _m("turn_fast", "drift_per_90_m", "<=", 0.020, "m", TRIAL),
    _m("turn_fast", "net_yaw_ratio", "in", [0.90, 1.10], "ratio", MEAN),
    _m("turn_fast", "net_yaw_ratio_reversal", "in", [0.85, 1.10], "ratio", MEAN),
    _m("turn_fast", "drift_per_90_m", "<=", 0.020, "m", MEAN),
    _m("turn_fast", "time_to_90_s_median_at_1.57", "<=", 1.25, "s", MEAN),
    _m("turn_fast", "time_to_90_s_median_at_2.5", "<=", 0.85, "s", MEAN),
    _m("turn_fast", "reverse_frame_fraction", "<=", 0.15, "fraction", MEAN),
    _m("turn_fast", "snapback_runs", "<=", 0, "runs", MEAN),
    # kick_from_walk
    _m("kick_from_walk", "mid_stride_start", ">=", 1, "bool", TRIAL),
    _m("kick_from_walk", "ball_displacement_m", ">=", 0.30, "m", TRIAL),
    _m("kick_from_walk", "ball_displacement_angle_deg", "<=", 30.0, "deg", TRIAL),
    _m("kick_from_walk", "end_tilt_deg", "<", 5.0, "deg", TRIAL),
    _m("kick_from_walk", "end_trunk_height_m", ">=", 0.105, "m", TRIAL),
    _m("kick_from_walk", "ball_direction_error_deg", "<=", 15.0, "deg", MEAN),
    _m("kick_from_walk", "ball_speed_peak_m_s", ">=", 0.6, "m/s", MEAN),
    _m("kick_from_walk", "time_vs_stop_then_kick_s", "<=", -0.1, "s", MEAN),
    # carry_walk (each load)
    _m("carry_walk", "forward_velocity_m_s", ">=", 0.105, "m/s", TRIAL),
    _m("carry_walk", "mouth_excursion_mm", "<", 10.0, "mm", TRIAL),
    _m("carry_walk", "velocity_error_vs_walker", "<=", 1.0, "ratio", MEAN),
    # pick_from_walk
    _m("pick_from_walk", "mid_stride_start", ">=", 1, "bool", TRIAL),
    _m("pick_from_walk", "mouth_height_m", "<=", 0.0278, "m", TRIAL),
    _m("pick_from_walk", "trunk_drift_m", "<=", 0.020, "m", TRIAL),
    _m("pick_from_walk", "end_tilt_deg", "<", 5.0, "deg", TRIAL),
    _m("pick_from_walk", "end_trunk_height_m", ">=", 0.105, "m", TRIAL),
    _m("pick_from_walk", "head_contact_trial_fraction", "<=", 0.05, "fraction", MEAN),
    _m("pick_from_walk", "time_vs_stop_then_pick_s", "<=", -0.1, "s", MEAN),
    # lie_down
    _m("lie_down", "supported_prone_s", ">=", 5.0, "s", TRIAL),
    _m("lie_down", "head_contact_prone_fraction", "<=", 0.01, "fraction", TRIAL),
    *_STANDING("lie_down"),
    _m("lie_down", "descent_speed_m_s", "<=", 0.10, "m/s", TRIAL),
    # deep_squat
    _m("deep_squat", "hold_in_band_s", ">=", 1.2, "s", TRIAL, band_m=[0.04, 0.06]),
    *_STANDING("deep_squat"),
    # bow_deep
    _m("bow_deep", "hold_pitch_deg", "in", [22.0, 28.0], "deg", TRIAL),
    _m("bow_deep", "hold_roll_deg", "<=", 5.0, "deg", TRIAL),
    _m("bow_deep", "both_feet_contact_fraction", ">=", 0.98, "fraction", TRIAL),
    *_STANDING("bow_deep"),
    # dance_steps
    _m("dance_steps", "foot_clearance_m", "in", [0.018, 0.030], "m", TRIAL),
    _m("dance_steps", "lifts_per_s", "in", [0.75, 0.92], "1/s", TRIAL),
    _m("dance_steps", "foot_changes_per_s", ">=", 1.35, "1/s", TRIAL),
    _m("dance_steps", "lifts_on_beat_fraction", ">=", 0.90, "fraction", TRIAL),
    _m("dance_steps", "flight_fraction", "<=", 0.02, "fraction", TRIAL),
    _m("dance_steps", "drift_m", "<=", 0.05, "m", TRIAL),
]


def limits(policy: str) -> list[dict]:
    return [m for m in MARKS if m["policy"] == policy]


def check(value, mark: dict) -> bool:
    """A dict value (one entry per segment, foot or cycle) passes only if every entry does."""
    if isinstance(value, dict):
        return bool(value) and all(check(v, mark) for v in value.values())
    if value is None or not np.isfinite(value):
        return False
    op, lim, eps = mark["op"], mark["limit"], 1e-9
    if op == "in":
        return lim[0] - eps <= value <= lim[1] + eps
    if op == ">=":
        return bool(value >= lim - eps)
    if op == "<=":
        return bool(value <= lim + eps)
    if op == "<":
        return bool(value < lim)
    raise ValueError(op)


def _text(mark: dict) -> str:
    return f"{mark['op']} {mark['limit']} {mark['unit']}"


def judge_trial(policy: str, trial: dict) -> dict:
    """Add "checks", "failures" and "passed" to a trial with "lost" and "values"."""
    checks, failures = {}, []
    if trial["lost"]:
        failures.append(f"lost: {trial['lost']}")
    for m in limits(policy):
        if m["per"] != TRIAL:
            continue
        value = trial["values"].get(m["name"])
        ok = checks[m["name"]] = check(value, m)
        if not ok:
            shown = "no measurement" if value is None or value == {} else value
            failures.append(f"{m['name']}: {shown} (need {_text(m)})")
    trial.update(checks=checks, failures=failures, passed=not failures)
    return trial


# ---------------------------------------------------------------- mean limits


def _values(trials, name, key=None, lost_too=True):
    out = []
    for t in trials:
        v = t["values"].get(name)
        if key is not None and v is not None:
            v = v.get(key)
        if v is not None and (lost_too or not t["lost"]):
            out.append(v)
    return out


def _stat(x, fn=np.mean):
    return float(fn(x)) if len(x) else None


def _by_key(trials, name, fn=np.mean):
    keys = []
    for t in trials:
        keys += [k for k in (t["values"].get(name) or {}) if k not in keys]
    return {k: _stat(_values(trials, name, k), fn) for k in keys}


def _time_gain(trials, baseline, name):
    """median(skill) - median(baseline), over the trials that are not lost and have a time."""
    if baseline is None:
        return None
    a = _stat(_values(trials, name, lost_too=False), np.median)
    b = _stat(_values(baseline, name, lost_too=False), np.median)
    return None if a is None or b is None else a - b


def mean_values(policy, trials, aggregate, per_seed, baseline) -> dict:
    """Value of each mean limit. baseline = the baseline trials (same load for carry_walk)."""
    out = {}
    if policy == "turn_fast":
        for name in ("net_yaw_ratio", "net_yaw_ratio_reversal", "drift_per_90_m_by_segment"):
            out[name.removesuffix("_by_segment")] = _by_key(trials, name)
        t90 = _by_key(trials, "time_to_90_s", np.median)
        for speed in ("1.57", "2.5"):
            out[f"time_to_90_s_median_at_{speed}"] = {k: v for k, v in t90.items() if speed in k}
        task = aggregate["task"]
        out["reverse_frame_fraction"] = {
            k: v["reverse_frame_fraction"] if v["segments"] else None
            for k, v in task.items() if isinstance(v, dict)}
        runs = [aggregate, *per_seed.values()]
        out["snapback_runs"] = sum(bool(r["task"]["snapback_exploit"]) for r in runs)
    elif policy == "kick_from_walk":
        for name in ("ball_direction_error_deg", "ball_speed_peak_m_s"):
            out[name] = _stat(_values(trials, name))
        out["time_vs_stop_then_kick_s"] = _time_gain(trials, baseline, "time_to_strike_s")
    elif policy == "carry_walk":
        a = _stat(_values(trials, "velocity_error_m_s"))
        b = None if baseline is None else _stat(_values(baseline, "velocity_error_m_s"))
        out["velocity_error_vs_walker"] = None if a is None or not b else a / b
    elif policy == "pick_from_walk":
        out["head_contact_trial_fraction"] = _stat(_values(trials, "head_contact"))
        out["time_vs_stop_then_pick_s"] = _time_gain(trials, baseline, "time_to_lowest_mouth_s")
    if any(m["name"] == "standing_cycle_end_fraction" for m in limits(policy)):
        v = _values(trials, "standing_cycle_end_fraction")
        out["standing_cycle_end_fraction"] = _stat(v) if len(v) == len(trials) else None
    return out


def _block(policy, trials, aggregate, per_seed, baseline) -> dict:
    n, passes = len(trials), sum(t["passed"] for t in trials)
    lost = sum(bool(t["lost"]) for t in trials)
    values = mean_values(policy, trials, aggregate, per_seed, baseline)
    means = {m["name"]: dict(value=values.get(m["name"]), op=m["op"], limit=m["limit"],
                             unit=m["unit"], passed=check(values.get(m["name"]), m))
             for m in limits(policy) if m["per"] == MEAN}
    out = dict(passes=passes, trials=n, wilson95=list(wilson_ci(passes, n)), lost=lost,
               max_lost=MAX_LOST[policy], min_passes=MIN_PASSES, trials_required=TRIALS_REQUIRED,
               mean_limits=means)
    out["pass"] = bool(n == TRIALS_REQUIRED and passes >= MIN_PASSES and lost <= MAX_LOST[policy]
                       and all(v["passed"] for v in means.values()))
    return out


def acceptance(policy, trials, aggregate, per_seed, baseline=None) -> dict:
    """baseline: the "trials" list of the baseline report, or None."""
    if policy != "carry_walk":
        return _block(policy, trials, aggregate, per_seed, baseline)
    # carry_walk: the counts and mean limits apply to each load on its own.
    loads = {}
    for g in sorted({t["load_g"] for t in trials}):
        base = None if baseline is None else [t for t in baseline if t["load_g"] == g]
        loads[f"{g:g}g"] = _block(policy, [t for t in trials if t["load_g"] == g],
                                  aggregate, per_seed, base)
    passes, n = sum(t["passed"] for t in trials), len(trials)
    return dict(passes=passes, trials=n, wilson95=list(wilson_ci(passes, n)),
                lost=sum(bool(t["lost"]) for t in trials), loads=loads,
                mean_limits={k: v["mean_limits"] for k, v in loads.items()},
                **{"pass": bool(len(loads) == 3 and all(v["pass"] for v in loads.values()))})
