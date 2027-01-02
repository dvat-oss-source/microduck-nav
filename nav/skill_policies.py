"""The "mouth-v1" (65 -> 15) skill policies: how each one is driven, and loading a file by path.

A file loaded here has no lock entry: it is for evaluation before acceptance. Its md5 is taken at
load time and recorded in Sim.provenance(). Accepted policies get a policies.lock.json entry; Sim
then completes it with the SKILL_SPECS row of its ONNX metadata "task_id".
"""

from __future__ import annotations

from pathlib import Path

from . import policies as pol

# command_mode as in policies.py. robot: the model the training task uses (microduck_rl).
# period_s: training/tasks.py PERIOD; pick_from_walk and grasp_* keep the ground-pick period (4 s).
# obs_lag_max: largest IMU observation lag of the task, in policy steps (dynamics="training" only).
_PHASE = dict(command_mode="phase", end_phase=1.0, obs_lag_max=3)
SKILL_SPECS: dict[str, dict] = {
    # Only the combined policy (training/distill.py) has a 65/15 walk; the other tasks train alone.
    "walk": dict(kind="walk", command_mode="twist", robot="walk", obs_lag_max=1),
    "turn_fast": dict(kind="walk", command_mode="twist", robot="walk", obs_lag_max=1),
    "carry_walk": dict(kind="walk", command_mode="twist", robot="walk", obs_lag_max=1,
                       head_pose=(0.0, -0.2, 0.0, 0.0)),     # the only head command it trained with
    "kick_from_walk": dict(kind="kick_right", command_mode="zero", robot="groundcontact", obs_lag_max=1,
                           duration_s=3.0, needs_ball=True),
    "pick_from_walk": dict(_PHASE, kind="pick", robot="groundcontact", period_s=4.0),
    "lie_down": dict(_PHASE, kind="lie_down", robot="allcollisions", period_s=12.0),
    "deep_squat": dict(_PHASE, kind="deep_squat", robot="groundcontact", period_s=4.0),
    "bow_deep": dict(_PHASE, kind="bow_deep", robot="groundcontact", period_s=4.0),
    "dance_steps": dict(_PHASE, kind="dance_steps", robot="groundcontact", period_s=1.2),
    # grasp: the policy drives the jaw (the exports say mouth="robot"), and the grip needs the mouth
    # collision shapes of the training (Sim(grasp_object=True)).
    "grasp_v2": dict(_PHASE, kind="grasp_v2", robot="allcollisions", period_s=4.0, mouth="policy", grip=True),
    "grasp_v3": dict(_PHASE, kind="grasp_v3", robot="allcollisions", period_s=4.0, mouth="policy", grip=True),
}


def with_spec(entry: dict) -> dict:
    """A 65/15 lock entry, completed with the defaults of its task."""
    task = entry.get("task") or (entry.get("metadata_raw") or {}).get("task_id")
    return {**SKILL_SPECS.get(task, {}), **entry, "task": task}


def entry_from_file(path: str | Path, task: str | None = None, **overrides) -> dict:
    """Lock-like entry for a mouth-v1 ONNX file. `task` defaults to the metadata "task_id".

    overrides: command_mode, period_s, end_phase, duration_s, kind, robot, head_pose, obs_lag_max.
    Raises PolicyLockError for a missing file, another layout or shape, or an unknown task.
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise pol.PolicyLockError(f"policy file {p} missing")
    info = pol._onnx_info(p)
    layout = pol.check_layout(p.name, info["obs_dim"], info["action_dim"], info["metadata_raw"])
    if layout != pol.MOUTH_LAYOUT:
        raise pol.PolicyLockError(f"{p.name}: only {pol.MOUTH_LAYOUT!r} (65/15) files load by path; "
                                  "a 61/14 policy needs a policies.lock.json entry")
    task = task or info["metadata_raw"].get("task_id")
    entry = {**SKILL_SPECS.get(task, {}), **overrides, **info,
             "task": task, "path": str(p), "md5": pol.md5_file(p), "size_bytes": p.stat().st_size}
    entry.setdefault("kind", task)
    if "command_mode" not in entry:
        raise pol.PolicyLockError(f"{p.name}: unknown task {task!r}; pass task= one of {sorted(SKILL_SPECS)}, "
                                  "or command_mode=")
    return entry
