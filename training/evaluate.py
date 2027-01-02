"""Closed-loop evaluation of a MicroDuck policy ONNX in mjlab, on CPU.

    python -m training.evaluate TASK ONNX [--seeds 1000-1009] [--envs 16; carry_walk 48]
                                [--seconds S] [--out reports/eval/TASK.json] [--overwrite]
                                [--start mid-stride|mix] [--baseline reports/eval/baselines/X.json]

ONNX: obs [B,65] -> action [B,15], normalizer baked in (see mjlab_microduck/export.py).
Every control step the batch goes through onnxruntime on CPU, the output is clipped to the
task's joint action clip, and the envs step on CPU with build(TASK, play=True).

Commands are forced through the command manager terms (their buffers and time_left), never by
writing env.cfg. Auto reset is off. An env that falls (fell_over termination, or projected
gravity z > -0.5; lie_down's planned prone window is exempt) or terminates is frozen for the
rest of its seed run and its later steps are not counted. Seeds default to held-out 1000+
(the training seed is 1).

The JSON report goes to --out. A trace (root pose and servo positions at 50 Hz, env 0 of the
first seed listed, plus up to 3 failed trials in the failed_* arrays) goes next to it as
<stem>.trace.npz. An existing report is not replaced unless --overwrite is given.

Each seed builds its own env with cfg.seed = seed, so a run gives the same numbers again.
Reports made before 2026-12-26 did not seed the env: their startup randomization was random,
and their decimal values cannot be reproduced exactly.

For the eight single-skill policies the report also has "trials" (measured values and one pass
or fail for each per-trial limit of training/marks.py) and "acceptance". kick_from_walk and
pick_from_walk start mid-stride from the walking bank in every trial; --start mix gives the
training reset mix (about 70% bank), as in reports made before 2026-12-26. Their time limits,
and the carry_walk velocity error limit, need --baseline (see training/baselines.py).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp

from . import marks
from .handoff import load as load_bank
from .tasks import SKILLS, build

NAV = Path(__file__).resolve().parents[1]
DEFAULT_BANK = NAV / "training" / "banks" / "walk.npz"
OBS_DIM = 65
ACT_DIM = layout.N_JOINTS  # 15
TASKS = SKILLS
SECONDS = dict(
    turn_fast=20.0,  # one full turn cycle (see TURN_CYCLE)
    kick_from_walk=6.0,
    carry_walk=10.0,
    pick_from_walk=8.0,
    lie_down=24.0,  # two 12 s cycles
    deep_squat=8.0,
    bow_deep=8.0,
    dance_steps=6.0,
    grasp_v2=8.0,
    grasp_v3=8.0,
)
GRASP = ("grasp_v2", "grasp_v3")
# Ground-pick family: the twist command is a cyclic phase signal, not a velocity.
PHASE_TASKS = ("pick_from_walk", *GRASP, "lie_down", "deep_squat", "bow_deep", "dance_steps")
PAYLOADS = (0.01, 0.025, 0.04)  # kg, carry_walk groups (env i gets PAYLOADS[i % 3])
STAND_Z = 0.115  # m, standing trunk height used by the gesture reward in tasks.py
CARRY_HEAD_PITCH = -0.2  # rad, fixed head_pose command in tasks.velocity("carry_walk")
CARRY_CMD = (0.15, 0.0, 0.0)  # forward walk used for carry_walk (eval default)
# (duration s, yaw command rad/s). The last two entries form one reversal (+2.5 -> -2.5).
TURN_CYCLE = ((4.0, 1.57), (4.0, -1.57), (4.0, 2.5), (4.0, -2.5), (1.5, 2.5), (2.5, -2.5))
TURN_LABELS = ("+1.57", "-1.57", "+2.5", "-2.5", "+2.5 before reversal", "-2.5 reversal")
MOUTH_IDLE = layout.MOUTH_CLOSED - layout.MOUTH_HOME  # the daemon's idle mouth: closed
JOINT_LIMIT_MARGIN = 0.02  # rad from a soft limit that counts as a limit hit
HEAD_FORCE_N = 1.0  # head floor contact threshold (head_impact_penalty in the ground-pick cfg)
FALL_GRAVITY_Z = -0.5
FROM_WALK = ("kick_from_walk", "pick_from_walk")
FINAL_SEEDS = tuple(range(4000, 4010))  # 2000-2009 were used up by repeated final runs
STRIKE_SPEED = 0.2  # m/s, ball speed that counts as a strike
KICK_WINDOW_S = 2.0  # ball displacement is measured this long after the strike
STANDING_TILT_DEG, STANDING_Z = 5.0, 0.105  # "standing": tilt below, trunk height at least
PER_ENV = ("skill_start", "load_g", "from_bank", "start_x", "start_y", "ball_x", "ball_y")


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"no seeds in {text!r}")
    return seeds


class OnnxPolicy:
    """obs [B,65] -> action [B,15] on CPU. Batches the rows when the graph is fixed to batch 1."""

    def __init__(self, path: Path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (inp,) = self.session.get_inputs()
        (out,) = self.session.get_outputs()
        if inp.shape[-1] != OBS_DIM or out.shape[-1] != ACT_DIM:
            raise ValueError(f"{path}: expected obs [B,{OBS_DIM}] -> action [B,{ACT_DIM}], "
                             f"got {inp.shape} -> {out.shape}")
        self.input, self.output = inp.name, out.name
        self.fixed_batch_one = inp.shape[0] == 1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.fixed_batch_one and len(x) > 1:
            a = np.concatenate([self._run(row[None]) for row in x])
        else:
            a = self._run(x)
        if a.shape != (len(x), ACT_DIM) or not np.isfinite(a).all():
            raise ValueError("policy returned a bad or non-finite action")
        return a

    def _run(self, x: np.ndarray) -> np.ndarray:
        (a,) = self.session.run([self.output], {self.input: x})
        return np.asarray(a, dtype=np.float32)


# ---------------------------------------------------------------- env helpers


def _sites(env, names):
    cfg = SceneEntityCfg("robot", site_names=tuple(names))
    cfg.resolve(env.scene)
    return list(cfg.site_ids)


def _objects(env) -> list[int]:
    found = []
    for i in range(8):
        try:
            env.scene[f"obj{i}"]
        except Exception:
            break
        found.append(i)
    return found


def _found(env, name: str, n: int, cols: int | None = None) -> np.ndarray:
    """Contact 'found' per env (any slot, or the first `cols` slots). Raises if the sensor is
    missing: a silent zero would hide a contact metric that was never measured."""
    found = env.scene[name].data.found
    if found is None:
        raise RuntimeError(f"sensor {name!r} does not record 'found'")
    f = found.reshape(n, -1) > 0
    return f.any(dim=1).numpy() if cols is None else f[:, :cols].numpy()


def _head_contact(env, n: int) -> np.ndarray:
    """Head-floor contact as the training reward reads it: summed force norm > 1 N (the
    head_impact_penalty threshold). The sensor records force only, so 'found' is unused."""
    force = env.scene["head_impact_contact"].data.force
    return (force.sum(dim=1).norm(dim=-1) > HEAD_FORCE_N).numpy()


def _fell_over(env, n: int) -> torch.Tensor:
    try:
        return env.termination_manager.get_term("fell_over").bool()
    except Exception:
        return torch.zeros(n, dtype=torch.bool)


def _phase(twist) -> torch.Tensor:
    c = twist.command
    return (torch.atan2(c[:, 1], c[:, 0]) / (2 * math.pi)) % 1.0


def _set_twist(term, lin_x: float, lin_y: float, yaw: float) -> None:
    term.vel_command_b[:, 0] = lin_x
    term.vel_command_b[:, 1] = lin_y
    term.vel_command_b[:, 2] = yaw
    term.vel_command_w[:] = term.vel_command_b
    for flag in ("is_standing_env", "is_forward_env", "is_world_env", "is_heading_env"):
        if hasattr(term, flag):
            getattr(term, flag)[:] = False
    term.time_left[:] = 1e9  # no resample during the run


def _set_pose(term, value) -> None:
    value = torch.as_tensor(value, dtype=torch.float32)
    for name in ("_command", "_raw"):
        buf = getattr(term, name, None)
        if isinstance(buf, torch.Tensor):
            buf[:] = value.expand_as(buf)
    term.time_left[:] = 1e9


def _force(env, task: str, yaw: float) -> None:
    cm = env.command_manager
    twist = cm.get_term("twist")
    if task == "turn_fast":
        _set_twist(twist, 0.0, 0.0, yaw)
    elif task == "carry_walk":
        _set_twist(twist, *CARRY_CMD)
    elif task == "kick_from_walk":
        _set_twist(twist, 0.0, 0.0, 0.0)
    for name in ("head_pose", "body_pose"):
        try:
            term = cm.get_term(name)
        except Exception:
            continue
        pose = np.zeros(term.command.shape[-1])
        if task == "carry_walk" and name == "head_pose":
            pose[1] = CARRY_HEAD_PITCH  # the only head pitch this task trains with
        _set_pose(term, pose)
    if task not in GRASP:  # grasp keeps the sampled jaw command so the jaw is exercised
        _set_pose(cm.get_term("mouth"), [MOUTH_IDLE])


def _turn_segments(T: int, dt: float):
    segs, k, i = [], 0, 0
    while k < T:
        dur, cmd = TURN_CYCLE[i % len(TURN_CYCLE)]
        e = min(T, k + max(1, int(round(dur / dt))))
        segs.append((k, e, cmd, TURN_LABELS[i % len(TURN_CYCLE)]))
        k, i = e, i + 1
    return segs


def _turn_frames(T: int, dt: float) -> np.ndarray:
    yaw = np.zeros(T)
    for s, e, cmd, _ in _turn_segments(T, dt):
        yaw[s:e] = cmd
    return yaw


def _snap(x) -> np.ndarray:
    """Copy a tensor or array out of the simulator. A .numpy() view shares memory with the sim
    buffer, which the next env.step overwrites, so every recorded frame would show the last value."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.array(x, copy=True)


# ---------------------------------------------------------------- rollout


class Driver:
    """Chooses the actions of a rollout. training/baselines.py subclasses it to switch policies.

    skill_start: frame at which the skill under test begins, per env (0: from the reset).
    ball_start:  ball xy (env frame) at that moment.
    notes:       extra per-env fields for the trial records.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.policy = OnnxPolicy(self.path)

    def begin(self, env, ball_xy: np.ndarray) -> None:
        self.skill_start = np.zeros(env.num_envs, dtype=np.int64)
        self.ball_start = ball_xy.copy()
        self.notes = [{} for _ in range(env.num_envs)]

    def __call__(self, env, k: int, x: np.ndarray) -> np.ndarray:
        return self.policy(x)

    def files(self) -> dict:
        return {"policy": self.path}


def rollout(env, driver: Driver, task: str, seconds: float, seed: int, clip):
    dt = float(env.step_dt)
    T = int(round(seconds / dt))
    n = env.num_envs
    robot = env.scene["robot"]
    origin = env.scene.env_origins
    twist = env.command_manager.get_term("twist")
    tip = _sites(env, ["mouth_tip"])[0]
    feet = _sites(env, ["left_foot", "right_foot"])
    servo = mdp._servo_joint_ids(env, robot)
    soft = robot.data.soft_joint_pos_limits[:, servo]
    lo_lim, hi_lim = soft[..., 0], soft[..., 1]
    objs = _objects(env)
    has_ball = task == "kick_from_walk"
    names = list(env.reward_manager._term_names)
    period = float(getattr(twist, "_period", 4.0)) if task in PHASE_TASKS else 0.0
    yaw_frames = _turn_frames(T, dt)
    payload = torch.tensor([PAYLOADS[i % len(PAYLOADS)] for i in range(n)], dtype=torch.float32)
    stride = max(1, int(round((1.0 / 50.0) / dt)))
    clip_lo, clip_hi = clip

    torch.manual_seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset(seed=seed)
    live = torch.ones(n, dtype=torch.bool)
    rec, trace = defaultdict(list), defaultdict(list)

    # Start state of each trial, read before anything moves.
    start_pos = _snap(robot.data.root_link_pos_w - origin)
    start_q = _snap(mdp._servo_joint_pos(env, robot))
    start_state = np.concatenate(
        [start_pos, _snap(robot.data.root_link_quat_w), start_q], axis=1).astype(np.float32)
    start_sha = [hashlib.sha1(np.round(row, 5).tobytes()).hexdigest()[:16] for row in start_state]
    from_bank = np.zeros(n, dtype=bool)
    if task in FROM_WALK:  # the handoff event wrote a bank row, and the joints show that row
        row = _snap(env.handoff_row)
        bank_q = load_bank(os.environ.get("DUCK_BANK", str(DEFAULT_BANK)), "cpu")["q"].numpy()
        from_bank = (row >= 0) & (np.abs(start_q - bank_q[np.maximum(row, 0)]).max(1) < 1e-4)
    load_g = np.full(n, np.nan)
    if task == "carry_walk":
        load_g = np.round(payload.numpy().astype(np.float64) * 1000, 3)
    elif task == "pick_from_walk":
        load_g = np.round(_snap(env._mouth_payload_kg).astype(np.float64) * 1000, 3)
    ball_xy = np.zeros((n, 2))
    if has_ball:
        ball_xy = _snap(env.scene["ball"].data.root_link_pos_w[:, :2] - origin[:, :2])
    driver.begin(env, ball_xy)

    for k in range(T):
        _force(env, task, float(yaw_frames[k]))
        if task == "carry_walk":
            env._mouth_payload_kg = payload.clone()
        live_np = live.numpy()
        x = obs["actor"].detach().cpu().numpy().astype(np.float32)
        x = np.where(np.isfinite(x), x, 0.0).astype(np.float32)
        x[~live_np] = 0.0
        a = driver(env, k, x)
        a = np.clip(a, clip_lo, clip_hi).astype(np.float32)
        a[~live_np] = 0.0
        obs, _, term, trunc, _ = env.step(torch.from_numpy(a))

        g = robot.data.projected_gravity_b
        phase = _phase(twist) if task in PHASE_TASKS else torch.zeros(n)
        grav_fall = g[:, 2] > FALL_GRAVITY_Z
        if task == "lie_down":  # the prone hold is the goal, not a fall
            grav_fall &= ~((phase >= 0.15) & (phase <= 0.9))
        fell_now = _fell_over(env, n) | grav_fall
        bad = ~torch.isfinite(obs["actor"]).all(1) | ~torch.isfinite(robot.data.root_link_pos_w).all(1)
        other_now = (term | trunc | bad) & ~fell_now
        ok = live & ~(fell_now | other_now)

        rec["ok"].append(_snap(ok.numpy().copy()))
        rec["fell"].append(_snap((live & fell_now).numpy()))
        rec["other"].append(_snap((live & other_now).numpy()))
        rec["nonfinite"].append(_snap((live & bad).numpy()))
        rec["tilt"].append(_snap(torch.acos((-g[:, 2]).clamp(-1.0, 1.0)).numpy()))
        rec["roll"].append(_snap(torch.atan2(g[:, 1], -g[:, 2]).numpy()))
        rec["tip_trunk"].append(_snap(quat_apply_inverse(
            robot.data.root_link_quat_w,
            robot.data.site_pos_w[:, tip] - robot.data.root_link_pos_w).numpy()))
        rec["act"].append(_snap(a.copy()))
        rec["pitch"].append(_snap(torch.atan2(g[:, 0], -g[:, 2]).numpy()))
        rec["trunk_z"].append(_snap((robot.data.root_link_pos_w[:, 2] - origin[:, 2]).numpy()))
        rec["xy"].append(_snap((robot.data.root_link_pos_w[:, :2] - origin[:, :2]).numpy()))
        rec["yaw_b"].append(_snap(robot.data.root_link_ang_vel_b[:, 2].numpy()))
        rec["vxy_b"].append(_snap(robot.data.root_link_lin_vel_b[:, :2].numpy()))
        rec["tip_z"].append(_snap((robot.data.site_pos_w[:, tip, 2] - origin[:, 2]).numpy()))
        rec["tip_w"].append(_snap(robot.data.site_ang_vel_w[:, tip].norm(dim=-1).numpy()))
        rec["feet_z"].append(_snap((robot.data.site_pos_w[:, feet, 2] - origin[:, 2:3]).numpy()))
        rec["feet_c"].append(_snap(_found(env, "feet_ground_contact", n, 2)))
        if task in PHASE_TASKS:
            rec["head_c"].append(_snap(_head_contact(env, n)))
        else:
            rec["head_c"].append(_snap(np.zeros(n, dtype=bool)))
        if task == "lie_down":
            rec["belly"].append(_snap(_found(env, "belly", n)))
        else:
            rec["belly"].append(_snap(np.zeros(n, dtype=bool)))
        if objs:
            from .objects import grasp_state

            _, _, pinch = grasp_state(env, len(objs), tip)
            rec["pinch"].append(_snap(pinch))
            rec["obj_z"].append(_snap(np.stack(
                [env.scene[f"obj{i}"].data.root_link_pos_w[:, 2].numpy() for i in objs], axis=-1)))
        else:
            rec["obj_z"].append(_snap(np.zeros((n, 0))))
        rec["grasp_index"].append(_snap(
            getattr(env, "grasp_index", torch.zeros(n, dtype=torch.long))))
        rec["phase"].append(_snap(phase.numpy()))
        rec["cmd_yaw"].append(_snap(twist.command[:, 2].numpy()))
        if has_ball:
            ball = env.scene["ball"]
            rec["ball_p"].append(_snap((ball.data.root_link_pos_w - origin).numpy()))
            rec["ball_v"].append(_snap(ball.data.root_link_lin_vel_w.numpy()))
            rec["kick_dir"].append(_snap(mdp._ball_kick_dir(env).numpy().copy()))
        else:
            rec["ball_p"].append(_snap(np.zeros((n, 3))))
            rec["ball_v"].append(_snap(np.zeros((n, 3))))
            rec["kick_dir"].append(_snap(np.zeros((n, 2))))
        rec["rew"].append(_snap((env.reward_manager._step_reward.clone() * dt).numpy()))
        q = mdp._servo_joint_pos(env, robot)
        near = (q < lo_lim + JOINT_LIMIT_MARGIN) | (q > hi_lim - JOINT_LIMIT_MARGIN)
        rec["jlim"].append(_snap(near.sum(1).numpy()))

        if k % stride == 0:  # every env; write_trace keeps only the ones it needs
            trace["t"].append(_snap((k + 1) * dt))
            trace["root_pos"].append(_snap(robot.data.root_link_pos_w - origin))
            trace["root_quat"].append(_snap(robot.data.root_link_quat_w))
            trace["joint_pos"].append(_snap(q))
            if has_ball:
                trace["ball_pos"].append(_snap(env.scene["ball"].data.root_link_pos_w - origin))
        live = ok
        done = term | trunc
        if done.any():
            # mjlab needs a reset before stepping a terminated env again. Only those envs are
            # reset; the others keep the observation from this step.
            ids = done.nonzero().flatten()
            reset_obs, _ = env.reset(env_ids=ids)
            actor = obs["actor"].clone()
            actor[ids] = reset_obs["actor"][ids]
            obs = {"actor": actor}

    R = {key: np.stack(vals) for key, vals in rec.items()}
    R.update(names=names, period=period, dt=dt, load_g=load_g, from_bank=from_bank,
             skill_start=driver.skill_start.copy(),
             start_x=start_pos[:, 0], start_y=start_pos[:, 1],
             ball_x=driver.ball_start[:, 0], ball_y=driver.ball_start[:, 1])
    meta = [dict(start_sha1=sha, **note) for sha, note in zip(start_sha, driver.notes)]
    return R, {key: np.stack(vals) for key, vals in trace.items()}, meta


def _concat(runs):
    out = {}
    for key, value in runs[0].items():
        if isinstance(value, np.ndarray):
            out[key] = np.concatenate([r[key] for r in runs], axis=0 if key in PER_ENV else 1)
        else:
            out[key] = value
    return out


# ---------------------------------------------------------------- metrics


def _f(x, default: float = 0.0) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float(default)


def _per_env(x: np.ndarray, ok: np.ndarray, fn) -> np.ndarray:
    """Reduce a (T,n) array over each env's ok frames; 0 for an env with none."""
    out = np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        v = x[ok[:, i], i]
        if v.size:
            out[i] = fn(v)
    return out


def common_metrics(R, dt: float) -> dict:
    ok, act = R["ok"], R["act"]
    fell_env = R["fell"].any(0)
    out = {
        "episodes": int(ok.shape[1]),
        "falls": int(fell_env.sum()),
        "fall_fraction": _f(fell_env),
        "other_terminations": int(R["other"].any(0).sum()),
        "episode_length_s": _f(ok.sum(0) * dt),
    }
    both = ok[1:] & ok[:-1]
    d2 = ((act[1:] - act[:-1]) ** 2).mean(-1)
    out["action_rate_msq"] = _f(d2[both])
    out["joint_limit_hits_per_episode"] = _f((R["jlim"] * ok).sum(0))
    out["joint_limit_frame_fraction"] = _f((R["jlim"] > 0)[ok])
    sums = (R["rew"] * ok[..., None]).sum(0)  # (n,K) episode returns
    out["reward_sums"] = {name: _f(sums[:, j]) for j, name in enumerate(R["names"])}
    return out


def turn_metrics(R, dt: float) -> dict:
    ok, yaw, xy = R["ok"], R["yaw_b"], R["xy"]
    T, n = ok.shape
    stats: dict[str, dict] = {}
    for s, e, cmd, label in _turn_segments(T, dt):
        sign = 1.0 if cmd > 0 else -1.0
        st = stats.setdefault(label, dict(cmd=cmd, rate=[], t90=[], drift=[], segments=0, reached=0,
                                          net=[], reverse=0, frames=0))
        for i in range(n):
            idx = np.arange(s, e)[ok[s:e, i]]
            if idx.size == 0:
                continue
            y = yaw[idx, i]
            st["rate"].extend(np.abs(y - cmd).tolist())
            st["segments"] += 1
            # net: integrated yaw over the segment's live frames divided by that time
            st["net"].append(float(np.sum(y) * dt) / (idx.size * dt))
            st["reverse"] += int(np.count_nonzero(y * cmd < 0))
            st["frames"] += int(idx.size)
            theta = np.cumsum(y * dt * sign)
            hit = np.flatnonzero(theta >= math.pi / 2)
            if hit.size:
                j = hit[0]
                st["reached"] += 1
                st["t90"].append((j + 1) * dt)
                st["drift"].append(float(np.linalg.norm(xy[idx[j], i] - xy[idx[0], i])))
    out = {}
    for label, st in stats.items():
        t90, drift = np.asarray(st["t90"]), np.asarray(st["drift"])
        net = _f(st["net"])
        out[label] = {
            "yaw_command_rad_s": float(st["cmd"]),
            "segments": st["segments"],
            "yaw_rate_abs_error_mean": _f(st["rate"]),
            "turned_90_fraction": _f([st["reached"] / max(st["segments"], 1)]),
            "time_to_90_s_median": float(np.median(t90)) if t90.size else 0.0,
            "drift_per_90_m_mean": _f(drift),
            "drift_under_2cm_fraction": _f(drift < 0.02) if drift.size else 0.0,
            "net_yaw_rate_mean": net,
            "net_yaw_ratio": net / float(st["cmd"]),
            "reverse_frame_fraction": st["reverse"] / st["frames"] if st["frames"] else 0.0,
        }
    labels = list(out)
    ratio_min = min(out[k]["net_yaw_ratio"] for k in labels) if labels else 0.0
    out["net_yaw_ratio_min"] = float(ratio_min)
    out["snapback_exploit"] = bool(
        ratio_min < 0.5 and any(out[k]["reverse_frame_fraction"] > 0.15 for k in labels))
    out["yaw_rate_abs_error_mean_all"] = _f(np.abs(yaw - R["cmd_yaw"])[ok])
    return out


def kick_metrics(R, dt: float) -> dict:
    ok, bv, kd, fell = R["ok"], R["ball_v"], R["kick_dir"], R["fell"]
    T, n = ok.shape
    speed = np.linalg.norm(bv[..., :2], axis=-1) * ok
    peak, peak_t = speed.max(0), speed.argmax(0)
    strike = peak > 0.2
    env_i = np.arange(n)
    v = bv[peak_t, env_i, :2]
    d = kd[peak_t, env_i]
    cos = (v * d).sum(-1) / (np.linalg.norm(v, axis=-1) * np.linalg.norm(d, axis=-1) + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    first_strike = np.where(strike, ((speed > 0.2) & ok).argmax(0), T)
    fell_any = fell.any(0)
    fell_frame = np.where(fell_any, fell.argmax(0), T)
    after = strike & fell_any & (fell_frame >= first_strike)
    return {
        "strike_threshold_m_s": 0.2,
        "strike_rate": _f(strike),
        "ball_speed_peak_m_s_mean": _f(peak),
        "ball_speed_peak_m_s_struck_mean": _f(peak[strike]),
        "ball_direction_error_deg_struck_mean": _f(ang[strike]),
        "falls_after_strike": int(after.sum()),
        "falls_after_strike_fraction": _f(after),
    }


def carry_metrics(R, dt: float) -> dict:
    ok, vxy, tip = R["ok"], R["vxy_b"], R["tip_w"]
    err = np.linalg.norm(vxy - np.asarray(CARRY_CMD[:2]), axis=-1)
    n = ok.shape[1]
    grp = np.arange(n) % len(PAYLOADS)
    out = {}
    for j, p in enumerate(PAYLOADS):
        m = grp == j
        sel = ok[:, m]
        out[f"payload_{int(round(p * 1000))}g"] = {
            "envs": int(m.sum()),
            "velocity_error_m_s": _f(err[:, m][sel]),
            "forward_velocity_mean_m_s": _f(vxy[:, m, 0][sel]),
            "falls": int(R["fell"][:, m].any(0).sum()),
            "mouth_tip_ang_speed_rad_s": _f(tip[:, m][sel]),
        }
    out["velocity_error_m_s_all"] = _f(err[ok])
    # payload_*g above groups by index after the seeds are joined, which mixes loads unless envs
    # per seed is a multiple of 3. by_load groups by the load each trial really had.
    exc = [_excursion_mm(R["tip_trunk"][ok[:, i], i]) for i in range(n)]
    out["by_load"] = {}
    for p in PAYLOADS:
        m = np.isclose(R["load_g"], p * 1000)
        sel = ok[:, m]
        peaks = [e for e, keep in zip(exc, m) if keep and e is not None]
        out["by_load"][f"{p * 1000:g}g"] = {
            "envs": int(m.sum()),
            "velocity_error_m_s": _num(err[:, m][sel].mean()) if sel.any() else None,
            "forward_velocity_mean_m_s": _num(vxy[:, m, 0][sel].mean()) if sel.any() else None,
            "falls": int(R["fell"][:, m].any(0).sum()),
            "other_terminations": int(R["other"][:, m].any(0).sum()),
            "mouth_excursion_mm_peak": max(peaks) if peaks else None,
        }
    return out


def ground_pick_metrics(R, dt: float, grasp: bool) -> dict:
    ok, tip, head = R["ok"], R["tip_z"], R["head_c"]
    T, n = ok.shape
    out = {
        "min_mouth_height_m": _f(_per_env(tip, ok, np.min)),
        "head_floor_contact_fraction": _f(head[ok]),
        "envs_with_head_contact_fraction": _f((head & ok).any(0)),
    }
    objz = R["obj_z"]
    if grasp and objz.shape[2] > 0:
        sel = R["grasp_index"]
        rows, cols = np.arange(T)[:, None], np.arange(n)[None, :]
        z = objz[rows, cols, sel]
        lift = z - z[0][None, :]
        raised = (lift > 0.005) & ok
        held = raised & R["pinch"]
        # A bounce or several disconnected contacts are not a sustained grip.
        streak = np.zeros(n, dtype=int)
        longest = np.zeros_like(streak)
        for frame in held:
            streak = np.where(frame, streak + 1, 0)
            longest = np.maximum(longest, streak)
        # Report the whole trial, including drops or falls after a long pinch.
        # These are probe diagnostics. Neither grasp has approved pass marks.
        retained = (longest * dt >= 2.) & ok.all(axis=0)
        out.update({
            "grasp_trials": int(n),
            "grasp_lost": int((~ok.all(axis=0)).sum()),
            "grasp_held_2s_without_loss": int(retained.sum()),
            "grasp_by_object": {
                str(int(index)): {
                    "trials": int((sel[0] == index).sum()),
                    "held_2s_without_loss": int((retained & (sel[0] == index)).sum()),
                } for index in np.unique(sel[0])
            },
            "object_lift_height_m": _f(_per_env(lift, ok, np.max)),
            "object_lift_over_5mm_fraction": _f(raised[ok]),
            "object_longest_hold_s": _f(longest * dt),
            "object_hold_time_s": _f(held.sum(0) * dt),
        })
    return out


def gesture_metrics(task: str, R, dt: float) -> dict:
    ok, z, pitch, phase = R["ok"], R["trunk_z"], R["pitch"], R["phase"]
    T, n = ok.shape
    # Nominal stance, not z[0]: the robot spawns about 8 mm up and is still dropping at frame 0.
    z0 = np.full(n, STAND_Z)
    drop = _per_env(z0[None, :] - z, ok, np.max)
    pmax = _per_env(np.abs(pitch), ok, np.max)
    hold = ok & (phase >= 0.33) & (phase <= 0.67)
    prone = ok & (phase >= 0.2) & (phase <= 0.8)
    period = R["period"]
    ends, k = [], 1
    while round(k * period / dt) - 1 < T:
        ends.append(round(k * period / dt) - 1)
        k += 1
    rec = []
    for f in ends:
        for i in range(n):
            if ok[f, i]:
                rec.append(bool(abs(pitch[f, i]) < math.radians(5.0) and z[f, i] >= z0[i] - 0.01))
    out = {
        "trunk_height_drop_m": _f(drop),
        "pitch_max_deg": math.degrees(_f(pmax)),
        "cycle_ends_evaluated": len(rec),
        "recovered_at_cycle_end_fraction": _f(rec),
    }
    if task == "lie_down":
        supported = prone & R["belly"] & ~R["head_c"] & (pitch >= math.radians(65))
        streak = np.zeros(n, dtype=int)
        longest = np.zeros_like(streak)
        for frame in supported:
            streak = np.where(frame, streak + 1, 0)
            longest = np.maximum(longest, streak)
        out["supported_prone_5s_episodes"] = int(np.count_nonzero(longest * dt >= 5.0))
        out["longest_supported_prone_s_mean"] = _f(longest * dt)
        out["belly_contact_prone_fraction"] = _f(R["belly"][prone])
        out["head_floor_contact_prone_fraction"] = _f(R["head_c"][prone])
    elif task == "deep_squat":
        out["target_lowering_m"] = 0.05
        out["lowering_error_m"] = _f(np.abs(drop - 0.05))
    elif task == "bow_deep":
        hold_deg = np.degrees(np.abs(pitch))
        out["target_pitch_deg"] = 25.0
        out["pitch_hold_deg"] = _f(hold_deg[hold])
        out["pitch_error_deg"] = _f(np.abs(hold_deg[hold] - 25.0))
        out["both_feet_contact_fraction"] = _f(R["feet_c"].all(-1)[ok])
    elif task == "dance_steps":
        feet = R["feet_z"]
        lift = feet  # the foot sites sit at floor level (z about 0) when planted
        clear_l = _per_env(lift[..., 0], ok, np.max)
        clear_r = _per_env(lift[..., 1], ok, np.max)
        L, Rf = lift[..., 0] > 0.01, lift[..., 1] > 0.01
        onset_l = (L[1:] & ~L[:-1] & ok[1:] & ok[:-1]).sum(0)
        onset_r = (Rf[1:] & ~Rf[:-1] & ok[1:] & ok[:-1]).sum(0)
        active = np.maximum(ok.sum(0) * dt, dt)
        state = np.where(L & ~Rf, 1, np.where(Rf & ~L, -1, 0))
        switches = np.zeros(n)
        for i in range(n):
            st = state[ok[:, i], i]
            st = st[st != 0]
            switches[i] = np.count_nonzero(np.diff(st) != 0) if st.size > 1 else 0
        out.update({
            "foot_clearance_left_m": _f(clear_l),
            "foot_clearance_right_m": _f(clear_r),
            "lift_onsets_per_s_left": _f(onset_l / active),
            "lift_onsets_per_s_right": _f(onset_r / active),
            "expected_onsets_per_s_per_foot": 1.0 / period if period else 0.0,
            "dominant_foot_switches_per_s": _f(switches / active),
            "both_feet_contact_fraction": _f(R["feet_c"].all(-1)[ok]),
        })
    return out


def task_metrics(task: str, R, dt: float) -> dict:
    if task == "turn_fast":
        return turn_metrics(R, dt)
    if task == "kick_from_walk":
        return kick_metrics(R, dt)
    if task == "carry_walk":
        return carry_metrics(R, dt)
    if task in ("pick_from_walk", *GRASP):
        return ground_pick_metrics(R, dt, grasp=task in GRASP)
    return gesture_metrics(task, R, dt)


def summarize(task: str, R, dt: float) -> dict:
    return {"common": common_metrics(R, dt), "task": task_metrics(task, R, dt)}


# ---------------------------------------------------------------- per-trial values
# One dict per env. A value that was not measured is None, never 0.


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _over(x, mask, fn=np.mean):
    return _num(fn(x[mask])) if mask.any() else None


def _excursion_mm(p: np.ndarray):
    """Peak distance (mm) of the mouth tip from its mean position, in the trunk frame."""
    return _num(1000 * np.linalg.norm(p - p.mean(0), axis=1).max()) if len(p) else None


def _angle_deg(v, d):
    norm = np.linalg.norm(v) * np.linalg.norm(d)
    return None if norm < 1e-9 else _num(np.degrees(np.arccos(np.clip(v @ d / norm, -1, 1))))


def _end_state(R, i: int, f: int) -> dict:
    live = f < len(R["ok"]) and R["ok"][f, i]
    return {"end_tilt_deg": _num(np.degrees(R["tilt"][f, i])) if live else None,
            "end_trunk_height_m": _num(R["trunk_z"][f, i]) if live else None}


def _standing_fraction(R, i: int, dt: float):
    """Share of cycle ends at which the robot stands. A lost env does not stand."""
    T, k, ends = len(R["ok"]), 1, []
    while round(k * R["period"] / dt) - 1 < T:
        ends.append(round(k * R["period"] / dt) - 1)
        k += 1
    up = [bool(R["ok"][f, i] and R["tilt"][f, i] < math.radians(STANDING_TILT_DEG)
               and R["trunk_z"][f, i] >= STANDING_Z) for f in ends]
    return float(np.mean(up)) if up else None


def _cycles(R, dt: float):
    """(name, frame slice) of each whole phase cycle."""
    n = round(R["period"] / dt)
    return [(f"cycle{c + 1}", slice(c * n, (c + 1) * n)) for c in range(len(R["ok"]) // n)]


def turn_trial(R, i: int, dt: float) -> dict:
    ok, yaw, xy = R["ok"][:, i], R["yaw_b"][:, i], R["xy"][:, i]
    v = {key: {} for key in ("net_yaw_ratio", "net_yaw_ratio_reversal", "time_to_90_s",
                             "drift_per_90_m_by_segment", "reverse_frame_fraction")}
    seen = defaultdict(int)
    for s, e, cmd, label in _turn_segments(len(ok), dt):
        seen[label] += 1
        if seen[label] > 1:
            label = f"{label} (cycle {seen[label]})"
        idx = np.arange(s, e)[ok[s:e]]
        ratio = v["net_yaw_ratio_reversal" if "reversal" in label else "net_yaw_ratio"]
        ratio[label] = _num(yaw[idx].mean() / cmd) if idx.size else None
        v["reverse_frame_fraction"][label] = _num(np.mean(yaw[idx] * cmd < 0)) if idx.size else None
        hit = np.flatnonzero(np.cumsum(yaw[idx] * dt * np.sign(cmd)) >= math.pi / 2)
        v["time_to_90_s"][label] = _num((hit[0] + 1) * dt) if hit.size else None
        v["drift_per_90_m_by_segment"][label] = (
            _num(np.linalg.norm(xy[idx[hit[0]]] - xy[idx[0]])) if hit.size else None)
    times = v["time_to_90_s"].values()
    drifts = [d for d in v["drift_per_90_m_by_segment"].values() if d is not None]
    v["segments_reaching_90_fraction"] = float(np.mean([t is not None for t in times]))
    v["drift_per_90_m"] = _num(np.mean(drifts)) if drifts else None
    return v


def kick_trial(R, i: int, dt: float) -> dict:
    ok, bv = R["ok"][:, i], R["ball_v"][:, i, :2]
    speed = np.linalg.norm(bv, axis=-1) * ok
    v = dict.fromkeys(("time_to_strike_s", "ball_speed_peak_m_s", "ball_direction_error_deg",
                       "ball_displacement_m", "ball_displacement_angle_deg"))
    hits = np.flatnonzero(speed > STRIKE_SPEED)
    if hits.size:
        t, peak = hits[0], speed.argmax()
        v["time_to_strike_s"] = _num((t + 1) * dt)
        v["ball_speed_peak_m_s"] = _num(speed[peak])
        v["ball_direction_error_deg"] = _angle_deg(bv[peak], R["kick_dir"][peak, i])
        idx = np.arange(t, min(len(ok), t + round(KICK_WINDOW_S / dt) + 1))
        idx = idx[ok[idx]]
        d = R["ball_p"][idx, i, :2] - np.array([R["ball_x"][i], R["ball_y"][i]])
        far = np.linalg.norm(d, axis=1).argmax()
        v["ball_displacement_m"] = _num(np.linalg.norm(d[far]))
        v["ball_displacement_angle_deg"] = _angle_deg(d[far], R["kick_dir"][t, i])
    return dict(v, mid_stride_start=bool(R["from_bank"][i]), **_end_state(R, i, len(ok) - 1))


def carry_trial(R, i: int, dt: float) -> dict:
    ok, vxy = R["ok"][:, i], R["vxy_b"][:, i]
    err = np.linalg.norm(vxy - np.asarray(CARRY_CMD[:2]), axis=-1)
    return {"forward_velocity_m_s": _over(vxy[:, 0], ok), "velocity_error_m_s": _over(err, ok),
            "mouth_excursion_mm": _excursion_mm(R["tip_trunk"][ok, i])}


def pick_trial(R, i: int, dt: float) -> dict:
    """The first pick cycle after the skill starts, measured from the reset."""
    ok = R["ok"][:, i]
    end = int(R["skill_start"][i]) + round(R["period"] / dt) - 1
    sel = ok & (np.arange(len(ok)) <= end)
    # Drift is from the hand-off (the reset, or the start of a baseline's skill) to the cycle end.
    k0 = int(R["skill_start"][i])
    hand_off = R["xy"][k0 - 1, i] if k0 > 0 else np.array([R["start_x"][i], R["start_y"][i]])
    low = np.flatnonzero(sel)
    return dict(
        mid_stride_start=bool(R["from_bank"][i]),
        mouth_height_m=_over(R["tip_z"][:, i], sel, np.min),
        time_to_lowest_mouth_s=(_num((low[R["tip_z"][low, i].argmin()] + 1) * dt)
                                if low.size else None),
        head_contact=bool(R["head_c"][ok, i].any()) if ok.any() else None,
        trunk_drift_m=_num(np.linalg.norm(R["xy"][end, i] - hand_off))
        if end < len(ok) and ok[end] else None,
        trunk_drift_peak_m=_num(np.linalg.norm(R["xy"][sel, i] - hand_off, axis=1).max())
        if sel.any() else None,
        **_end_state(R, i, end))


def lie_trial(R, i: int, dt: float) -> dict:
    ok, z, head = R["ok"][:, i], R["trunk_z"][:, i], R["head_c"][:, i]
    prone = ok & (R["phase"][:, i] >= 0.2) & (R["phase"][:, i] <= 0.8)
    supported = prone & R["belly"][:, i] & ~head & (R["pitch"][:, i] >= math.radians(65))
    streak = longest = 0
    for s in supported:
        streak = streak + 1 if s else 0
        longest = max(longest, streak)
    k = max(1, round(0.1 / dt))  # speed is averaged over 0.1 s
    z = z[ok]
    return {"supported_prone_s": _num(longest * dt) if prone.any() else None,
            "head_contact_prone_fraction": _over(head, prone),
            "standing_cycle_end_fraction": _standing_fraction(R, i, dt),
            "descent_speed_m_s": _num(((z[:-k] - z[k:]) / (k * dt)).max()) if len(z) > k else None}


def squat_trial(R, i: int, dt: float) -> dict:
    lo, hi = marks.limits("deep_squat")[0]["band_m"]
    drop = STAND_Z - R["trunk_z"][:, i]
    hold = R["ok"][:, i] & (R["phase"][:, i] >= 0.33) & (R["phase"][:, i] <= 0.67)
    in_band = (drop >= lo) & (drop <= hi)
    time, mean = {}, {}
    for name, c in _cycles(R, dt):
        time[name] = _num((in_band[c] & hold[c]).sum() * dt) if hold[c].any() else None
        mean[name] = _over(drop[c], hold[c])
    return {"hold_in_band_s": time, "hold_lowering_mean_m": mean,
            "standing_cycle_end_fraction": _standing_fraction(R, i, dt)}


def bow_trial(R, i: int, dt: float) -> dict:
    ok = R["ok"][:, i]
    hold = ok & (R["phase"][:, i] >= 0.33) & (R["phase"][:, i] <= 0.67)
    pitch, roll = np.degrees(R["pitch"][:, i]), np.degrees(np.abs(R["roll"][:, i]))
    return {"hold_pitch_deg": {n: _over(pitch[c], hold[c]) for n, c in _cycles(R, dt)},
            "hold_roll_deg": {n: _over(roll[c], hold[c], np.max) for n, c in _cycles(R, dt)},
            "both_feet_contact_fraction": _over(R["feet_c"][:, i].all(-1), ok),
            "standing_cycle_end_fraction": _standing_fraction(R, i, dt)}


def dance_trial(R, i: int, dt: float) -> dict:
    ok, feet, contact = R["ok"][:, i], R["feet_z"][:, i], R["feet_c"][:, i]
    up = feet > 0.01  # (T,2) left, right
    onset = up[1:] & ~up[:-1] & (ok[1:] & ok[:-1])[:, None]
    # The reward lifts the left foot while sin(2 pi phase) > 0, the right foot in the other half.
    first_half = R["phase"][1:, i] < 0.5
    on_beat = (onset[:, 0] & first_half).sum() + (onset[:, 1] & ~first_half).sum()
    state = np.where(up[:, 0] & ~up[:, 1], 1, np.where(up[:, 1] & ~up[:, 0], -1, 0))[ok]
    state = state[state != 0]
    active = ok.sum() * dt
    start = np.array([R["start_x"][i], R["start_y"][i]])
    sides = (("left", 0), ("right", 1))
    return {
        "foot_clearance_m": {s: _over(feet[:, j], ok, np.max) for s, j in sides},
        "lifts_per_s": {s: _num(onset[:, j].sum() / active) if active else None for s, j in sides},
        "foot_changes_per_s": _num(np.count_nonzero(np.diff(state)) / active) if active else None,
        "lifts_on_beat_fraction": _num(on_beat / onset.sum()) if onset.sum() else None,
        "flight_fraction": _over(~contact.any(-1), ok),
        "drift_m": _num(np.linalg.norm(R["xy"][-1, i] - start)) if ok[-1] else None,
        "drift_peak_m": _num(np.linalg.norm(R["xy"][ok, i] - start, axis=1).max()) if ok.any() else None,
    }


TRIALS = dict(turn_fast=turn_trial, kick_from_walk=kick_trial, carry_walk=carry_trial,
              pick_from_walk=pick_trial, lie_down=lie_trial, deep_squat=squat_trial,
              bow_deep=bow_trial, dance_steps=dance_trial)


def lost_reason(R, i: int, dt: float):
    for key, word in (("nonfinite", "non-finite state"), ("fell", "fall"),
                      ("other", "other termination")):
        if R[key][:, i].any():
            return f"{word} at {(R[key][:, i].argmax() + 1) * dt:.2f} s"
    return None


def trial_records(task: str, R, dt: float, seed: int, meta: list[dict]) -> list[dict]:
    out = []
    for i, extra in enumerate(meta):
        load = R["load_g"][i]
        trial = dict(seed=seed, env=i, load_g=None if np.isnan(load) else float(load),
                     start_from_bank=bool(R["from_bank"][i]) if task in FROM_WALK else None,
                     **extra, lost=lost_reason(R, i, dt), values=TRIALS[task](R, i, dt))
        out.append(marks.judge_trial(task, trial))
    return out


# ---------------------------------------------------------------- driver


def _clean(x, where: str = "report"):
    if isinstance(x, dict):
        return {str(k): _clean(v, f"{where}.{k}") for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, f"{where}[{i}]") for i, v in enumerate(x)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            raise ValueError(f"non-finite value at {where}")
        return float(x)
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"unsupported value at {where}: {type(x).__name__}")


def report_paths(out: Path, overwrite: bool) -> Path:
    """The trace path for a report. Refuses to replace a report unless overwrite is set."""
    trace = out.with_name(out.stem + ".trace.npz")
    existing = [str(p) for p in (out, trace) if p.exists()]
    if existing and not overwrite:
        raise SystemExit(f"error: {', '.join(existing)} exists. Use --overwrite to replace it.")
    return trace


def command_line() -> str:
    return shlex.join(sys.orig_argv)


def file_record(path: Path) -> dict:
    return dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def load_baseline(path: Path, **expected) -> dict:
    """A report of training/baselines.py that was made with the same settings."""
    report = json.loads(Path(path).read_text())
    if not report.get("baseline"):
        raise SystemExit(f"error: {path} is not a baseline report")
    for key, value in expected.items():
        if report.get(key) != value:
            raise SystemExit(f"error: baseline {path} has {key}={report.get(key)!r}, "
                             f"this run has {value!r}")
    return report


def _starts(trials):
    return [(t["seed"], t["env"], t["start_sha1"], t["load_g"]) for t in trials]


def write_trace(path: Path, traces: list[dict], trials: list[dict], seeds, dt: float, envs: int):
    """Env 0 of the first seed (same keys as before) and up to 3 failed trials in failed_*."""
    keys = [k for k in traces[0] if k != "t"]
    data = {k: traces[0][k][:, 0] for k in keys}
    failed = [t for t in trials if not t["passed"]][:3]
    picks = [(seeds.index(t["seed"]), t["env"]) for t in failed]
    for k in keys:
        if picks:
            data[f"failed_{k}"] = np.stack([traces[s][k][:, i] for s, i in picks], axis=1)
    np.savez_compressed(
        path, seed=seeds[0], dt=dt, t=traces[0]["t"], joint_names=np.array(layout.JOINT_NAMES),
        failed_seed=np.array([t["seed"] for t in failed], dtype=np.int64),
        failed_env=np.array([t["env"] for t in failed], dtype=np.int64), **data)
    return [dict(seed=t["seed"], env=t["env"]) for t in failed]


def evaluate(task: str, driver: Driver, seeds: list[int], envs: int, seconds: float, out: Path,
             start: str = "mid-stride", baseline: Path | None = None, overwrite: bool = False):
    trace_path = report_paths(out, overwrite)
    start_mode = start if task in FROM_WALK else None
    base = None
    if baseline is not None:
        base = load_baseline(baseline, task=task, seeds=seeds, envs_per_seed=envs,
                             seconds=seconds, start_mode=start_mode)
    runs, per_seed, traces, trials = [], {}, [], []
    for seed in seeds:
        # Reclaim the prior simulator's cyclic manager references before
        # allocating another set of native physics buffers.
        gc.collect()
        # One env per seed, seeded at construction. The startup randomization (friction, centre
        # of mass, encoder bias) is drawn there, so an unseeded env gives different numbers in
        # every process, and a baseline would not get the same robot as the policy.
        cfg, _ = build(task, play=True)
        cfg.seed = seed
        cfg.scene.num_envs = envs
        cfg.auto_reset = False
        cfg.episode_length_s = seconds + 1.0  # no timeout inside the requested window
        if start_mode == "mid-stride":
            cfg.events["handoff"].params = {"force_mid_stride": True}
        env = ManagerBasedRlEnv(cfg, device="cpu")
        try:
            act = getattr(env.action_manager, "_clip", None)
            if act is not None:
                clip_lo, clip_hi = act[0, :, 0].cpu().numpy(), act[0, :, 1].cpu().numpy()
            else:
                clip_lo, clip_hi = np.full(ACT_DIM, -np.inf), np.full(ACT_DIM, np.inf)
            dt = float(env.step_dt)
            R, tr, meta = rollout(env, driver, task, seconds, seed, (clip_lo, clip_hi))
        finally:
            env.close()
            del env
        runs.append(R)
        traces.append(tr)
        per_seed[str(seed)] = summarize(task, R, dt)
        if task in TRIALS:
            trials += trial_records(task, R, dt, seed, meta)
    aggregate = summarize(task, _concat(runs), dt)

    if base is not None and _starts(base["trials"]) != _starts(trials):
        raise SystemExit(f"error: baseline {baseline} did not use the same start states and loads")
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = write_trace(trace_path, traces, trials, seeds, dt, envs)
    finite_clip = {
        layout.JOINT_NAMES[j]: [float(clip_lo[j]), float(clip_hi[j])]
        for j in range(ACT_DIM) if np.isfinite(clip_lo[j]) and np.isfinite(clip_hi[j])
    }
    onnx = file_record(driver.path)
    report = dict(
        task=task,
        onnx=onnx["path"],
        onnx_sha256=onnx["sha256"],
        onnx_input=driver.policy.input,
        onnx_output=driver.policy.output,
        seeds=seeds,
        training_seed_included=1 in seeds,
        envs_per_seed=envs,
        seconds=seconds,
        step_dt=dt,
        control_hz=1.0 / dt,
        action_clip_joints=finite_clip,
        aggregate=aggregate,
        per_seed=per_seed,
        trace=str(trace_path),
        command=command_line(),
        onnx_files={name: file_record(p) for name, p in driver.files().items()},
        start_mode=start_mode,
        final_seeds=tuple(seeds) == FINAL_SEEDS,
        startup_randomization_seed="seed of each rollout",
    )
    if task in TRIALS:
        report.update(
            limits=marks.limits(task),
            trials=trials,
            trace_failed=failed,
            acceptance=marks.acceptance(task, trials, aggregate, per_seed,
                                        base and base["trials"]),
        )
        if base is not None:
            report["baseline_report"] = file_record(baseline)
    return _clean(report)


def run_args(p: argparse.ArgumentParser) -> None:
    """Options shared with training/baselines.py."""
    p.add_argument("--seeds", default="1000-1009", help="e.g. 0-9, 1000-1009 or 1000,1005")
    p.add_argument("--envs", type=int, default=None, help="default 16; carry_walk 48")
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true", help="replace an existing report")
    p.add_argument("--start", choices=("mid-stride", "mix"), default="mid-stride",
                   help="from-walk tasks: every trial from the walking bank, or the training mix")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Closed-loop CPU evaluation of a policy ONNX.")
    p.add_argument("task", choices=TASKS)
    p.add_argument("onnx", type=Path)
    run_args(p)
    p.add_argument("--baseline", type=Path, default=None,
                   help="baseline report for the limits that compare with a baseline")
    args = p.parse_args(argv)
    os.environ.setdefault("DUCK_BANK", str(DEFAULT_BANK))
    out = args.out or NAV / "reports" / "eval" / f"{args.task}.json"
    report = evaluate(args.task, Driver(args.onnx), parse_seeds(args.seeds),
                      args.envs or default_envs(args.task),
                      args.seconds or SECONDS[args.task], out, start=args.start,
                      baseline=args.baseline, overwrite=args.overwrite)
    write_report(out, report)


def default_envs(task: str) -> int:
    return 48 if task == "carry_walk" else 16  # 48 x 10 seeds = 160 trials per load


def write_report(out: Path, report: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    if "acceptance" in report:
        acc = report["acceptance"]
        print(f"passes {acc['passes']}/{acc['trials']}, lost {acc['lost']}, accepted {acc['pass']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
