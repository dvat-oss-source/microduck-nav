"""Offline, command-conditioned behavior cloning from ONNX teachers."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mjlab_microduck import layout
from .tasks import SKILLS, build, base
from .handoff import teacher

# The grasp skills are left out: the simulated mouth cannot hold an object.
EXCLUDED = ("grasp_v2", "grasp_v3")
ORDER = ("walk", *(skill for skill in SKILLS if skill not in EXCLUDED))
MIN_STD = 0.01
FIRST_STEPS = 50  # 1 s; the steps after a change that collect_changes counts


def select_skills(skills=ORDER):
    """The skills of a student, in one-hot order. Takes a sequence or "walk,deep_squat"."""
    if isinstance(skills, str):
        skills = [name.strip() for name in skills.split(",") if name.strip()]
    skills = tuple(skills)
    unknown = [s for s in skills if s not in ORDER]
    if unknown or len(set(skills)) != len(skills) or len(skills) < 2:
        raise ValueError(
            f"Invalid skills {','.join(skills)!r}: need at least 2 different names of {','.join(ORDER)}"
        )
    return skills


def _order_error(source, found, wanted):
    found = ",".join(found)
    return ValueError(
        f"Incompatible skill mapping: {source} holds the skill order {found or '(none)'}, but this run "
        f"asks for {','.join(wanted)}. Pass --skills {found or '...'}."
    )


def check_onnx(path, skills):
    """Refuse an exported student whose metadata has another skill order."""
    import onnxruntime as ort

    meta = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    ).get_modelmeta().custom_metadata_map
    found = tuple(filter(None, meta.get("skills", "").split(",")))
    if found != tuple(skills):
        raise _order_error(path, found, skills)
    return meta


HIDDEN = (256, 256)


def _mlp(inputs, hidden):
    sizes = (inputs, *hidden)
    parts = [p for a, b in zip(sizes, sizes[1:]) for p in (nn.Linear(a, b), nn.ELU())]
    return nn.Sequential(*parts, nn.Linear(sizes[-1], 15))


class Student(nn.Module):
    def __init__(self, skills=ORDER, hidden=HIDDEN):
        super().__init__()
        self.skills = select_skills(skills)
        self.register_buffer("obs_mean", torch.zeros(65))
        self.register_buffer("obs_std", torch.ones(65))
        self.net = _mlp(65 + len(self.skills), hidden)

    def forward(self, obs, skill):
        x = (obs - self.obs_mean) / self.obs_std.clamp_min(MIN_STD)
        return self.net(torch.cat((x, skill), dim=-1))


def _load_frames(path, skill):
    with np.load(path, allow_pickle=False) as src:
        x, y = src["obs"], src["action"]
        if str(src["skill"]) != skill or x.ndim != 2 or x.shape[1] != 65 or y.shape != (len(x), 15):
            raise ValueError(f"{path} does not hold {skill} demonstrations [N,65] -> [N,15]")
    return x, y


def _load_transition(path, skill, rows):
    """Return frame flags for the first second after a skill handoff, or zeros for old data."""
    with np.load(path, allow_pickle=False) as src:
        if str(src["skill"]) != skill:
            raise ValueError(f"{path} does not hold {skill} demonstrations")
        transition = src["transition"] if "transition" in src else np.zeros(rows, dtype=bool)
    if transition.shape != (rows,):
        raise ValueError(f"{path} has invalid transition flags")
    return torch.from_numpy(transition.astype(bool, copy=False))


def _sampling_pools(transition, transition_weight):
    """Precompute compact frame pools and the transition sampling fraction."""
    if not math.isfinite(transition_weight) or transition_weight < 1:
        raise ValueError("transition_weight must be at least 1")
    if transition_weight == 1:
        return torch.arange(len(transition), device=transition.device), torch.empty(
            0, dtype=torch.long, device=transition.device
        ), 0.0
    marked = torch.nonzero(transition, as_tuple=False).flatten()
    ordinary = torch.nonzero(~transition, as_tuple=False).flatten()
    fraction = 0.0 if not len(marked) else (
        1.0 if not len(ordinary) else
        transition_weight * len(marked) / (len(ordinary) + transition_weight * len(marked))
    )
    return ordinary, marked, fraction


def _sample_indices(pools, batch):
    """Draw uniformly, or oversample marked handoff frames from two precomputed pools."""
    ordinary, marked, fraction = pools
    device = ordinary.device if len(ordinary) else marked.device
    if fraction == 0:
        return torch.randint(len(ordinary), (batch,), device=device)
    if fraction == 1:
        return marked[torch.randint(len(marked), (batch,), device=device)]
    use_marked = torch.rand(batch, device=device) < fraction
    ordinary_rows = ordinary[torch.randint(len(ordinary), (batch,), device=device)]
    marked_rows = marked[torch.randint(len(marked), (batch,), device=device)]
    return torch.where(use_marked, marked_rows, ordinary_rows)


def make_teacher(skill, model):
    """Teacher of one skill: obs [N,65] -> action [N,15] tensors.

    The 61 -> 14 walker has no mouth output. The robot daemon and training.baselines hold the mouth
    closed for it, so its labels do too (the student export owns the mouth).
    """
    act = teacher(model)
    if skill != "walk":
        return act
    from .evaluate import MOUTH_IDLE

    def held(obs):
        action = act(obs)
        action[:, layout.MOUTH] = MOUTH_IDLE
        return action

    return held


def _numpy(act):
    return lambda x: act(torch.from_numpy(x)).numpy()


def _student_play(net, skill, device="cpu"):
    """obs [N,65] tensor -> action of the student for one skill."""
    code = torch.eye(len(net.skills), device=device)[net.skills.index(skill)]

    def act(obs):
        with torch.no_grad():
            return net(obs, code.expand(len(obs), -1))

    return act


def _check_seed(seed):
    from .evaluate import FINAL_SEEDS

    if seed in FINAL_SEEDS:
        raise ValueError(f"seed {seed} is reserved for the final test")


def collect(
    skill, model, path, steps, device, seed=0, noise=0.05, student=None, append=False,
    skills=ORDER, envs=16,
):
    """Roll out the teacher, or the student when given, and label every frame with the clean teacher action.

    kick_from_walk and pick_from_walk start every episode from the walking bank, as in the evaluator.
    """
    from mjlab.envs import ManagerBasedRlEnv
    from .evaluate import DEFAULT_BANK, FROM_WALK

    skills = select_skills(skills)
    if skill not in skills:
        raise ValueError(f"{skill} is not in the selected skills {','.join(skills)}")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    _check_seed(seed)
    if path.exists() and not append:
        raise FileExistsError(f"{path} exists; pass --append to add frames")
    old = _load_frames(path, skill) if append and path.exists() else None
    torch.manual_seed(seed)
    policy = make_teacher(skill, model)
    drive = None
    if student is not None:
        net = Student(skills).to(device).eval()
        restore(student, net)
        drive = _student_play(net, skill, device)
    cfg = base.make_microduck_velocity_env_cfg() if skill == "walk" else build(skill)[0]
    cfg.seed = seed
    cfg.scene.num_envs = envs
    if skill in FROM_WALK:
        os.environ.setdefault("DUCK_BANK", str(DEFAULT_BANK))
        cfg.events["handoff"].params = {"force_mid_stride": True}
    env = ManagerBasedRlEnv(cfg, device=device)
    frames, labels, dropped = [], [], 0
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            x = obs["actor"].detach()
            finite = torch.isfinite(x).all(dim=1)
            safe = torch.where(finite[:, None], x, torch.zeros_like(x))
            label = policy(safe)
            if drive is None:
                act = label
            else:
                act = drive(safe)
                if not torch.isfinite(act).all():
                    raise ValueError("Nonfinite student action")
            if noise > 0:
                act = act + noise * torch.randn_like(act)
            keep = finite & torch.isfinite(label).all(dim=1)
            dropped += int((~keep).sum())
            frames.append(x[keep].cpu().numpy().copy())
            labels.append(label[keep].cpu().numpy().copy())
            obs, *_ = env.step(act)
    finally:
        env.close()
    x, y = np.concatenate(frames), np.concatenate(labels)
    added = len(x)
    if old is not None:
        x, y = np.concatenate([old[0], x]), np.concatenate([old[1], y])
    flags = np.zeros(len(x), dtype=bool)
    if old is not None:
        flags[:len(old[0])] = _load_transition(path, skill, len(old[0])).numpy()
    np.savez_compressed(path, skill=skill, obs=x, action=y, transition=flags)
    print(f"saved {len(x)} frames to {path}; dropped {dropped} non-finite frames", flush=True)
    return dict(added=added, total=len(x), dropped=dropped)


# ---------------------------------------------------------------- walk -> skill -> walk
# The training envs of the skills never show the walker after a skill, and only the from-walk tasks
# start a skill from a walking state. Chain makes these states. collect_changes turns them into
# demonstrations and tools/distill_accept.py uses the same episode to test the changes in mjlab.
# The rules are those of tools/nav_accept.py: from-walk skills change in mid-stride both ways;
# turn_fast and dance_steps settle first and hand back in mid-stride; the others settle both ways.


def change_modes(skill):
    from tools.nav_accept import KEEP_STEPPING
    from .evaluate import FROM_WALK

    moving = skill in FROM_WALK or skill == "carry_walk"
    return ("midstride" if moving else "settle",
            "midstride" if moving or skill in KEEP_STEPPING else "settle")


def skill_seconds(skill):
    from nav.skill_policies import SKILL_SPECS
    from .evaluate import SECONDS

    spec = SKILL_SPECS[skill]
    if skill in ("turn_fast", "dance_steps", "carry_walk"):
        return SECONDS[skill]
    return float(spec.get("duration_s", spec.get("period_s")))


class Chain:
    """A driver for training.evaluate.rollout: walk, change, skill, change, walk.

    walk, skill_policy: numpy obs [B,65] -> action [B,15]. labels: (walk teacher, skill teacher) to
    record demonstrations. The command slots of the observation are written here, so the walker sees
    a velocity command and the skill sees its own command in the skill's env.
    """

    def __init__(self, skill, walk, skill_policy, seed, labels=None, noise=0.0):
        self.task, self.walk, self.skill, self.seed = skill, walk, skill_policy, seed
        self.labels, self.noise = labels, noise

    def begin(self, env, ball_xy):
        from nav.skill_policies import SKILL_SPECS
        from tools import nav_accept as na

        n, dt = env.num_envs, float(env.step_dt)
        self.rng = np.random.default_rng(self.seed)
        self.cmd = np.stack(
            [self.rng.uniform(*na.CMD_RANGE[k], n) for k in ("vx", "vy", "wz")], axis=1
        ).astype(np.float32)
        self.walk_steps = self.rng.integers(na.WALK_STEPS[0], na.WALK_STEPS[1] + 1, n)
        self.mode_to, self.mode_back = change_modes(self.task)
        self.n_skill = round(skill_seconds(self.task) / dt)
        self.period = float(SKILL_SPECS[self.task].get("period_s", 0.0))
        # 0 walk, 1 settle before the skill, 2 skill, 3 settle after it, 4 walk again
        self.seg = np.zeros(n, dtype=int)
        self.calm = np.zeros(n, dtype=int)
        self.to_k, self.skill_start, self.back_k, self.walk_k, self.end_k = (
            np.full(n, -1) for _ in range(5))
        self.timeout = {name: np.zeros(n, dtype=bool) for name in ("walk_to_skill", "skill_to_walk")}
        self.ball_start = ball_xy.copy()
        self.notes = [{} for _ in range(n)]
        self.frames = []  # (obs, label, walker in charge, skill frame - start, walk frame - change)

    def _advance(self, env, k):
        """Move each env to its segment for this frame."""
        from nav.sim import HANDOFF_SETTLE_STEPS, HANDOFF_TIMEOUT_S
        from tools import nav_accept as na
        from .baselines import StopThen

        dt = float(env.step_dt)
        timeout = round(HANDOFF_TIMEOUT_S / dt)
        data = env.scene["robot"].data
        settled = StopThen._settled(self, env)
        due = (self.seg == 0) & (k >= self.walk_steps)
        if self.mode_to == "midstride":  # wait at most 1 s more for a moving stride
            stride = ((data.root_link_lin_vel_b[:, 0] > 0.04)
                      & (data.projected_gravity_b[:, 2] < -0.94)).numpy()
            due &= stride | (k >= self.walk_steps + na.STRIDE_WAIT_STEPS)
        self.to_k[due] = k
        self.calm[due] = 0
        self.seg[due] = 2 if self.mode_to == "midstride" else 1
        self.skill_start[due & (self.seg == 2)] = k

        for seg, since, name in ((1, self.to_k, "walk_to_skill"), (3, self.back_k, "skill_to_walk")):
            here = self.seg == seg
            self.calm[here] = np.where(settled[here], self.calm[here] + 1, 0)
            late = here & (k - since >= timeout)
            go = here & (self.calm >= HANDOFF_SETTLE_STEPS)
            self.timeout[name][late & ~go] = True
            go |= late
            self.seg[go] = seg + 1
            (self.skill_start if seg == 1 else self.walk_k)[go] = k

        done = (self.seg == 2) & (k - self.skill_start >= self.n_skill)
        self.back_k[done] = k
        self.calm[done] = 0
        if self.mode_back == "midstride":
            self.seg[done] = 4
            self.walk_k[done] = k
        else:
            self.seg[done] = 3
        last = (self.seg == 4) & (self.end_k < 0) & (k - self.walk_k >= na.WALK_AFTER_STEPS - 1)
        self.end_k[last] = k

    def __call__(self, env, k, x):
        from .baselines import StopThen
        from . import evaluate as ev

        n, dt = env.num_envs, float(env.step_dt)
        kick = self.task == "kick_from_walk"
        if kick and k == 0:  # the ball relative to the foot and heading, as placed at the reset
            foot, yaw = StopThen._foot_and_heading(self, env)
            self.rel = StopThen._rotate(self.ball_start - foot, -yaw)
        before = self.skill_start.copy()
        self._advance(env, k)
        walker = np.isin(self.seg, (0, 1, 4))
        twist, head = slice(*layout.OBS["twist"]), slice(*layout.OBS["head_pose"])
        x = x.copy()
        for name in ("head_pose", "body_pose"):
            x[:, slice(*layout.OBS[name])] = 0.0
        x[:, slice(*layout.OBS["mouth"])] = ev.MOUTH_IDLE

        wx = x.copy()
        wx[:, twist] = np.where((self.seg == 1)[:, None], 0.0, self.cmd)
        sx = x.copy()
        since = np.where(self.seg == 2, k - self.skill_start, 0)
        phase = np.zeros(n, dtype=np.float32)
        if self.task == "turn_fast":
            sx[:, twist] = 0.0
            sx[:, twist.start + 2] = ev._turn_frames(self.n_skill, dt)[np.clip(since, 0, self.n_skill - 1)]
        elif self.task == "carry_walk":
            sx[:, twist] = ev.CARRY_CMD
            sx[:, head.start + 1] = ev.CARRY_HEAD_PITCH
        elif self.period > 0:
            phase = ((since * dt / self.period) % 1.0).astype(np.float32)
            sx[:, twist] = 0.0
            sx[:, twist.start] = np.cos(2 * math.pi * phase)
            sx[:, twist.start + 1] = np.sin(2 * math.pi * phase)
        else:
            sx[:, twist] = 0.0
        term = env.command_manager.get_term("twist")
        if hasattr(term, "_gp_phase"):  # mouth load, rewards and the lie_down fall rule read it
            angle = torch.from_numpy(2 * math.pi * phase)
            term._gp_phase[:] = angle / (2 * math.pi)
            term.vel_command_b[:, 0], term.vel_command_b[:, 1] = angle.cos(), angle.sin()
        if kick:
            new = np.flatnonzero((before < 0) & (self.skill_start >= 0))
            if new.size:
                foot, yaw = StopThen._foot_and_heading(self, env)
                xy = foot[new] + StopThen._rotate(self.rel[new], yaw[new])
                StopThen._write_ball(self, env, new, xy)
                self.ball_start[new] = xy
            parked = np.flatnonzero(self.skill_start < 0)
            if parked.size:
                StopThen._write_ball(self, env, parked, np.full((parked.size, 2), 3.0))

        action = np.where(walker[:, None], self.walk(wx), self.skill(sx)).astype(np.float32)
        if self.labels:
            walk_label, skill_label = self.labels
            obs = np.where(walker[:, None], wx, sx)
            label = np.where(walker[:, None], walk_label(wx), skill_label(sx))
            self.frames.append((
                obs, label.astype(np.float32), walker,
                np.where(self.seg == 2, since, -1),
                np.where(self.seg == 4, k - self.walk_k, -1),
            ))
        if self.noise > 0:
            action = action + (self.noise * self.rng.standard_normal(action.shape)).astype(np.float32)
        return action

    def trials(self, R):
        """Per env: did each change happen without a loss? A trial lost before a change fails it."""
        bad = R["fell"] | R["other"]
        T = len(bad)
        first = np.where(bad.any(0), bad.argmax(0), T)
        out = []
        for i in range(len(first)):
            back, end = int(self.back_k[i]), int(self.end_k[i])
            to_lost = bool(first[i] < (back if back >= 0 else T))
            back_lost = bool(back >= 0 and back <= first[i] <= (end if end >= 0 else T - 1))
            late_to, late_back = (bool(v[i]) for v in self.timeout.values())
            out.append(dict(
                seed=self.seed, env=i,
                walk_to_skill=dict(passed=back >= 0 and not to_lost and not late_to,
                                   lost=to_lost, timeout=late_to),
                skill_to_walk=dict(passed=end >= 0 and first[i] > end and not late_back,
                                   lost=back_lost, timeout=late_back),
            ))
        return out


def rollout_env(task, seed, envs, seconds, driver, mid_stride=False, imu_lag_max=None):
    """One CPU env in play mode, set up as training.evaluate.evaluate does, and one rollout.
    imu_lag_max: cap on the delay of the two IMU observations, in policy steps."""
    from mjlab.envs import ManagerBasedRlEnv
    from . import evaluate as ev

    os.environ.setdefault("DUCK_BANK", str(ev.DEFAULT_BANK))
    if task == "walk":
        cfg = base.make_microduck_velocity_env_cfg(play=True)
    else:
        cfg = build(task, play=True)[0]
    cfg.seed = seed
    cfg.scene.num_envs = envs
    cfg.auto_reset = False
    cfg.episode_length_s = seconds + 1.0
    if mid_stride:
        cfg.events["handoff"].params = {"force_mid_stride": True}
    if imu_lag_max is not None:
        for name in ("base_ang_vel", "projected_gravity"):
            term = cfg.observations["actor"].terms[name]
            term.delay_max_lag = min(term.delay_max_lag, imu_lag_max)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        clip = getattr(env.action_manager, "_clip", None)
        if clip is not None:
            lo, hi = clip[0, :, 0].cpu().numpy(), clip[0, :, 1].cpu().numpy()
        else:
            lo, hi = np.full(ev.ACT_DIM, -np.inf), np.full(ev.ACT_DIM, np.inf)
        R, _, _ = ev.rollout(env, driver, task, seconds, seed, (lo, hi))
    finally:
        env.close()
    return R


# The walk env delays the IMU by at most 1 step; the gesture envs by up to 3, which the walker never
# saw. An env has one delay for both policies, so a Chain episode uses the walker's: with 3 the
# walk teacher fell in 6 of 32 settle phases before deep_squat, with 1 in none. 0..1 is inside every
# skill's own range. nav.sim delays each policy by its own maximum.
WALK_IMU_LAG = 1


def chain_rollout(driver, envs=16):
    """Run one Chain episode per env. Returns the recorded arrays of evaluate.rollout."""
    from nav.sim import CONTROL_DT, HANDOFF_TIMEOUT_S
    from tools import nav_accept as na
    from .evaluate import FROM_WALK

    steps = na.WALK_STEPS[1] + na.STRIDE_WAIT_STEPS + na.WALK_AFTER_STEPS + 5
    seconds = steps * CONTROL_DT + 2 * HANDOFF_TIMEOUT_S + skill_seconds(driver.task)
    return rollout_env(driver.task, driver.seed, envs, seconds, driver,
                       mid_stride=driver.task in FROM_WALK, imu_lag_max=WALK_IMU_LAG)


def collect_changes(
    skill, walk_model, skill_model, directory, seed=0, episodes=1, noise=0.05, student=None,
    append=False, skills=ORDER, envs=16,
):
    """Demonstrations around the changes: walk frames go to walk.npz, skill frames to <skill>.npz.

    Teachers (or the student when given) drive walk -> skill -> walk; the teacher in charge labels
    each frame. CPU only, as training.evaluate.
    """
    skills = select_skills(skills)
    if skill == "walk" or skill not in skills or "walk" not in skills:
        raise ValueError(f"need walk and one other selected skill, got {skill} of {','.join(skills)}")
    for s in range(seed, seed + episodes):
        _check_seed(s)
    paths = {name: directory / f"{name}.npz" for name in ("walk", skill)}
    if not append and any(p.exists() for p in paths.values()):
        raise FileExistsError(f"{directory} holds frames; pass --append to add frames")
    data, transitions = {}, {}
    for name, path in paths.items():
        if path.exists():
            data[name] = [_load_frames(path, name)]
            transitions[name] = [_load_transition(path, name, len(data[name][0][0]))]
        else:
            data[name], transitions[name] = [], []
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    teachers = (_numpy(make_teacher("walk", walk_model)), _numpy(make_teacher(skill, skill_model)))
    drive = teachers
    if student is not None:
        net = Student(skills).eval()
        restore(student, net)
        drive = tuple(_numpy(_student_play(net, name)) for name in ("walk", skill))
    info = {f"{name}_added": 0 for name in paths}
    info.update(first_steps_walk_to_skill=0, first_steps_skill_to_walk=0, dropped=0, episodes=0,
                walk_to_skill_passed=0, skill_to_walk_passed=0)
    for s in range(seed, seed + episodes):
        chain = Chain(skill, *drive, seed=s, labels=teachers, noise=noise)
        R = chain_rollout(chain, envs)
        T = len(R["ok"])
        # A frame counts while the env was live when it was seen, up to the end of its episode.
        live = np.concatenate([np.ones((1, envs), dtype=bool), R["ok"][:-1]])
        live &= (chain.end_k < 0) | (np.arange(T)[:, None] <= chain.end_k)
        obs, label, walker, since_skill, since_walk = (np.stack(v) for v in zip(*chain.frames))
        finite = np.isfinite(obs).all(-1) & np.isfinite(label).all(-1)
        info["dropped"] += int((live & ~finite).sum())
        keep = live & finite
        for name, mine in (("walk", keep & walker), (skill, keep & ~walker)):
            data[name].append((obs[mine], label[mine]))
            marked = (since_walk >= 0) & (since_walk < FIRST_STEPS) if name == "walk" else (
                (since_skill >= 0) & (since_skill < FIRST_STEPS)
            )
            transitions[name].append(marked[mine])
            info[f"{name}_added"] += int(mine.sum())
        info["first_steps_walk_to_skill"] += int(
            (keep & (since_skill >= 0) & (since_skill < FIRST_STEPS)).sum())
        info["first_steps_skill_to_walk"] += int(
            (keep & (since_walk >= 0) & (since_walk < FIRST_STEPS)).sum())
        for trial in chain.trials(R):
            info["episodes"] += 1
            for key in ("walk_to_skill", "skill_to_walk"):
                info[f"{key}_passed"] += int(trial[key]["passed"])
    for name, path in paths.items():
        x, y = (np.concatenate(v) for v in zip(*data[name]))
        transition = np.concatenate(transitions[name])
        np.savez_compressed(path, skill=name, obs=x, action=y, transition=transition)
        info[f"{name}_total"] = len(x)
        info[f"{name}_transition"] = int(transition.sum())
    print(f"changes {skill}: {json.dumps(info)}", flush=True)
    return info


def relabel(skill, walk_model, directory, frames=100_000, seed=0, skills=ORDER):
    """Add skill observations to walk.npz with the walker's command slots and the walker's action.

    The last action tells which skill ran before, so a student can learn to read the skill from it
    and to ignore the one-hot code. After a change it then goes on with the old skill (seen for
    kick -> walk). Here the same state has another answer for another code, so the code decides.
    """
    from tools.nav_accept import CMD_RANGE
    from .evaluate import MOUTH_IDLE

    skills = select_skills(skills)
    if skill == "walk" or skill not in skills or "walk" not in skills:
        raise ValueError(f"need walk and one other selected skill, got {skill} of {','.join(skills)}")
    path = directory / "walk.npz"
    x, y = _load_frames(path, "walk")
    source, _ = _load_frames(directory / f"{skill}.npz", skill)
    rng = np.random.default_rng(seed)
    obs = source[np.sort(rng.choice(len(source), min(frames, len(source)), replace=False))].copy()
    for name in ("twist", "head_pose", "body_pose"):
        obs[:, slice(*layout.OBS[name])] = 0.0
    obs[:, slice(*layout.OBS["mouth"])] = MOUTH_IDLE
    moving = rng.random(len(obs)) < 0.5  # the other half stands, as after a kick
    twist = np.stack([rng.uniform(*CMD_RANGE[k], len(obs)) for k in ("vx", "vy", "wz")], axis=1)
    obs[moving, slice(*layout.OBS["twist"])] = twist[moving]
    act = _numpy(make_teacher("walk", walk_model))
    label = np.concatenate([act(part) for part in np.array_split(obs, max(1, len(obs) // 4096))])
    flags = np.pad(_load_transition(path, "walk", len(x)).numpy(), (0, len(obs)))
    np.savez_compressed(path, skill="walk", obs=np.concatenate([x, obs]).astype(np.float32),
                        action=np.concatenate([y, label]).astype(np.float32), transition=flags)
    print(f"relabel {skill}: added {len(obs)} frames, {len(x) + len(obs)} in {path}", flush=True)


def load_skill(directory, skill):
    with np.load(directory / f"{skill}.npz", allow_pickle=False) as src:
        x, y = src["obs"], src["action"]
        if (
            str(src["skill"]) != skill
            or not len(x)
            or x.shape != (len(x), 65)
            or y.shape != (len(x), 15)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"Invalid demonstrations for {skill}")
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def _fingerprints(directory, skills):
    found = {}
    for skill in skills:
        path = directory / f"{skill}.npz"
        content = hashlib.sha256()
        with np.load(path, allow_pickle=False) as src:
            for key in ("obs", "action"):
                arr = np.ascontiguousarray(src[key])
                content.update(repr((arr.shape, str(arr.dtype))).encode())
                content.update(arr.tobytes())
        for digest in (hashlib.sha256(path.read_bytes()).hexdigest(), content.hexdigest()):
            found.setdefault(digest, []).append(f"{directory.name}/{path.name}")
    return found


def check_disjoint(train, heldout, skills=ORDER):
    train_fp, held_fp = _fingerprints(train, skills), _fingerprints(heldout, skills)
    shared = [(train_fp[d], held_fp[d]) for d in train_fp.keys() & held_fp.keys()]
    if shared:
        raise ValueError(f"Held-out files repeat training files: {shared}")


def _stats(sets):
    """Mean and std of the observations, each skill weighted equally."""
    means = torch.stack([x.mean(dim=0) for x, _ in sets])
    variances = torch.stack([x.var(dim=0, unbiased=False) for x, _ in sets])
    mean = means.mean(dim=0)
    var = (variances + (means - mean) ** 2).mean(dim=0)
    return mean, var.sqrt().clamp_min(MIN_STD)


@torch.no_grad()
def _errors(net, sets, device):
    """Mean absolute action error of each skill."""
    net.eval()
    out = {}
    for index, skill in enumerate(net.skills):
        x, y = sets[skill] if isinstance(sets, dict) else sets[index]
        code = torch.eye(len(net.skills))[index].repeat(len(x), 1).to(device)
        pred = net(x.to(device), code)
        out[skill] = float((pred - y.to(device)).abs().mean())
    net.train()
    return out


def save(path, net, opt, epoch, loss=None, scaler=None):
    temp = path.with_suffix(".partial")
    state = dict(
        order=net.skills,
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        epoch=epoch,
        loss=loss,
        rng=torch.get_rng_state(),
    )
    if scaler is not None and scaler.is_enabled():
        state["scaler"] = scaler.state_dict()
    torch.save(state, temp)
    temp.replace(path)


def restore(path, net):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(state["order"]) != net.skills:
        raise _order_error(path, tuple(state["order"]), net.skills)
    if "obs_mean" not in state["model"]:
        raise ValueError("Checkpoint has no observation normalizer; it predates this student")
    weights = [v for k, v in state["model"].items() if k.startswith("net.") and v.ndim == 2]
    hidden = tuple(w.shape[0] for w in weights[:-1])
    if hidden != tuple(m.out_features for m in net.net if isinstance(m, nn.Linear))[:-1]:
        # The file decides the size of the network, so every reader works with any size.
        net.net = _mlp(weights[0].shape[1], hidden).to(net.obs_mean.device)
    net.load_state_dict(state["model"])
    return state


def fit(
    directory, checkpoint, heldout, epochs, device, resume, skills=ORDER, fused=False, fp16=False,
    hidden=HIDDEN, batch=64, lr=3e-4, final_lr=None, transition_weight=1.0,
):
    """fused: fused AdamW. fp16: FP16 autocast of the forward passes with loss scaling; the
    weights, the losses and the clipped gradients stay in FP32. batch: frames per skill.
    final_lr: cosine decay from lr to this value over the epochs."""
    skills = select_skills(skills)
    if checkpoint.exists() and not resume:
        raise FileExistsError(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    check_disjoint(directory, heldout, skills)
    sets = [load_skill(directory, skill) for skill in skills]
    transition = [
        _load_transition(directory / f"{skill}.npz", skill, len(x)) for skill, (x, _) in zip(skills, sets)
    ]
    held = {skill: load_skill(heldout, skill) for skill in skills}
    net = Student(skills, hidden).to(device)
    if resume:
        saved = restore(checkpoint, net)  # before the optimizer: this can replace the layers
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True if fused else None)
    kind = torch.device(device).type
    where = device if kind == "cuda" else "cpu"  # small enough for the GPU memory
    sets = [(x.to(where), y.to(where)) for x, y in sets]
    sample_pools = [_sampling_pools(flags.to(where), transition_weight) for flags in transition]
    scaler = torch.amp.GradScaler(kind, enabled=fp16)
    start, last = 0, None
    if resume:
        state = saved
        for group in state["optimizer"]["param_groups"]:
            group["fused"] = True if fused else None  # this run's switch, not the saved one
        opt.load_state_dict(state["optimizer"])
        if fp16 and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        start, last = state["epoch"], state.get("loss")
        torch.set_rng_state(state["rng"])
    else:
        mean, std = _stats(sets)
        net.obs_mean.copy_(mean.to(device))
        net.obs_std.copy_(std.to(device))

    def forward(x, code):
        with torch.autocast(kind, dtype=torch.float16, enabled=fp16):
            out = net(x, code)
        return out.float()

    codes = torch.eye(len(skills), device=device)
    lo, hi = layout.OBS["last_action"]
    done, history = start, []
    started = time.perf_counter()
    steps = max(1, max(len(x) for x, _ in sets) // batch)
    for epoch in range(start, epochs):
        for step in range(steps):
            if final_lr is not None:
                part = (epoch + step / steps) / epochs
                now = final_lr + (lr - final_lr) * (1 + math.cos(math.pi * part)) / 2
                for group in opt.param_groups:
                    group["lr"] = now
            rows = []
            for (x, y), pools in zip(sets, sample_pools):
                idx = _sample_indices(pools, batch)
                rows.append((x[idx], y[idx]))
            x, y = (torch.cat(v).to(device) for v in zip(*rows))
            code = codes.repeat_interleave(batch, dim=0)
            pred = forward(x, code)
            loss = nn.functional.smooth_l1_loss(pred, y)
            # Teach intermediate commands on the same state, with the last
            # executed action as the continuity target at the switch.
            prev = torch.roll(code, batch * int(torch.randint(1, len(skills), ())), 0)
            alpha = torch.rand(len(x), 1).to(device)
            mid = forward(x, torch.lerp(prev, code, alpha))
            loss += 0.2 * nn.functional.smooth_l1_loss(
                mid, torch.lerp(x[:, lo:hi], y, alpha)
            )
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # the clip must see the true gradients
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        last = float(loss.detach())
        done = epoch + 1
        save(checkpoint, net, opt, done, last, scaler)
        errors = _errors(net, held, device)
        history.append(dict(epoch=done, loss=last, heldout_error=errors))
        print(done, last, errors, flush=True)
    report = dict(
        epoch=done,
        train_loss=last,
        train_error=_errors(net, sets, device),
        heldout_error=_errors(net, held, device),
        history=history,
        skills=list(skills),
        frames={skill: len(x) for skill, (x, _) in zip(skills, sets)},
        fused=fused,
        fp16=fp16,
        hidden=list(hidden),
        batch=batch,
        lr=lr,
        final_lr=final_lr,
        transition_weight=transition_weight,
        transition_frames={skill: int(flags.sum()) for skill, flags in zip(skills, transition)},
        device=device,
        seconds=time.perf_counter() - started,  # the epochs of this call, without loading
    )
    (checkpoint.parent / "distill_report.json").write_text(json.dumps(report, indent=2))


def export(checkpoint, path, skills=ORDER):
    import onnx
    import onnxruntime as ort

    net = Student(skills).eval()
    restore(checkpoint, net)
    x, c = torch.zeros(len(net.skills), 65), torch.eye(len(net.skills))
    torch.onnx.export(
        net,
        (x, c),
        str(path),
        input_names=["obs", "skill"],
        output_names=["action"],
        dynamic_axes={name: {0: "batch"} for name in ("obs", "skill", "action")},
        dynamo=False,
        opset_version=17,
    )
    model = onnx.load(path)
    onnx.helper.set_model_props(
        model, dict(skills=",".join(net.skills), layout="mouth-v1", mouth="policy")
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = sess.run(None, {"obs": x.numpy(), "skill": c.numpy()})[0]
    np.testing.assert_allclose(result, net(x, c).detach().numpy(), rtol=1e-4, atol=1e-5)


class _FixedSkill(nn.Module):
    def __init__(self, net, code):
        super().__init__()
        self.net = net
        self.register_buffer("code", code)

    def forward(self, obs):
        return self.net(obs, self.code.expand(obs.shape[0], -1))


def export_skill(checkpoint, skill, path, skills=ORDER):
    """One-input ONNX: obs [B,65] -> actions [B,15], with the skill code fixed as a constant."""
    import onnx
    import onnxruntime as ort

    skills = select_skills(skills)
    if skill not in skills:
        raise ValueError(f"{skill} is not in the selected skills {','.join(skills)}")
    net = Student(skills).eval()
    restore(checkpoint, net)
    code = torch.eye(len(skills))[skills.index(skill)][None]
    model = _FixedSkill(net, code).eval()
    x = torch.zeros(2, 65)
    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
        opset_version=17,
    )
    proto = onnx.load(path)
    onnx.helper.set_model_props(
        proto,
        # task_id: nav.sim reads it to know how to drive the file.
        dict(skills=",".join(skills), skill=skill, task_id=skill, layout="mouth-v1", mouth="policy"),
    )
    onnx.checker.check_model(proto)
    onnx.save(proto, path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probe = torch.randn(5, 65)
    result = sess.run(None, {"obs": probe.numpy()})[0]
    np.testing.assert_allclose(result, model(probe).detach().numpy(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(required=True)
    specs = [
        (collect, ["skill", "model", "path"]),
        (collect_changes, ["skill", "walk_model", "skill_model", "directory"]),
        (relabel, ["skill", "walk_model", "directory"]),
        (fit, ["directory", "checkpoint"]),
        (export, ["checkpoint", "path"]),
        (export_skill, ["checkpoint", "skill", "path"]),
    ]
    for fn, names in specs:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for name in names:
            if name == "skill":
                p.add_argument(name, choices=ORDER)
            else:
                p.add_argument(name, type=Path)
        p.add_argument("--skills", type=select_skills, default=ORDER,
                       help="skills of the student in one-hot order, comma separated (default: all)")
        if fn in (collect, fit):
            p.add_argument("--device", default="cpu")
        if fn in (collect, collect_changes):
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--noise", type=float, default=0.05)
            p.add_argument("--student", type=Path, default=None)
            p.add_argument("--append", action="store_true")
            p.add_argument("--envs", type=int, default=16)
        if fn == relabel:
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--frames", type=int, default=100_000)
        if fn == collect:
            p.add_argument("--steps", type=int, default=1000)
        if fn == collect_changes:
            p.add_argument("--episodes", type=int, default=1, help="seeds --seed .. --seed+N-1")
        if fn == fit:
            p.add_argument("--heldout", type=Path, required=True)
            p.add_argument("--epochs", type=int, required=True)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--fused", action="store_true", help="fused AdamW")
            p.add_argument("--fp16", action="store_true", help="FP16 autocast with loss scaling")
            p.add_argument("--hidden", default=HIDDEN, help="layer sizes, for example 512,512,256",
                           type=lambda s: tuple(int(v) for v in s.split(",")))
            p.add_argument("--batch", type=int, default=64, help="frames per skill in a step")
            p.add_argument("--lr", type=float, default=3e-4)
            p.add_argument("--final-lr", type=float, default=None, help="cosine decay to this value")
            p.add_argument("--transition-weight", type=float, default=1.0,
                           help="sampling weight for marked handoff frames (default: uniform)")
    args = vars(cli.parse_args())
    args.pop("fn")(**args)
