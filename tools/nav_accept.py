"""Acceptance of the single-skill policies in nav.sim against the approved limits.

    python -m tools.nav_accept TASK ONNX [--dynamics training|infer|both] [--seeds 1000-1009]
                                [--trials-per-seed 16] [--walker walk] [--out-dir D] [--suffix S]
                                [--no-baseline] [--overwrite] [--final]

One trial: walk with the 61/14 walker, change to the skill, run it, change back, walk 2 s.
kick_from_walk and pick_from_walk change in mid-stride both ways. turn_fast and dance_steps keep
stepping at a zero command, so they settle before the skill and hand back in mid-stride. The other
tasks settle both ways.
The values are computed by training.evaluate and judged by training.marks. The baseline of
kick_from_walk, pick_from_walk and deep_squat (see training/baselines.py) runs on the same trials
and gets its own report. Seeds 4000-4009 need --final.

Length of the skill part (the frames the values are computed from):
  kick_from_walk  6 s from the change (marks: "standing at 6 s"). The skill hands back at
                  sim.skill_done (3 s); the walker then holds a zero command up to 6 s.
  pick_from_walk, deep_squat, bow_deep, lie_down  one phase period (sim.skill_done)
  dance_steps 6 s, turn_fast 20 s (training.evaluate.SECONDS)
In the baselines of kick and pick the part starts when the walker is told to stop, so the settle
time counts, as in training/baselines.py.

A trial stops at the first loss (fall, non-finite state; for lie_down also a supine or side lie).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import sys
from pathlib import Path

import mujoco
import numpy as np

from nav import policies as pol
from nav import sim as simmod
from nav import skill_policies as sp
from nav.stats import wilson_ci
from training import baselines as bl
from training import evaluate as ev
from training import marks

NAV = Path(__file__).resolve().parents[1]
OUT_DIR = NAV / "reports" / "eval" / "nav_step3"
DT = simmod.CONTROL_DT
TASKS = ("turn_fast", "kick_from_walk", "pick_from_walk", "lie_down", "deep_squat", "bow_deep",
         "dance_steps")
TIMED = ("dance_steps", "turn_fast")        # run for ev.SECONDS, not until skill_done
BASELINES = dict(kick_from_walk="kick_right", pick_from_walk="pick_user_20k", deep_squat="velstand")

# Variation inside a seed. vx starts at 0.25: from a standing start "walk" ignores vx <= 0.2.
CMD_RANGE = dict(vx=(0.25, 0.40), vy=(-0.04, 0.04), wz=(-0.35, 0.35))
WALK_STEPS = (75, 150)          # 1.5-3 s, so that the gait phase at the change varies
STRIDE_WAIT_STEPS = 50          # from-walk tasks: wait at most 1 s more for a moving stride
BALL_NOISE_M = 0.01             # training/handoff.py: foot + 9 cm ahead +- 1 cm per axis
BALL_PARK = (-3.0, 3.0)         # out of the way until the change
WALK_AFTER_STEPS = 100          # 2 s
BALL_STILL_M = 0.001            # ball motion allowed before the first robot contact


class Lost(Exception):
    pass


def check_seeds(seeds, final: bool):
    reserved = sorted(set(seeds) & set(ev.FINAL_SEEDS))
    if reserved and not final:
        raise SystemExit(f"error: seeds {reserved} are reserved for the final acceptance (--final)")


def draw_trials(seed: int, n: int) -> list[dict]:
    """The variation of the n trials of one seed. The first k trials do not depend on n."""
    rng = np.random.default_rng(seed)
    out = []
    for env in range(n):
        d = dict(seed=seed, env=env,
                 vin=float(rng.uniform(*simmod.BAM_VIN_RANGE)),
                 vin_drop_gain=float(rng.uniform(*simmod.BAM_VIN_DROP_GAIN_RANGE)))
        d["walk_cmd"] = [float(rng.uniform(*CMD_RANGE[k])) for k in ("vx", "vy", "wz")]
        d["walk_steps"] = int(rng.integers(WALK_STEPS[0], WALK_STEPS[1] + 1))
        d["ball_noise"] = [float(v) for v in rng.uniform(-BALL_NOISE_M, BALL_NOISE_M, 2)]
        # seeds the delays and observation lags inside nav.sim
        d["sim_seed"] = int(rng.integers(10_000, 2 ** 31))
        out.append(d)
    return out


# These skills never get below HANDOFF_JVEL_RAD_S, so a settled change back always times out.
KEEP_STEPPING = ("turn_fast", "dance_steps")


class Runner:
    """One Sim for one policy (or baseline), and the trials on it."""

    def __init__(self, task: str, dynamics: str, onnx=None, baseline: bool = False,
                 walker: str = "walk", scene: str = "flat"):
        spec = sp.SKILL_SPECS[task]
        self.task, self.baseline, self.walker = task, baseline, walker
        self.from_walk = task in ev.FROM_WALK
        self.kick = task == "kick_from_walk"
        self.s = simmod.Sim(scene, walker, robot=spec["robot"], ball=self.kick, dynamics=dynamics,
                            record=False)
        if baseline:
            self.key = BASELINES[task]
            self.s._session(self.key)               # md5 check before any trial
        else:
            self.key = self.s.load_policy(onnx)
            got = self.s._lookup(self.key)["task"]
            if got != task:
                raise SystemExit(f"error: {onnx} is a policy of {got!r}, not of {task!r}")
        # from-walk skills change in mid-stride both ways; a baseline stops first and hands back
        # at once (training/baselines.py).
        self.mode_to = "midstride" if self.from_walk and not baseline else "settle"
        self.mode_back = "midstride" if self.from_walk or task in KEEP_STEPPING else "settle"
        self.period = float(spec.get("period_s", 0.0))
        self._ids()
        self._probe = None
        update = self.s.bam_ctrl.update

        def probed():                               # once before each 5 ms physics step
            if self._probe is not None:
                self._probe()
            update()

        self.s.bam_ctrl.update = probed
        self._step = self.s.step
        self.s.step = self._recorded_step           # also sees the steps inside switch_policy

    def _ids(self):
        m = self.s.model
        self.tip = m.site("mouth_tip").id
        self.feet = [m.site("left_foot").id, m.site("right_foot").id]
        neck = m.body("cable_guide").id
        under = set()
        for b in range(1, m.nbody):
            p = b
            while p and p != neck:
                p = int(m.body_parentid[p])
            if p == neck:
                under.add(b)
        static = [int(m.geom_bodyid[g]) == 0 for g in range(m.ngeom)]
        self.static_geoms = {g for g, v in enumerate(static) if v}
        self.head_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in under}
        self.trunk_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.s.trunk_id}
        self.ball_geom = m.geom("ball_geom").id if self.kick else -1

    # ---------------------------------------------------------- per step

    def _contacts(self):
        """(head force > 1 N, belly touches the floor), as the training sensors."""
        d, m = self.s.data, self.s.model
        total, belly, f = np.zeros(3), False, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b, sign in ((c.geom1, c.geom2, -1.0), (c.geom2, c.geom1, 1.0)):
                if b not in self.static_geoms:
                    continue
                if a in self.trunk_geoms:
                    belly = True
                if a in self.head_geoms:
                    mujoco.mj_contactForce(m, d, i, f)
                    total += sign * (c.frame.reshape(3, 3).T @ f[:3])
        return bool(np.linalg.norm(total) > ev.HEAD_FORCE_N), belly

    def _ball_probe(self):
        s, d = self.s, self.s.data
        if self.first_contact is not None:
            return
        moved = float(np.linalg.norm(d.qpos[s.ball_qadr:s.ball_qadr + 2] - self.ball0))
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.ball_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.ball_geom else g1
            if not s.robot_geoms[other]:
                continue
            m = s.model
            self.first_contact = dict(
                body=m.body(int(m.geom_bodyid[other])).name,
                geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}",
                time_s=round(float(d.time) - self.t_decision, 4))
            return
        self.ball_moved = max(self.ball_moved, moved)

    def _phase_now(self) -> float:
        if self.period <= 0 or self.part != "skill":
            return 0.0
        n = round(self.period / DT)
        return (self.skill_steps % n) / n

    def _recorded_step(self, command):
        gt, obs = self._step(command)
        if self.part == "skill":
            self.skill_steps += 1
        self.t_steps += 1
        d, s = self.s.data, self.s
        q = gt.quat / np.linalg.norm(gt.quat)
        g = s._quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
        phase = self._phase_now()
        finite = np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        fell = gt.fallen or g[2] > ev.FALL_GRAVITY_Z
        other = False
        if self.task == "lie_down" and self.part == "skill":
            if 0.15 <= phase <= 0.9:                 # the prone hold is the goal, not a fall
                fell = False
            other = g[0] < -0.5 or abs(g[1]) > 0.7   # training/tasks.py bad_lie
        lost = ("non-finite state" if not finite else "fall" if fell
                else "other termination" if other else None)
        if self.window:
            head, belly = self._contacts() if self.period else (False, False)
            r = dict(
                ok=lost is None, tilt=math.acos(float(np.clip(-g[2], -1, 1))),
                roll=math.atan2(g[1], -g[2]), pitch=math.atan2(g[0], -g[2]),
                trunk_z=gt.pos3[2], xy=gt.pos3[:2], yaw_b=d.qvel[s.fj_vadr + 5],
                tip_z=d.site_xpos[self.tip][2], feet_z=d.site_xpos[self.feet][:, 2].copy(),
                feet_c=[gt.foot_contacts["left"], gt.foot_contacts["right"]],
                head_c=head, belly=belly, phase=phase,
                cmd_yaw=float(s.command[2]),
                ball_p=s.ball_pos() if self.kick else np.zeros(3),
                ball_v=d.qvel[s.ball_vadr:s.ball_vadr + 3].copy() if self.kick else np.zeros(3),
                kick_dir=self.kick_dir)
            for k, v in r.items():
                self.rec.setdefault(k, []).append(np.array(v, copy=True))
        if lost:
            self.lost = f"{lost} at {self.t_steps * DT:.2f} s"
            self.fall_part = self.part
            raise Lost
        return gt, obs

    # ---------------------------------------------------------- one trial

    def _change(self, name: str, key: str, mode: str) -> bool:
        """switch_policy; on a timeout the trial fails and goes on with a forced change."""
        t0 = self.s.t
        ok = self.s.switch_policy(key, mode=mode)
        self.changes[name] = dict(mode=mode, result="ok" if ok else "timeout",
                                  duration_s=round(float(self.s.t - t0), 3))
        if not ok:
            self.s.force_switch(key)
        return ok

    def trial(self, draw: dict) -> tuple[dict, dict]:
        """(trial record with values, checks and reasons; arrays R of the skill part)."""
        s, task = self.s, self.task
        self.window, self.rec, self.part, self.lost, self.fall_part = False, {}, "walk_before", None, None
        self.skill_steps, self.t_steps, self._probe = 0, 0, None
        self.first_contact, self.ball_moved, self.ball0, self.t_decision = None, 0.0, None, 0.0
        self.kick_dir = np.zeros(2)
        self.changes = {k: dict(mode=m, result="not reached", duration_s=None)
                        for k, m in (("walk_to_skill", self.mode_to), ("skill_to_walk", self.mode_back))}
        extra = dict(vin=draw["vin"], vin_drop_gain=draw["vin_drop_gain"])
        if self.kick:
            extra["ball_xy"] = BALL_PARK
        s.reset(draw["sim_seed"], start_pose=(0.0, 0.0, 0.0), extra=extra)
        info = dict(skill_start=0, mid_stride=False, start=np.zeros(2), ball=np.zeros(2),
                    start_sha1=None, settled=None, change_state=None,
                    skill_end_tilt_deg=None, skill_end_trunk_height_m=None)
        try:
            self._run(draw, info)
        except Lost:
            pass
        finally:
            self._probe = None
        return self._record(draw, info)

    def _run(self, draw: dict, info: dict):
        s, task = self.s, self.task
        cmd = np.array(draw["walk_cmd"])
        for _ in range(draw["walk_steps"]):
            gt, _ = s.step(cmd)
        if self.from_walk:                  # the rule of the training bank (handoff.capture)
            for k in range(STRIDE_WAIT_STEPS + 1):
                info["mid_stride"] = bool(gt.lin_vel_body[0] > 0.04 and self._gravity_z(gt) < -0.94)
                if info["mid_stride"] or k == STRIDE_WAIT_STEPS:
                    break
                gt, _ = s.step(cmd)
        else:
            gt = s.ground_truth()
        # ---- the decision to change
        info["start_sha1"] = hashlib.sha1(np.round(s.data.qpos, 5).tobytes()).hexdigest()[:16]
        info["change_state"] = dict(t_s=round(float(s.t), 3), vx=float(gt.lin_vel_body[0]),
                                    tilt_deg=math.degrees(gt.tilt_rad),
                                    foot_contacts=dict(gt.foot_contacts))
        self.t_decision = float(s.t)
        yaw0 = float(gt.pose2[2])
        self.kick_dir = np.array([math.cos(yaw0), math.sin(yaw0)])
        if self.kick:                       # ball relative to the foot, in the heading frame
            rel = 0.09 * self.kick_dir + np.array(draw["ball_noise"])
            c, sn = math.cos(yaw0), math.sin(yaw0)
            self.ball_rel = np.array([c * rel[0] + sn * rel[1], -sn * rel[0] + c * rel[1]])
        decision_window = self.from_walk        # time limits are measured from the decision
        if decision_window:
            self.window, info["start"] = True, gt.pos3[:2].copy()
        self.part = "change_to_skill"
        ok = self._change("walk_to_skill", self.key, self.mode_to)
        if self.baseline:
            info["settled"] = ok
        if decision_window:
            info["skill_start"] = len(self.rec.get("ok", []))
        else:
            self.window, info["start"] = True, s.ground_truth().pos3[:2].copy()
        if self.kick:
            self._place_ball(info)
        self.part = "skill"
        self._skill()
        end = s.ground_truth()
        info["skill_end_tilt_deg"] = math.degrees(end.tilt_rad)
        info["skill_end_trunk_height_m"] = float(end.pos3[2])
        if not self.from_walk:
            self.window = False
        self.part = "change_back"
        self._change("skill_to_walk", self.walker, self.mode_back)
        if self.from_walk:                      # zero command to the end of the skill part
            self.part = "stand_hold"
            total = (round(ev.SECONDS[task] / DT) if self.kick
                     else info["skill_start"] + round(self.period / DT))
            while len(self.rec["ok"]) < total:
                s.step(np.zeros(3))
            self.window = False
        self.part = "walk_after"
        for _ in range(WALK_AFTER_STEPS):
            s.step(cmd)

    def _gravity_z(self, gt) -> float:
        q = gt.quat / np.linalg.norm(gt.quat)
        return float(self.s._quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))[2])

    def _place_ball(self, info):
        s = self.s
        mujoco.mj_forward(s.model, s.data)
        foot = s.data.site("right_foot").xpos[:2].copy()
        yaw = float(s.ground_truth().pose2[2])
        c, sn = math.cos(yaw), math.sin(yaw)
        r = self.ball_rel
        xy = foot + np.array([c * r[0] - sn * r[1], sn * r[0] + c * r[1]])
        s.place_ball(float(xy[0]), float(xy[1]))
        mujoco.mj_forward(s.model, s.data)
        info["ball"], self.ball0 = xy.copy(), xy.copy()
        self._probe = self._ball_probe

    def _skill(self):
        s, task = self.s, self.task
        if task == "turn_fast":
            for yaw in ev._turn_frames(round(ev.SECONDS[task] / DT), DT):
                s.step([0.0, 0.0, float(yaw)])
        elif task in TIMED:
            for _ in range(round(ev.SECONDS[task] / DT)):
                s.step(np.zeros(3))
        elif self.baseline and task == "deep_squat":
            n = round(self.period / DT)
            for k in range(n):
                c = np.zeros(13)
                c[9] = bl.CROUCH_Z * bl.squat_blend(np.array(k / n))
                s.step(c)
        else:
            while not s.skill_done:
                s.step(np.zeros(3))

    def _arrays(self, info: dict) -> dict:
        """The skill part as training.evaluate.rollout gives it, for 1 env. Frames that a lost
        trial did not reach are zero and not ok."""
        got = len(self.rec.get("ok", []))
        if self.from_walk:
            total = (round(ev.SECONDS[self.task] / DT) if self.kick
                     else info["skill_start"] + round(self.period / DT))
        else:
            total = round((ev.SECONDS[self.task] if self.task in TIMED else self.period) / DT)
        total = max(total, got)
        shapes = dict(xy=(2,), feet_z=(2,), feet_c=(2,), ball_p=(3,), ball_v=(3,), kick_dir=(2,))
        R = {}
        for k in ("ok", "tilt", "roll", "pitch", "trunk_z", "xy", "yaw_b", "tip_z", "feet_z",
                  "feet_c", "head_c", "belly", "phase", "cmd_yaw", "ball_p", "ball_v", "kick_dir"):
            dtype = bool if k in ("ok", "feet_c", "head_c", "belly") else float
            a = np.zeros((total, 1, *shapes.get(k, ())), dtype=dtype)
            if got:
                a[:got, 0] = np.stack(self.rec[k])
            R[k] = a
        R.update(period=self.period, dt=DT, from_bank=np.array([info["mid_stride"]]),
                 skill_start=np.array([info["skill_start"]]),
                 start_x=np.array([info["start"][0]]), start_y=np.array([info["start"][1]]),
                 ball_x=np.array([info["ball"][0]]), ball_y=np.array([info["ball"][1]]))
        return R

    def _record(self, draw: dict, info: dict) -> tuple[dict, dict]:
        R = self._arrays(info)
        values = ev.TRIALS[self.task](R, 0, DT)
        values["skill_end_tilt_deg"] = info["skill_end_tilt_deg"]
        values["skill_end_trunk_height_m"] = info["skill_end_trunk_height_m"]
        t = dict(draw, load_g=None, start_sha1=info["start_sha1"], lost=self.lost,
                 fall_part=self.fall_part, changes=self.changes, change_state=info["change_state"],
                 values=values)
        if self.baseline:
            t["settled"] = info["settled"]
        if self.kick:
            t["ball"] = dict(placed_xy=[float(v) for v in info["ball"]],
                             first_contact=self.first_contact,
                             moved_before_contact_m=float(self.ball_moved))
        marks.judge_trial(self.task, t)
        for name, c in self.changes.items():
            t["checks"][f"change_{name}"] = c["result"] == "ok"
            if c["result"] == "timeout":
                t["failures"].append(f"change {name.replace('_', ' ')}: timeout")
        t["passed"] = not t["failures"]
        return t, R


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_line() -> str:
    """The command that repeats this run. sys.executable, not orig_argv[0]: in a macOS venv the
    latter is the base interpreter, which does not have the venv's packages."""
    env = [f"{k}={shlex.quote(os.environ[k])}" for k in ("MICRODUCK_ROOT", "MICRODUCK_RL_ROOT")
           if k in os.environ]
    return " ".join([*env, shlex.join([sys.executable, *sys.orig_argv[1:]])])


def run(task: str, dynamics: str, seeds: list[int], per_seed_n: int, onnx=None,
        baseline_report: dict | None = None, baseline: bool = False, walker: str = "walk",
        final: bool = False) -> dict:
    check_seeds(seeds, final)
    runner = Runner(task, dynamics, onnx=onnx, baseline=baseline, walker=walker)
    trials, runs = [], {}
    for seed in seeds:
        for draw in draw_trials(seed, per_seed_n):
            t, R = runner.trial(draw)
            trials.append(t)
            if task == "turn_fast":
                runs.setdefault(seed, []).append(R)
    aggregate, per_seed = {}, {}
    if task == "turn_fast":
        def join(rs):
            return {k: np.concatenate([r[k] for r in rs], axis=1) for k in ("ok", "yaw_b", "xy", "cmd_yaw")}

        per_seed = {str(s): {"task": ev.turn_metrics(join(r), DT)} for s, r in runs.items()}
        aggregate = {"task": ev.turn_metrics(join([x for r in runs.values() for x in r]), DT)}

    base_trials = None
    if baseline_report is not None:
        base_trials = baseline_report["trials"]
        keys = lambda ts: [(t["seed"], t["env"], t["start_sha1"]) for t in ts]
        if keys(base_trials) != keys(trials):
            raise SystemExit("error: the baseline did not use the same trials and start states")
    acc = marks.acceptance(task, trials, aggregate, per_seed, base_trials)

    s = runner.s
    path = Path(s._lookup(runner.key)["path"]) if not baseline else pol.resolve(s._lookup(runner.key))
    walk_path = pol.resolve(s._lookup(walker))
    prov = s.provenance()
    prov.pop("params")
    n = len(trials)
    report = dict(
        task=task, kind="baseline" if baseline else "policy", dynamics=dynamics,
        command=command_line(),
        onnx=str(path), onnx_sha256=_sha(path),
        walker=dict(key=walker, path=str(walk_path), sha256=_sha(walk_path)),
        seeds=seeds, trials_per_seed=per_seed_n, final_seeds=tuple(seeds) == ev.FINAL_SEEDS,
        passes=acc["passes"], total=n, wilson95=list(wilson_ci(acc["passes"], n)), lost=acc["lost"],
        accepted=acc["pass"],
        failed_limits=failed_limits(trials, acc),
        changes={name: {r: sum(t["changes"][name]["result"] == r for t in trials)
                        for r in ("ok", "timeout", "not reached")}
                 for name in ("walk_to_skill", "skill_to_walk")},
        fall_parts={p: sum(t["fall_part"] == p for t in trials)
                    for p in sorted({t["fall_part"] for t in trials if t["fall_part"]})},
        settings=dict(command_range=CMD_RANGE, walk_steps=WALK_STEPS,
                      stride_wait_steps=STRIDE_WAIT_STEPS, ball_noise_m=BALL_NOISE_M,
                      walk_after_s=WALK_AFTER_STEPS * DT, sensor_noise=False,
                      mouth_payload=False),
        code_sha256={p: _sha(NAV / p) for p in ("nav/sim.py", "tools/nav_accept.py",
                                                "training/evaluate.py", "training/marks.py")},
        sim=prov, limits=marks.limits(task), acceptance=acc,
    )
    if task == "kick_from_walk":
        report["ball_check"] = ball_check(trials)
    if baseline_report is not None:
        report["baseline_onnx_sha256"] = baseline_report["onnx_sha256"]
    report["trials"] = trials
    return ev._clean(report)


def failed_limits(trials, acc) -> dict:
    """Trials that fail each per-trial limit, and the mean limits that fail."""
    per_trial = {}
    for t in trials:
        for name, ok in t["checks"].items():
            if not ok:
                per_trial[name] = per_trial.get(name, 0) + 1
    return dict(per_trial=per_trial,
                mean=[k for k, v in acc["mean_limits"].items() if not v["passed"]])


def ball_check(trials) -> dict:
    moved = [t["ball"]["moved_before_contact_m"] for t in trials]
    first = [t["ball"]["first_contact"] for t in trials if t["ball"]["first_contact"]]
    bodies = {}
    for c in first:
        bodies[c["body"]] = bodies.get(c["body"], 0) + 1
    times = [c["time_s"] for c in first]
    return dict(max_moved_before_contact_m=max(moved),
                trials_moved_before_contact=sum(m > BALL_STILL_M for m in moved),
                trials_without_contact=len(trials) - len(first), first_contact_body=bodies,
                first_contact_time_s=dict(min=min(times), median=float(np.median(times)),
                                          max=max(times)) if times else None)


def version_of(onnx) -> str:
    return Path(onnx).resolve().parent.name.split("_model")[0]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Acceptance of a skill policy in nav.sim.")
    p.add_argument("task", choices=TASKS)
    p.add_argument("onnx", type=Path)
    p.add_argument("--dynamics", choices=("training", "infer", "both"), default="both")
    p.add_argument("--seeds", default="1000-1009")
    p.add_argument("--trials-per-seed", type=int, default=16)
    p.add_argument("--walker", default="walk", help="lock key of the 61/14 walker")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--suffix", default="", help="added to the report names")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--final", action="store_true", help="permit seeds 4000-4009")
    args = p.parse_args(argv)
    seeds = ev.parse_seeds(args.seeds)
    check_seeds(seeds, args.final)

    modes = ("training", "infer") if args.dynamics == "both" else (args.dynamics,)
    with_base = args.task in BASELINES and not args.no_baseline
    names = {m: (args.out_dir / f"{args.task}_{version_of(args.onnx)}_{m}{args.suffix}.json",
                 args.out_dir / f"base_{args.task}_{m}{args.suffix}.json") for m in modes}
    existing = [str(q) for pair in names.values() for q in pair[: 2 if with_base else 1] if q.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"error: {', '.join(existing)} exists. Use --overwrite to replace it.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(walker=args.walker, final=args.final)
    for mode, (out, base_out) in names.items():
        base = None
        if with_base:
            base = run(args.task, mode, seeds, args.trials_per_seed, baseline=True, **common)
            write_report(base_out, base)
        report = run(args.task, mode, seeds, args.trials_per_seed, onnx=args.onnx.resolve(),
                     baseline_report=base, **common)
        write_report(out, report)


def write_report(out: Path, report: dict) -> None:
    out.write_text(json.dumps(report, indent=1) + "\n")
    lo, hi = report["wilson95"]
    print(f"{report['task']} {report['kind']} {report['dynamics']}: passes {report['passes']}/"
          f"{report['total']} (Wilson {lo:.1%}-{hi:.1%}), lost {report['lost']}, accepted "
          f"{report['accepted']}, failed {report['failed_limits']}, changes {report['changes']}"
          f"{', ball ' + json.dumps(report['ball_check']) if 'ball_check' in report else ''}")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
