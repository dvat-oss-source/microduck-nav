"""Baselines for the pass marks: same rollout, seeds, start states, loads and metric code as
training.evaluate. Only the actions differ.

    python -m training.baselines NAME [--seeds 1000-1009] [--envs N] [--out F] [--overwrite]

carry_walk      the original walker (walking model_9999), exported first with
                python -m training.verify_export carry_walk build/kaggle/ckpts/carry_walk__walkinit__model_9999.pt \\
                    --out training/runs/exports/carry_walk/walkinit_model_9999
deep_squat      velstand with body command z = -0.02 m (the crouch heuristic)
kick_from_walk  walk at zero command until settled, then the stock right kick, then walk
pick_from_walk  walk at zero command until settled, then pick_user_20k, then walk
bow_deep_c05, bow_deep_c09   the earlier bow_deep exports

"Settled" is the hand-off rule of nav/sim.py (tilt < 5 deg and every servo slower than
0.25 rad/s for 5 steps). If it is not met in HANDOFF_TIMEOUT_S, the skill starts anyway and the
trial is marked settled=false: nav.sim would give up there, which would count against the baseline.

Ball (kick): it is out of the way while the robot stops. When the kick starts it is placed for
the kicking foot where the robot is then: the same offset from the right foot, in the robot's
heading frame, that it had at the reset (noise included). The target direction stays the heading
at the reset, as for the skill, so a heading change during the stop counts against the baseline.

The walking and legacy skill policies have no mouth. The mouth is held closed (the idle command),
as the robot daemon does for them.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp

from nav import policies
from nav.sim import (CONTROL_DT, HANDOFF_JVEL_RAD_S, HANDOFF_SETTLE_STEPS, HANDOFF_TILT_RAD,
                     HANDOFF_TIMEOUT_S)

from . import evaluate as ev
from .handoff import teacher

OBS = {name: slice(*span) for name, span in layout.OBS.items()}
CROUCH_Z = -0.02  # m, nav.actions.behaviors.Crouch
CARRY_WALKER = ev.NAV / "training/runs/exports/carry_walk/walkinit_model_9999/carry_walk.onnx"
BOW = ev.NAV / "training/runs/exports/bow_deep"


def locked(key: str) -> tuple[Path, dict]:
    """A policy from the lock file, md5-checked."""
    entry = policies.verified_entry(key)
    return policies.resolve(entry), entry


class Legacy:
    """A 61 -> 14 policy (or any layout handoff.teacher takes) on the 65-value observation."""

    input, output = "obs", "actions"

    def __init__(self, path: Path):
        self.act = teacher(path)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        a = self.act(torch.from_numpy(x)).numpy()
        a[:, layout.MOUTH] = ev.MOUTH_IDLE
        return a


class Walker(ev.Driver):
    """The original walker on the carry task: an export, run as it is except for the mouth."""

    def __call__(self, env, k, x):
        a = self.policy(x)
        a[:, layout.MOUTH] = ev.MOUTH_IDLE
        return a


def squat_blend(phase: np.ndarray) -> np.ndarray:
    """The same 0 -> 1 -> 0 profile as the deep_squat target in tasks.gesture."""
    b = np.clip(np.minimum(phase, 1 - phase) / 0.33, 0, 1)
    return b * b * (3 - 2 * b)


class Crouch(ev.Driver):
    def __init__(self):
        self.path = locked("velstand")[0]
        self.policy = Legacy(self.path)

    def __call__(self, env, k, x):
        x = x.copy()
        cos, sin = x[:, OBS["twist"]][:, 0], x[:, OBS["twist"]][:, 1]
        phase = (np.arctan2(sin, cos) / (2 * math.pi)) % 1.0
        for name in ("twist", "head_pose", "body_pose"):
            x[:, OBS[name]] = 0.0
        x[:, OBS["body_pose"].start + 2] = CROUCH_Z * squat_blend(phase)
        return self.policy(x)


class StopThen(ev.Driver):
    """Walk at zero command until settled, run the skill once, then walk again."""

    def __init__(self, task: str, skill: str):
        path, entry = locked(skill)
        self.task, self.path, self.policy = task, path, Legacy(path)
        self.walk_path = locked("walk")[0]
        self.walk = Legacy(self.walk_path)
        self.entry = entry

    def files(self):
        return {"policy": self.path, "walker": self.walk_path}

    def begin(self, env, ball_xy):
        super().begin(env, ball_xy)
        n = env.num_envs
        self.start = np.full(n, -1)
        self.calm = np.zeros(n, dtype=int)
        self.notes = [dict(skill_start_s=None, settled=None) for _ in range(n)]
        self.rel = None

    def _settled(self, env) -> np.ndarray:
        d = env.scene["robot"].data
        tilt = torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1, 1))
        speed = mdp._servo_joint_vel(env, env.scene["robot"])[:, list(layout.NON_MOUTH)]
        return ((tilt < HANDOFF_TILT_RAD) & (speed.abs().amax(1) < HANDOFF_JVEL_RAD_S)).numpy()

    def _foot_and_heading(self, env):
        robot = env.scene["robot"]
        foot = ev._sites(env, ["right_foot"])[0]
        xy = (robot.data.site_pos_w[:, foot] - env.scene.env_origins)[:, :2].numpy().copy()
        w, qx, qy, qz = robot.data.root_link_quat_w.numpy().T
        yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return xy, yaw.copy()

    def _write_ball(self, env, ids, xy):
        ball = env.scene["ball"]
        pose = torch.zeros(len(ids), 7)
        pose[:, :3] = env.scene.env_origins[ids]
        pose[:, :2] += torch.from_numpy(np.asarray(xy, dtype=np.float32))
        pose[:, 2] += 0.035
        pose[:, 3] = 1
        ids = torch.from_numpy(ids)
        ball.write_root_link_pose_to_sim(pose, ids)
        ball.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6), ids)

    @staticmethod
    def _rotate(v, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)

    def __call__(self, env, k, x):
        kick = self.task == "kick_from_walk"
        if k == 0 and kick:  # remember where the ball is relative to the foot and heading
            foot, self.yaw0 = self._foot_and_heading(env)
            self.rel = self._rotate(self.ball_start - foot, -self.yaw0)
        waiting = self.start < 0
        self.calm = np.where(self._settled(env), self.calm + 1, 0)
        settled = self.calm >= HANDOFF_SETTLE_STEPS
        new = np.flatnonzero(waiting & (settled | (k * CONTROL_DT >= HANDOFF_TIMEOUT_S - 1e-9)))
        self.start[new] = k
        self.skill_start[new] = k
        for i in new:
            self.notes[i].update(skill_start_s=float(k * CONTROL_DT), settled=bool(settled[i]))
        if kick:
            if new.size:
                foot, yaw = self._foot_and_heading(env)
                xy = foot[new] + self._rotate(self.rel[new], yaw[new])
                self._write_ball(env, new, xy)
                self.ball_start[new] = xy
                for i in new:
                    turn = (yaw[i] - self.yaw0[i] + math.pi) % (2 * math.pi) - math.pi
                    self.notes[i]["heading_drift_deg"] = float(math.degrees(turn))
            parked = np.flatnonzero(self.start < 0)
            if parked.size:
                self._write_ball(env, parked, np.full((parked.size, 2), 3.0))

        started = self.start >= 0
        since = np.where(started, k - self.start, 0)
        x = x.copy()
        for name in ("head_pose", "body_pose"):
            x[:, OBS[name]] = 0.0
        walk_x = x.copy()
        walk_x[:, OBS["twist"]] = 0.0
        if kick:
            active = started & (since * CONTROL_DT < float(self.entry["duration_s"]))
            skill_x = walk_x  # the kick has no command
        else:
            period = float(self.entry["period_s"])
            phase = np.where(started, (since * CONTROL_DT / period) % 1.0, 0.0)
            active = started & ((since + 1) * CONTROL_DT / period
                                <= float(self.entry["end_phase"]) + 1e-9)
            # The task adds the mouth load from its phase command: give it the baseline's phase.
            term = env.command_manager.get_term("twist")
            angle = torch.from_numpy(2 * math.pi * phase.astype(np.float32))
            term._gp_phase[:] = angle / (2 * math.pi)
            term.vel_command_b[:, 0], term.vel_command_b[:, 1] = angle.cos(), angle.sin()
            skill_x = walk_x.copy()
            skill_x[:, OBS["twist"].start] = np.cos(2 * math.pi * phase)
            skill_x[:, OBS["twist"].start + 1] = np.sin(2 * math.pi * phase)
        return np.where(active[:, None], self.policy(skill_x), self.walk(walk_x))


def _carry_walker():
    if not CARRY_WALKER.is_file():
        raise SystemExit(f"error: {CARRY_WALKER} is missing. Export the walker first:\n"
                         "  python -m training.verify_export carry_walk "
                         "build/kaggle/ckpts/carry_walk__walkinit__model_9999.pt "
                         f"--out {CARRY_WALKER.parent}")
    return Walker(CARRY_WALKER)


BASELINES = {  # name -> (task, driver)
    "carry_walk": ("carry_walk", _carry_walker),
    "deep_squat": ("deep_squat", Crouch),
    "kick_from_walk": ("kick_from_walk", lambda: StopThen("kick_from_walk", "kick_right")),
    "pick_from_walk": ("pick_from_walk", lambda: StopThen("pick_from_walk", "pick_user_20k")),
    "bow_deep_c05": ("bow_deep", lambda: ev.Driver(BOW / "c05_model_999/bow_deep.onnx")),
    "bow_deep_c09": ("bow_deep", lambda: ev.Driver(BOW / "c09_model_1998/bow_deep.onnx")),
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run a baseline through training.evaluate.")
    p.add_argument("name", choices=BASELINES)
    ev.run_args(p)
    args = p.parse_args(argv)
    os.environ.setdefault("DUCK_BANK", str(ev.DEFAULT_BANK))
    task, driver = BASELINES[args.name]
    out = args.out or ev.NAV / "reports" / "eval" / "baselines" / f"{args.name}.json"
    ev.report_paths(out, args.overwrite)  # fail before any work
    report = ev.evaluate(task, driver(), ev.parse_seeds(args.seeds),
                         args.envs or ev.default_envs(task),
                         args.seconds or ev.SECONDS[task], out, start=args.start,
                         overwrite=args.overwrite)
    report = dict(baseline=args.name, **report)
    ev.write_report(out, report)


if __name__ == "__main__":
    main()
