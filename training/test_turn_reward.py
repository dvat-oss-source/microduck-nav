"""CPU checks for the turn_fast net-yaw rewards (filtered, reset-aware, exploit-resistant).

Run from the nav root with the simulator venv active:
    python -m training.test_turn_reward
"""

import math
import os
import types
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp.rewards import track_angular_velocity as mjlab_track

from . import tasks as T

os.environ.setdefault(
    "DUCK_BANK", str(Path(__file__).resolve().parent / "banks" / "walk.npz")
)
DT = 0.02
STEPS = 500  # 10 s
SKIP = 100  # first 2 s ignored (filter warm-up)
PERIOD = 25  # steps: 0.5 s sawtooth period
COMMANDS = (1.57, -1.57, 2.5, -2.5)


def fake_env(n=1):
    data = types.SimpleNamespace(
        root_link_ang_vel_w=torch.zeros(n, 3),
        root_link_ang_vel_b=torch.zeros(n, 3),
        root_link_lin_vel_w=torch.zeros(n, 3),
    )
    cmd = torch.zeros(n, 3)
    env = types.SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=DT,
        scene={"robot": types.SimpleNamespace(data=data)},
        command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
    )
    return env, data, cmd


def yaw_series(kind, c):
    k = torch.arange(STEPS)
    if kind == "A":  # constant yaw rate equal to the command
        y = torch.full((STEPS,), c)
    elif kind == "B":  # 0.4 s at the command, 0.1 s at -4x (net zero)
        y = torch.where(k % PERIOD < 20, torch.tensor(c), torch.tensor(-4.0 * c))
    elif kind == "C":  # no yaw at all
        y = torch.zeros(STEPS)
    elif kind == "D":  # honest stepping gait: command plus 3 Hz sine, 1 rad/s
        t = k.double() * DT
        y = c + torch.sin(2 * math.pi * 3.0 * t).float()
    else:
        raise ValueError(kind)
    return y.float()


def old_pivot(env):
    # Instantaneous pivot reward as it was before this change (reference only).
    d = env.scene["robot"].data
    target = env.command_manager.get_command("twist")[:, 2]
    err = d.root_link_ang_vel_w[:, 2] - target
    drift = d.root_link_lin_vel_w[:, :2].square().sum(1)
    return torch.exp(-err.square() / 0.25 - drift / 0.0036)


def run_signal(kind, c):
    env, data, cmd = fake_env()
    cmd[:, 2] = c
    track = T.net_yaw_track(cfg=None, env=env)
    pivot = T.net_pivot(cfg=None, env=env)
    progress = T.net_yaw_progress(cfg=None, env=env)
    new, old = [], []
    for k, w in enumerate(yaw_series(kind, c)):
        data.root_link_ang_vel_w[:, 2] = w
        data.root_link_ang_vel_b[:, 2] = w
        s = 2.0 * track(env) + 4.0 * pivot(env) + 2.0 * progress(env)
        o = 4.0 * old_pivot(env) + 2.0 * mjlab_track(env, std=math.sqrt(0.5), command_name="twist")
        if k >= SKIP:
            new.append(s.item())
            old.append(o.item())
    return sum(new) / len(new), sum(old) / len(old)


def check_terms():
    for c in COMMANDS:
        val = {kind: run_signal(kind, c) for kind in "ABCD"}
        A, B, C, D = (val[k][0] for k in "ABCD")
        print(
            f"cmd {c:+.2f} rad/s  A(constant)={A:.3f}  B(sawtooth)={B:.3f}  "
            f"C(zero)={C:.3f}  D(stepping)={D:.3f}  "
            f"old instantaneous B={val['B'][1]:.3f}",
            flush=True,
        )
        assert A > 7.5, (c, A)
        assert D > 6.0, (c, D)
        assert B < 0.25 * A, (c, B, A)
        assert C < 0.25 * A, (c, C, A)
    print("PASS net-yaw terms: A > 7.5, D > 6.0, B and C < 25% of A for all commands", flush=True)


def check_reset():
    env, data, cmd = fake_env(n=4)
    cmd[:, 2] = 1.57
    data.root_link_ang_vel_w[:, 2] = 0.0
    terms = [
        T.net_yaw_track(cfg=None, env=env),
        T.net_pivot(cfg=None, env=env),
        T.net_yaw_progress(cfg=None, env=env),
    ]
    for term in terms:
        for _ in range(50):
            term(env)
        held = (term.err_f, term.signed_f, term.vxy_f)
        before = [x.clone() for x in held]
        assert before[0].abs().sum() > 0, "filter did not move before reset"
        term.reset(env_ids=torch.tensor([0, 2]))
        for x, b in zip((term.err_f, term.signed_f, term.vxy_f), before):
            assert (x[[0, 2]] == 0).all(), "reset did not clear the selected envs"
            assert torch.equal(x[[1, 3]], b[[1, 3]]), "reset touched other envs"
        for old_t, b in zip(held, before):
            assert torch.equal(old_t, b), "reset edited a tensor held elsewhere in place"
        term.reset(env_ids=slice(1, 2))
        assert term.err_f[1] == 0 and term.err_f[3] != 0, "slice reset wrong"
        term.reset(env_ids=None)
        assert (term.err_f == 0).all() and (term.signed_f == 0).all() and (term.vxy_f == 0).all()
    print("PASS reset clears only the selected envs (tensor, slice and None), no in-place edits", flush=True)


def make_env(skill):
    cfg, _ = T.build(skill)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    return env


def check_turn_env():
    env = make_env("turn_fast")
    try:
        names = env.reward_manager.active_terms
        for name in ("track_angular_velocity", "pivot", "net_yaw_progress"):
            assert name in names, (name, names)
        assert isinstance(env.reward_manager.get_term_cfg("track_angular_velocity").func, T.net_yaw_track)
        assert isinstance(env.reward_manager.get_term_cfg("pivot").func, T.net_pivot)
        assert isinstance(env.reward_manager.get_term_cfg("net_yaw_progress").func, T.net_yaw_progress)
        for _ in range(50):
            obs, r, *_ = env.step(torch.zeros(4, 15))
            assert torch.isfinite(r).all() and torch.isfinite(obs["actor"]).all()
            for i in range(4):
                for name, vals in env.reward_manager.get_active_iterable_terms(i):
                    assert all(math.isfinite(v) for v in vals), (name, vals)
        print("PASS turn_fast env: 50 zero-action steps, 4 envs, all rewards finite", flush=True)
    finally:
        env.close()


def check_carry_cfg():
    cfg, _ = T.build("carry_walk")
    base_cfg = T.base.make_microduck_velocity_env_cfg(play=False)
    func = cfg.rewards["track_angular_velocity"].func
    assert func is base_cfg.rewards["track_angular_velocity"].func, func
    assert func is mjlab_track, func
    assert "net_yaw_progress" not in cfg.rewards
    print("PASS carry_walk keeps the original mjlab track_angular_velocity", flush=True)


def main():
    failures = []
    for check in (check_terms, check_reset, check_turn_env, check_carry_cfg):
        try:
            check()
        except AssertionError as exc:
            failures.append(check.__name__)
            print(f"FAIL {check.__name__}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"TURN REWARD CHECKS FAILED: {failures}")
    print("ALL TURN REWARD CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
