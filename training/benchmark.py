"""Inference-only checks of the three existing policies on flat ground."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from nav import policies, skills
from nav.actions.executor import Executor
from nav.actions.skills import roulade
from tools.pick_check import trial, summarize


def roller(n):
    from .handoff import teacher
    from mjlab_microduck.tasks import make_microduck_velocity_rollers_env_cfg
    from mjlab.envs import ManagerBasedRlEnv

    model = policies.microduck_root() / policies.AF / "velocity_rollers.onnx"
    act = teacher(model)
    cfg = make_microduck_velocity_rollers_env_cfg(play=True)
    cfg.scene.num_envs = n
    cfg.auto_reset = False
    # Upstream pose std omits the jaw on the roller robot. This score is unused in replay.
    cfg.rewards.pop("pose", None)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        d = env.scene["robot"].data
        failed = np.zeros(n, dtype=bool)
        distance = np.zeros(n)
        t = perf_counter()
        for _ in range(150):
            obs["actor"][:, 51:54] = obs["actor"].new_tensor([0.2, 0.0, 0.0])
            obs, _, done, timeout, _ = env.step(act(obs["actor"]))
            distance[~failed] = (
                d.root_link_lin_vel_b[:, 0].numpy()[~failed] * 0.02 + distance[~failed]
            )
            failed |= done.numpy() | timeout.numpy()
            if (done | timeout).any():
                obs, _ = env.reset(env_ids=(done | timeout).nonzero().flatten())
        return dict(
            n=n,
            md5=policies.md5_file(model),
            terminated=int(failed.sum()),
            forward_m=distance.tolist(),
            success=int(((distance >= 0.3) & ~failed).sum()),
            batch_wall_s=perf_counter() - t,
        )
    finally:
        env.close()


def benchmark(n):
    result = {}
    rolls = []
    for seed in range(n):
        ex = Executor.for_scene("flat", seed=seed, recover=False)
        t = perf_counter()
        run = ex.run(roulade("roulade_user"), max_time=8)
        elapsed = perf_counter() - t
        q = np.array(ex.sim.trace)[:, ex.sim.fj_qadr + 3 : ex.sim.fj_qadr + 7]
        inverted = bool((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2) < -0.8).any())
        rolls.append(
            dict(
                seed=seed,
                inverted=inverted,
                fallen=bool(ex.ctx.gt.fallen),
                success=bool(run.ok and inverted and not ex.ctx.gt.fallen),
                sim_s=run.t,
                wall_s=elapsed,
            )
        )
    result["roulade_user"] = rolls
    sim = skills.skill_sim("flat", "walk", ball=True)
    xy = skills.load_contracts()["pick"]["mouth_trunk_xy"]
    pick = {}
    for label, kwargs in [
        ("base", {}),
        ("payload", dict(payload=True)),
        ("ball", dict(ball_trunk=xy[:2])),
    ]:
        t = perf_counter()
        rows = [trial(sim, "pick_user_20k", s, **kwargs) for s in range(n)]
        pick[label] = dict(**summarize(rows), mean_wall_s=(perf_counter() - t) / n)
    result["pick_user_20k"] = pick
    result["velocity_rollers"] = roller(n)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    report = json.dumps(benchmark(args.trials), indent=2)
    if args.out:
        args.out.write_text(report + "\n")
    print(report)
