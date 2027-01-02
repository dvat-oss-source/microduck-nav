"""CPU loaded-carry acceptance for a mouth-v1 carry_walk policy in nav.sim.

    python -m tools.carry_nav_accept CANDIDATE --walker PATH [--seeds 1000-1009]
        [--trials-per-load 16] [--out-dir DIR] [--final]

Each seed/load pair is run once with the candidate and once with the walker, directly from
the same deterministic reset. Both runs receive the same mouth payload and command; no policy
handoff is involved. Reports are split by dynamics mode and by candidate/baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from nav import policies as pol
from nav import sim as simmod
from training import evaluate as ev
from training import marks
from tools.nav_accept import check_seeds, command_line, draw_trials

NAV = Path(__file__).resolve().parents[1]
DT = simmod.CONTROL_DT
SECONDS = ev.SECONDS["carry_walk"]
LOADS_KG = ev.PAYLOADS
WALKER_COMMAND = ev.CARRY_CMD


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_payload(sim: simmod.Sim, mass_kg: float) -> None:
    """Apply the training.tasks.carry wrench at mouth_tip to bottom_head_shell.

    Like the mjlab reward term, this is called after a control step and prepares the external
    wrench for the next physics step. MuJoCo's xfrc_applied wrench is expressed in world axes
    and applied at the body COM, so the site-to-COM moment arm supplies the matching torque.
    """
    m, d = sim.model, sim.data
    site = m.site("mouth_tip").id
    body = m.body("bottom_head_shell").id
    force = np.array([0.0, 0.0, -9.81 * float(mass_kg)], dtype=np.float64)
    arm = d.site_xpos[site] - d.xipos[body]
    d.xfrc_applied[body, :3] = force
    d.xfrc_applied[body, 3:] = np.cross(arm, force)


def _trial(sim: simmod.Sim, key: str, draw: dict, mass_kg: float) -> dict:
    extra = dict(policy=key, vin=draw["vin"], vin_drop_gain=draw["vin_drop_gain"])
    sim.reset(draw["sim_seed"], start_pose=(0.0, 0.0, 0.0), extra=extra)
    start_sha = hashlib.sha1(np.round(sim.data.qpos, 5).tobytes()).hexdigest()[:16]
    frames = max(1, int(round(SECONDS / DT)))
    ok = np.zeros((frames, 1), dtype=bool)
    vxy = np.zeros((frames, 1, 2), dtype=np.float64)
    tip = np.zeros((frames, 1, 3), dtype=np.float64)
    lost = None
    tip_id = sim.model.site("mouth_tip").id

    command = np.zeros(13, dtype=np.float32)
    command[:3] = WALKER_COMMAND
    command[4] = ev.CARRY_HEAD_PITCH
    for k in range(frames):
        gt, _ = sim.step(command)
        # nav.sim GroundTruth.lin_vel_body is R.T @ world freejoint velocity, the same
        # root_link_lin_vel_b frame recorded as vxy_b by training.evaluate.rollout.
        finite = bool(np.isfinite(sim.data.qpos).all() and np.isfinite(sim.data.qvel).all())
        if not finite or not np.isfinite(sim.data.site_xpos[tip_id]).all():
            lost = f"non-finite state at {(k + 1) * DT:.2f} s"
            break
        root_q = gt.quat / np.linalg.norm(gt.quat)
        gravity = sim._quat_rotate_inverse(root_q, np.array([0.0, 0.0, -1.0]))
        if gt.fallen or gravity[2] > ev.FALL_GRAVITY_Z:
            lost = f"fall at {(k + 1) * DT:.2f} s"
            break
        vxy[k, 0] = gt.lin_vel_body[:2]
        tip[k, 0] = sim._quat_rotate_inverse(root_q, sim.data.site_xpos[tip_id] - gt.pos3)
        ok[k, 0] = True
        apply_payload(sim, mass_kg)

    R = {"ok": ok, "vxy_b": vxy, "tip_trunk": tip}
    values = ev.carry_trial(R, 0, DT)
    load_g = float(mass_kg * 1000)
    trial = dict(draw, load_g=load_g, start_sha1=start_sha, lost=lost,
                 values=values)
    return marks.judge_trial("carry_walk", trial)


def _sim_for(policy: str, dynamics: str, walker: str) -> tuple[simmod.Sim, str]:
    sim = simmod.Sim("flat", walker, dynamics=dynamics, record=False, robot="walk")
    key = sim.load_policy(policy, name=str(Path(policy).resolve()))
    # Force creation / validation of the candidate session before any trials.
    _, entry = sim._session(key)
    if entry.get("task") != "carry_walk":
        raise SystemExit(f"error: {policy} is a policy of {entry.get('task')!r}, not 'carry_walk'")
    return sim, key


def _walker_sim(dynamics: str, walker: str) -> tuple[simmod.Sim, str]:
    sim = simmod.Sim("flat", walker, dynamics=dynamics, record=False, robot="walk")
    _, entry = sim._session(walker)
    if entry.get("task") != "carry_walk":
        raise SystemExit("Use the carry_walk export of the original walker")
    return sim, walker


def run(dynamics: str, candidate: str, walker: str, seeds: list[int], n: int,
        final: bool) -> tuple[dict, dict]:
    check_seeds(seeds, final)
    policy_sim, policy_key = _sim_for(candidate, dynamics, walker)
    base_sim, base_key = _walker_sim(dynamics, walker)
    policy_trials, base_trials = [], []
    for seed in seeds:
        for draw in draw_trials(seed, n * len(LOADS_KG)):
            mass = LOADS_KG[draw["env"] % len(LOADS_KG)]
            p = _trial(policy_sim, policy_key, draw, mass)
            b = _trial(base_sim, base_key, draw, mass)
            policy_trials.append(p)
            base_trials.append(b)

    starts = lambda ts: [(t["seed"], t["env"], t["load_g"], t["start_sha1"]) for t in ts]
    if starts(policy_trials) != starts(base_trials):
        raise SystemExit("error: candidate and walker did not use the same reset states and loads")

    def report(kind: str, trials: list[dict], base: list[dict] | None) -> dict:
        acc = marks.acceptance("carry_walk", trials, {}, {}, base)
        walk_file = Path(pol.resolve(base_sim._lookup(base_key)))
        file = Path(candidate) if kind == "policy" else walk_file
        return ev._clean(dict(
            task="carry_walk", kind=kind, dynamics=dynamics, command=command_line(),
            onnx=str(file), onnx_sha256=sha256(file),
            walker=dict(key=walker, path=str(walk_file), sha256=sha256(walk_file)),
            seeds=seeds, trials_per_load=n, final_seeds=tuple(seeds) == ev.FINAL_SEEDS,
            seconds=SECONDS, step_dt=DT, control_hz=1.0 / DT,
            twist=list(WALKER_COMMAND), head_pitch_rad=ev.CARRY_HEAD_PITCH, payload_loads_g=[float(x * 1000) for x in LOADS_KG],
            passes=acc["passes"], total=acc["trials"], lost=acc["lost"], accepted=acc["pass"],
            limits=marks.limits("carry_walk"), acceptance=acc, trials=trials,
            baseline_onnx_sha256=None if base is None else sha256(walk_file),
            code_sha256={p: sha256(NAV / p) for p in
                         ("nav/sim.py", "tools/carry_nav_accept.py", "training/evaluate.py",
                          "training/marks.py", "training/tasks.py")},
            sim=dict(policy=policy_sim.provenance() if kind == "policy" else base_sim.provenance(),
                     baseline=base_sim.provenance() if kind == "policy" else None),
        ))

    return report("policy", policy_trials, base_trials), report("baseline", base_trials, None)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Loaded carry acceptance in CPU nav.sim.")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--walker", type=Path, required=True, help="original 65/15 walker export used by training.baselines")
    parser.add_argument("--seeds", default="1000-1009")
    parser.add_argument("--trials-per-load", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=NAV / "reports" / "eval" / "carry_nav")
    parser.add_argument("--final", action="store_true", help="permit seeds 4000-4009")
    args = parser.parse_args(argv)
    if args.trials_per_load < 1:
        parser.error("--trials-per-load must be positive")
    seeds = ev.parse_seeds(str(args.seeds))
    check_seeds(seeds, args.final)
    candidate = str(args.candidate.resolve())
    walker = str(args.walker.resolve())
    modes = ("training", "infer")
    stem = Path(candidate).stem
    outs = {mode: (args.out_dir / f"carry_walk_{stem}_{mode}.json",
                   args.out_dir / f"base_carry_walk_{mode}.json") for mode in modes}
    existing = [str(path) for pair in outs.values() for path in pair if path.exists()]
    if existing:
        raise SystemExit(f"error: {', '.join(existing)} exists; refusing to overwrite reports")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode, (policy_out, baseline_out) in outs.items():
        policy, baseline = run(mode, candidate, walker, seeds, args.trials_per_load, args.final)
        write_report(policy_out, policy)
        write_report(baseline_out, baseline)


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n")
    acc = report["acceptance"]
    print(f"{report['kind']} {report['dynamics']}: passes {acc['passes']}/{acc['trials']}, "
          f"lost {acc['lost']}, accepted {acc['pass']}; wrote {path}")


if __name__ == "__main__":
    main()
