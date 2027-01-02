"""Walk test of the "walk" policy in Newton, against the same trials in nav.sim.

    $PY -m tools.newton_walk [--solver kamino] [--dt 0.005] [--out reports/newton/walk_kamino.json]

Run it with the training interpreter: it runs the nav.sim trials and the scoring itself and starts
the Newton venv (--newton-python) for the parallel worlds. Commands, margins and the pass rule are
the walk test of tools/distill_accept.py; the nav.sim trial with the same seed and number is the
reference. Start yaw, vin and voltage drop are drawn per trial as nav.sim does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

NAV = Path(__file__).resolve().parents[1]
NEWTON_PYTHON = Path(os.environ.get("DUCK", "/root/microduck")) / "newton/.venv/bin/python"
WALK_S, SKIP_S, CONTROL_DT = 8.0, 1.0, 0.02
FALL_GRAVITY_Z = -0.5            # training.evaluate.FALL_GRAVITY_Z
PASSES_REQUIRED = 152            # of 160


def parse_seeds(text: str, final: bool = False) -> list[int]:
    lo, _, hi = text.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    if not final and any(4000 <= s <= 4009 for s in seeds):
        raise ValueError("seeds 4000-4009 are reserved for the final run")
    return seeds


def record(trial: dict, lost, lin: list, yaw: list) -> dict:
    """The trial row of tools.distill_accept.walk_record."""
    return dict(seed=trial["seed"], env=trial["env"], command=list(trial["command"]), lost=lost,
                velocity_error_m_s=float(np.mean(lin)) if lin else None,
                yaw_error_rad_s=float(np.mean(yaw)) if yaw else None)


def newton_trials(trials: list[dict], solver: str, dt: float, options: dict,
                  contact_ke=None, contact_kd=None, seconds: float = WALK_S, device=None,
                  video: str | None = None) -> dict:
    """All trials at once, one world each. Runs in the Newton venv.
    video: MP4 path of world 0, rendered with Newton's ray-traced camera (no display needed)."""
    import newton
    import warp as wp

    from nav import newton_sim as ns

    wp.config.quiet = True
    n = len(trials)
    sim = ns.NewtonSim(n, solver, dt, options=options, contact_ke=contact_ke,
                       contact_kd=contact_kd, device=device)
    sim.reset(*(np.array([t[k] for t in trials]) for k in ("vin", "vin_drop_gain", "yaw")))
    cmd = np.array([t["command"] for t in trials], np.float32)
    lost = [None] * n
    lin, yaw = [[] for _ in range(n)], [[] for _ in range(n)]
    film = Film(sim, video) if video else None
    start = time.time()
    for k in range(round(seconds / CONTROL_DT)):
        sim.step(cmd)
        t = sim.trunk()
        if film and k % 2 == 0:
            film.frame(t["pos"][0])
        gravity_z = -np.cos(t["tilt"])
        for i in range(n):
            if lost[i] is None:
                if not t["finite"][i]:
                    lost[i] = f"non-finite state at {(k + 1) * CONTROL_DT:.2f} s"
                elif t["fallen"][i] or gravity_z[i] > FALL_GRAVITY_Z:
                    lost[i] = f"fall at {(k + 1) * CONTROL_DT:.2f} s"
                elif k >= round(SKIP_S / CONTROL_DT):
                    lin[i].append(np.linalg.norm(t["lin_vel_body"][i, :2] - cmd[i, :2]))
                    yaw[i].append(abs(t["ang_vel_body"][i, 2] - cmd[i, 2]))
        if not np.any([x is None for x in lost]):
            break
    if film:
        film.close()
    overflow = getattr(sim.solver, "constraint_overflow", None)     # Steel: dropped constraint rows
    return dict(trials=[record(trials[i], lost[i], lin[i], yaw[i]) for i in range(n)],
                constraint_overflow=bool(overflow.numpy().any()) if overflow is not None else None,
                gpu_peak_mb=(round(wp.get_mempool_used_mem_high(sim.model.device) / 2**20)
                             if sim.model.device.is_cuda else None),
                wall_s=round(time.time() - start, 1), newton=newton.__version__,
                warp=wp.config.version, device=str(sim.model.device))


class Film:
    """25 fps MP4 of world 0. The camera follows the trunk."""

    def __init__(self, sim, path: str, width: int = 640, height: int = 480):
        import warp as wp
        from newton.sensors import SensorCamera

        from nav import newton_sim as ns

        ns._borrow("imageio_ffmpeg")
        import imageio_ffmpeg

        self.sim, self.wp, m = sim, wp, sim.model
        self.camera = SensorCamera(m)
        self.camera.create_default_light()
        self.camera.assign_checkerboard_material(
            shape_indices=[i for i, label in enumerate(m.shape_label) if label.endswith("floor")])
        self.rays = SensorCamera.compute_camera_rays_pinhole(width, height, fov=0.6, device=m.device)
        self.image = self.camera.allocate_image_color(1, width, height)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio_ffmpeg.write_frames(path, (width, height), fps=25)
        self.writer.send(None)

    def frame(self, target) -> None:
        wp, m = self.wp, self.sim.model
        eye = target + np.array([0.35, -0.55, 0.22])
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = wp.quat_from_matrix(wp.matrix_from_cols(wp.vec3(*right), wp.vec3(*up), wp.vec3(*-forward)))
        view = wp.array([wp.transform(wp.vec3(*eye), rotation)], dtype=wp.transformf, device=m.device)
        m.bvh_refit_shapes(self.sim.state)
        self.camera.update(self.sim.state, view, self.rays, color_image=self.image)
        rgba = self.image.numpy()[0].view(np.uint8).reshape(*self.image.shape[1:], 4)
        self.writer.send(np.ascontiguousarray(rgba[:, :, :3]))

    def close(self) -> None:
        self.writer.close()


def run_worker(job: dict, python: str) -> dict:
    """newton_trials in the Newton venv."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.json", Path(tmp) / "out.json"
        src.write_text(json.dumps(job))
        subprocess.run([python, "-m", "tools.newton_walk", "--worker", str(src), str(dst)],
                       check=True, cwd=NAV)
        return json.loads(dst.read_text())


def navsim_trials(seeds: list[int], per_seed: int) -> tuple[list[dict], list[dict]]:
    """(starts, trial rows) of the same walk test in nav.sim."""
    from nav import sim as simmod
    from tools import distill_accept as da
    from tools import nav_accept as na

    s = simmod.Sim("flat", "walk", record=False)
    starts, rows = [], []
    for seed in seeds:
        for draw in na.draw_trials(seed, per_seed):
            s.reset(draw["sim_seed"], extra={k: draw[k] for k in ("vin", "vin_drop_gain")})
            trial = dict(seed=seed, env=draw["env"], vin=draw["vin"],
                         vin_drop_gain=draw["vin_drop_gain"], yaw=s.params["start_pose"][2],
                         command=da.WALK_COMMANDS[draw["env"] % len(da.WALK_COMMANDS)])
            cmd = np.array(trial["command"])
            lost, lin, yaw = None, [], []
            for k in range(round(WALK_S / CONTROL_DT)):
                gt, _ = s.step(cmd)
                g = s._quat_rotate_inverse(gt.quat / np.linalg.norm(gt.quat), np.array([0.0, 0.0, -1.0]))
                if not np.isfinite(s.data.qpos).all():
                    lost = f"non-finite state at {(k + 1) * CONTROL_DT:.2f} s"
                elif gt.fallen or g[2] > FALL_GRAVITY_Z:
                    lost = f"fall at {(k + 1) * CONTROL_DT:.2f} s"
                if lost:
                    break
                if k >= round(SKIP_S / CONTROL_DT):
                    lin.append(np.linalg.norm(gt.lin_vel_body[:2] - cmd[:2]))
                    yaw.append(abs(s.data.qvel[s.fj_vadr + 5] - cmd[2]))
            starts.append(trial)
            rows.append(record(trial, lost, lin, yaw))
    return starts, rows


def summarize(reference: list[dict], rows: list[dict]) -> tuple[dict, dict]:
    """(nav.sim score, Newton score) with the rule of tools.distill_accept.walk_scores."""
    from tools import distill_accept as da

    ref, new = da.walk_scores(reference, rows)
    for score, trials in ((ref, reference), (new, rows)):
        score["by_command"] = {
            str(list(c)): dict(
                falls=sum(t["lost"] is not None for t in trials if t["command"] == list(c)),
                **{f"mean_{k}": round(float(np.mean(v)), 4) if (v := [
                    t[k] for t in trials if t["command"] == list(c) and t[k] is not None]) else None
                   for k in da.WALK_MARGIN})
            for c in da.WALK_COMMANDS}
    return ref, new


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solver", default="kamino")
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--options", default="{}", help="JSON keyword arguments of the solver")
    p.add_argument("--contact-ke", type=float)
    p.add_argument("--contact-kd", type=float)
    p.add_argument("--seeds", default="1000-1009")
    p.add_argument("--final", action="store_true", help="allow the reserved seeds 4000-4009 (one run only)")
    p.add_argument("--trials-per-seed", type=int, default=16)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, help="reuse (or write) the nav.sim trials")
    p.add_argument("--reference-only", action="store_true",
                   help="only the nav.sim trials, into --reference (CPU, no Newton)")
    p.add_argument("--video", type=Path, help="also write an MP4 of the first trial")
    p.add_argument("--newton-python", default=str(NEWTON_PYTHON))
    p.add_argument("--worker", nargs=2, metavar=("IN", "OUT"), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.worker:
        job = json.loads(Path(a.worker[0]).read_text())
        Path(a.worker[1]).write_text(json.dumps(newton_trials(**job)))
        return 0

    from nav import policies as pol

    seeds = parse_seeds(a.seeds, a.final)
    policy = pol.resolve(pol.verified_entry("walk"))
    sha = hashlib.sha256(Path(policy).read_bytes()).hexdigest()
    key = dict(seeds=seeds, trials_per_seed=a.trials_per_seed, policy_sha256=sha)
    saved = json.loads(a.reference.read_text()) if a.reference and a.reference.is_file() else None
    if saved and saved["key"] == key:
        starts, reference = saved["starts"], saved["trials"]
    else:
        starts, reference = navsim_trials(seeds, a.trials_per_seed)
        if a.reference:
            a.reference.parent.mkdir(parents=True, exist_ok=True)
            a.reference.write_text(json.dumps(dict(key=key, starts=starts, trials=reference)))

    if a.reference_only:
        return 0
    options = json.loads(a.options)
    job = dict(solver=a.solver, dt=a.dt, options=options, contact_ke=a.contact_ke,
               contact_kd=a.contact_kd)
    run = run_worker(dict(job, trials=starts), a.newton_python)
    if a.video:
        run_worker(dict(job, trials=starts[:1], video=str(a.video.resolve())), a.newton_python)

    ref, new = summarize(reference, run["trials"])
    complete = len(starts) == 160
    report = dict(
        solver=a.solver, dt_s=a.dt, options=options, contact_ke=a.contact_ke, contact_kd=a.contact_kd,
        policy=str(policy), policy_sha256=sha, seeds=seeds, trials=len(starts),
        newton=run["newton"], warp=run["warp"], device=run["device"], wall_s=run["wall_s"],
        gpu_peak_mb=run["gpu_peak_mb"], constraint_overflow=run["constraint_overflow"],
        passes=new["passes"], falls=new["lost"],
        mean_velocity_error_m_s=new["mean_velocity_error_m_s"],
        mean_yaw_error_rad_s=new["mean_yaw_error_rad_s"],
        **{"pass": bool(complete and a.solver != "mujoco" and new["passes"] >= PASSES_REQUIRED)},
        newton_score=new, navsim_score=ref, newton_trials=run["trials"], navsim_trials=reference,
        command="python -m tools.newton_walk " + " ".join(argv if argv is not None else sys.argv[1:]))
    out = a.out or NAV / "reports" / "newton" / f"walk_{a.solver}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{a.solver} dt={a.dt} {options}: passes {new['passes']}/{new['trials']} falls {new['lost']} "
          f"vel {new['mean_velocity_error_m_s']} yaw {new['mean_yaw_error_rad_s']} | nav.sim falls "
          f"{ref['lost']} vel {ref['mean_velocity_error_m_s']} yaw {ref['mean_yaw_error_rad_s']} "
          f"| {run['wall_s']} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
