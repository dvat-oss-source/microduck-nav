#!/usr/bin/env python3
"""v5/A6 Stage 3 geometry measurement (geometry worker). Writes calibration_v1.json.

Two phases; both refuse to overwrite existing outputs.

  collect  (SIMULATION; launch only through the lock wrapper):
      $PY reports/dev/v5/A6/run_batch.py reports/dev/v5/A6/geometry/<NEW> -- \
          $PY reports/dev/v5/A6/geometry/measure_footprint.py collect --out reports/dev/v5/A6/geometry/<NEW>
  assemble (no simulation):
      $PY reports/dev/v5/A6/geometry/measure_footprint.py assemble --collect reports/dev/v5/A6/geometry/<NEW>

collect
  * body hull: atlantis_walk practice with the accepted follower (nav/follower.py,
    fe8c2f...) on the INDEPENDENT nav.courses routes (straight, s_bend, doorway,
    u_turn), reset seeds 1000000..1000003. Every physics tick, the AABB corners of
    every collidable robot geom (body and both feet) are transformed into the trunk
    (body) frame XY with yaw only. Starts from rest, turns, stops and settle are all
    included. No benchmark seeds or task files are read.
  * turn probes: the v4 pure-yaw method (nav/a6 calibrate.py): every exact safe
    zero-translation yaw level in data/envelope_atlantis_walk.json, 6 s burst then
    2 s zero settle, 400 ticks. Reset seeds 0..7 (the v4 seeds) plus
    1000000..1000007; the swept radius is the max over all of them. Reported both for all collidable robot geoms
    (used) and for the two feet only (the v4 quantity, for comparison).

assemble
  * cross-track p99.5: the accepted A5 atlantis_walk follower gate traces (20 runs,
    hash-verified), cross_track() against the course path, np.quantile(.995, method
    'higher'), full sample set, no capping.
  * turn_swept_radius_m = max(measured body-geom turn sweep, max hull radius), so the
    sanity requirement (>= max hull radius) holds by construction; the raw measured
    value is recorded beside it.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # .../nav/reports/dev/v5/A6/geometry -> nav root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from footprint import convex_hull  # noqa: E402  (geometry/footprint.py, not a live module)

POLICY = "atlantis_walk"
DYNAMICS = "training"
ROUTE_SEEDS = [1000000, 1000001, 1000002, 1000003]
TURN_SEEDS = list(range(0, 8)) + list(range(1000000, 1000008))  # v4 seeds 0..7 + independent seeds
TURN_TICKS, TURN_BURST_TICKS = 400, 300
GATE_DIR = ROOT / "reports/dev/v6/P2/c3/rung2_egate/gates"
TRACE_DIR = ROOT / "reports/dev/v6/P2/c3/rung2_egate/traces"
CALIBRATION = HERE / "calibration_c3_v1.json"
V4_CALIBRATION = ROOT / "reports/dev/v4/nav/a6/calibration.json"
CORNER_SIGNS = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# ----------------------------------------------------------------- geometry helpers (sim side)
def collision_geoms(sim) -> np.ndarray:
    m = sim.model
    return np.array([g for g in range(m.ngeom) if sim.robot_geoms[g] and m.geom_contype[g] > 0], dtype=int)


def aabb_corners_world_xy(sim, geoms) -> np.ndarray:
    """(n*4, 2) world-XY corners of each geom's world-aligned AABB (as nav/episode foot_radius)."""
    m, d = sim.model, sim.data
    bounds = m.geom_aabb[geoms]
    R = d.geom_xmat[geoms].reshape(-1, 3, 3)
    centre = d.geom_xpos[geoms] + np.einsum("nij,nj->ni", R, bounds[:, :3])
    extent = np.einsum("nij,nj->ni", np.abs(R), bounds[:, 3:])
    corners = centre[:, None, :2] + CORNER_SIGNS[None] * extent[:, None, :2]
    return corners.reshape(-1, 2)


def to_trunk_xy(world_xy: np.ndarray, pose) -> np.ndarray:
    """Express world XY in the trunk frame (yaw only: x_b = R(-theta) (p - t))."""
    x, y, th = map(float, pose)
    rx, ry = world_xy[:, 0] - x, world_xy[:, 1] - y
    c, s = math.cos(th), math.sin(th)
    return np.stack([c * rx + s * ry, -s * rx + c * ry], axis=1)


def radius_from(world_xy: np.ndarray, origin) -> float:
    return float(np.max(np.linalg.norm(world_xy - np.asarray(origin, float), axis=1)))


# ----------------------------------------------------------------- sim jobs (run in worker processes)
def practice_job(args):
    course_index, seed = args
    from nav.courses import all_courses
    from nav.episode import read_envelope
    from nav.follower import RPPFollower
    from nav.follower_eval import run_course
    from nav.sim import Sim

    env = read_envelope(POLICY)
    course = all_courses()[course_index]
    sim = Sim("flat", POLICY, record=False, dynamics=DYNAMICS)
    initial = sim.reset(seed, course.start)
    geoms = collision_geoms(sim)
    follower = RPPFollower(env, gridmap=course.gridmap)
    points, falls = [], []
    state = {"pose": tuple(initial.pose2)}

    def sample(gt):
        points.append(to_trunk_xy(aabb_corners_world_xy(sim, geoms), gt.pose2))

    sample(initial)

    def checked_step(cmd):
        gt, _ = sim.step(np.asarray(cmd, float))
        falls.append(bool(gt.fallen))
        state["pose"] = tuple(gt.pose2)
        sample(gt)

    result = run_course(course, checked_step, lambda: state["pose"], follower)
    body = np.vstack(points)
    hull = convex_hull(body)
    return dict(course=course.name, seed=int(seed), status=result["status"],
                reached=bool(result["reached"]), cross_track_rms=result["cross_track_rms"],
                n_ticks=int(len(points) - 1), sim_time_s=float(sim.data.time),
                fallen=bool(any(falls)), geoms=int(len(geoms)),
                geom_names=[sim.model.geom(g).name for g in geoms],
                hull=hull)


def turn_job(args):
    level, seed = args
    from nav.sim import Sim

    sim = Sim("flat", POLICY, record=False, dynamics=DYNAMICS)
    gt = sim.reset(seed, (0.0, 0.0, 0.0))
    origin = np.asarray(gt.pose2[:2], float).copy()
    geoms = collision_geoms(sim)
    feet = np.array([sim.foot_geoms["left"], sim.foot_geoms["right"]], dtype=int)
    body_r = radius_from(aabb_corners_world_xy(sim, geoms), origin)
    foot_r = radius_from(aabb_corners_world_xy(sim, feet), origin)
    fallen, shift = False, 0.0
    for tick in range(TURN_TICKS):
        cmd = np.array([0.0, 0.0, level if tick < TURN_BURST_TICKS else 0.0])
        gt, _ = sim.step(cmd)
        body_r = max(body_r, radius_from(aabb_corners_world_xy(sim, geoms), origin))
        foot_r = max(foot_r, radius_from(aabb_corners_world_xy(sim, feet), origin))
        shift = max(shift, float(np.linalg.norm(gt.pose2[:2] - origin)))
        fallen |= bool(gt.fallen)
    return dict(policy=POLICY, wz=float(level), seed=int(seed), body_swept_radius_m=body_r,
                foot_swept_radius_m=foot_r, max_trunk_shift_m=shift, fallen=bool(fallen),
                sim_time_s=float(sim.data.time), geoms=int(len(geoms)))


# ----------------------------------------------------------------- phase: collect (simulation)
def collect(out: Path) -> None:
    from nav.episode import read_envelope

    if not out.is_relative_to(HERE) or not out.is_dir():
        raise SystemExit("collect --out must be the lock-wrapper output directory inside geometry/")
    env_path = ROOT / "data/envelope_atlantis_walk.json"
    env = json.loads(env_path.read_text())
    levels = sorted({float(c[2]) for c in env["safe_cmds"]
                     if abs(c[0]) < 1e-9 and abs(c[1]) < 1e-9 and abs(c[2]) > 1e-9})
    route_jobs = [(i, s) for i in range(4) for s in ROUTE_SEEDS]
    turn_jobs = [(lv, s) for lv in levels for s in TURN_SEEDS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        routes = list(pool.map(practice_job, route_jobs))
        turns = list(pool.map(turn_job, turn_jobs))
    hull_union = convex_hull(np.vstack([r["hull"] for r in routes]))
    np.savez_compressed(out / "practice_route_hulls.npz",
                        union=hull_union,
                        **{f"{r['course']}_{r['seed']}": r["hull"] for r in routes})
    (out / "turn_probes.json").write_text(json.dumps(turns, indent=2) + "\n")
    summary = dict(
        kind="A6_V5_GEOMETRY_COLLECT", created_utc=now(), policy=POLICY, dynamics=DYNAMICS,
        route_seeds=ROUTE_SEEDS, route_courses=["straight", "s_bend", "doorway", "u_turn"],
        turn_seeds=TURN_SEEDS, turn_levels=levels, turn_burst_s=TURN_BURST_TICKS * 0.02,
        turn_settle_s=(TURN_TICKS - TURN_BURST_TICKS) * 0.02,
        routes=[{k: v for k, v in r.items() if k != "hull"} for r in routes],
        route_sim_time_s=float(sum(r["sim_time_s"] for r in routes)),
        turn_sim_time_s=float(sum(t["sim_time_s"] for t in turns)),
        route_falls=int(sum(r["fallen"] for r in routes)),
        turn_falls=int(sum(t["fallen"] for t in turns)),
        hull_union_vertices=int(len(hull_union)),
        policy_envelope_sha256=sha(env_path),
    )
    (out / "collect_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("route_sim_time_s", "turn_sim_time_s", "route_falls",
                                              "turn_falls", "hull_union_vertices")}), flush=True)


# ----------------------------------------------------------------- phase: assemble (no simulation)
def assemble(collect_dir: Path) -> None:
    from nav.follower_eval import cross_track

    if CALIBRATION.exists():
        raise SystemExit(f"refusing to overwrite {CALIBRATION}")
    collect_dir = collect_dir.resolve()
    summary = json.loads((collect_dir / "collect_summary.json").read_text())
    turns = json.loads((collect_dir / "turn_probes.json").read_text())
    hull_npz = collect_dir / "practice_route_hulls.npz"

    # --- A5 gate: verify and derive the cross-track p99.5 from full traces
    env_path = ROOT / "data/envelope_atlantis_walk.json"
    env = json.loads(env_path.read_text())
    follower_path = ROOT / "nav/follower.py"
    follower_sha = sha(follower_path)
    gate_path = GATE_DIR / f"follower_sim_{POLICY}.json"
    gate = json.loads(gate_path.read_text())
    checks = dict(
        policy=gate["policy"] == POLICY, dynamics=gate["dynamics"] == DYNAMICS == env["dynamics"],
        passed=bool(gate["passed"]), n_passed=gate["n_passed"] == gate["n"] == 20 == len(gate["runs"]),
        falls=gate["falls"] == 0, follower_sha=gate["follower_sha256"] == follower_sha,
        policy_md5=gate["policy_md5"] == env["policy_md5"],
        dynamics_version=gate["dynamics_version"] == env["dynamics_version"],
        default_follower_kw=gate.get("follower_kw") == {},
    )
    if not all(checks.values()):
        raise SystemExit(f"A5 gate verification failed: {checks}")

    values, trace_sha = [], {}
    for run in gate["runs"]:
        assert run["fallen"] is False and run["passed"] is True
        path = TRACE_DIR / f"{POLICY}_{run['course']}_{run['seed']}.npz"
        with np.load(path, allow_pickle=False) as trace:
            values.extend(cross_track(trace["path"], p) for p in trace["traj"])
        trace_sha[rel(path)] = sha(path)
    values = np.asarray(values, dtype=float)
    p995 = float(np.quantile(values, 0.995, method="higher"))

    # --- turn probes (v4 method, body and feet)
    if any(t["fallen"] for t in turns):
        raise SystemExit("turn probes fell; calibration refused")
    levels = summary["turn_levels"]
    if sorted({t["wz"] for t in turns}) != levels:
        raise SystemExit("turn probe levels do not match the envelope")
    body_turn_raw = max(t["body_swept_radius_m"] for t in turns)
    foot_turn_v4 = max(t["foot_swept_radius_m"] for t in turns)

    v4_atlantis = json.loads(V4_CALIBRATION.read_text())["policies"]["atlantis_walk"]

    # --- body hull (union of all route hulls)
    with np.load(hull_npz, allow_pickle=False) as z:
        hull = np.asarray(z["union"], dtype=float)
    hull = convex_hull(hull)
    hull_radius = float(np.max(np.linalg.norm(hull, axis=1)))
    turn_swept = max(body_turn_raw, hull_radius)
    extents_mm = dict(front=1000 * float(hull[:, 0].max()), back=-1000 * float(hull[:, 0].min()),
                      left=1000 * float(hull[:, 1].max()), right=-1000 * float(hull[:, 1].min()))

    # --- provenance: every input, relative to the nav root
    trace_paths = [TRACE_DIR / f"{POLICY}_{r['course']}_{r['seed']}.npz" for r in gate["runs"]]
    inputs = [gate_path, *trace_paths,
              follower_path, ROOT / "nav/follower_eval.py", ROOT / "nav/courses.py",
              ROOT / "nav/sim.py", ROOT / "nav/episode.py", ROOT / "nav/policies.py",
              ROOT / "policies.lock.json", env_path, collect_dir / "practice_route_hulls.npz",
              collect_dir / "turn_probes.json", collect_dir / "collect_summary.json",
              HERE / "measure_footprint.py", HERE / "footprint.py"]
    sha_map = {rel(p): sha(p) for p in inputs}
    doc = dict(
        schema="microduck-a6-footprint-v1",
        status="ready",
        created_utc=now(),
        created_by="reports/dev/v5/A6/geometry/measure_footprint.py",
        practice_policy=POLICY,
        dynamics=DYNAMICS,
        dynamics_version=env["dynamics_version"],
        policy_md5=env["policy_md5"],
        cross_track_quantile=0.995,
        cross_track_quantile_method="numpy quantile method='higher' over all gate trace samples (no capping)",
        cross_track_excursion_p995_m=p995,
        cross_track_n_samples=int(len(values)),
        cross_track_source_gate=rel(gate_path),
        cross_track_source_gate_sha256=sha(gate_path),
        cross_track_worst_rms_m=float(gate["worst_cross_track_rms"]),
        body_frame_hull_m=[[float(x), float(y)] for x, y in hull],
        hull_vertices=int(len(hull)),
        hull_max_radius_m=hull_radius,
        hull_extent_mm=extents_mm,
        hull_geoms=sorted({n for r in summary["routes"] for n in r["geom_names"]}),
        turn_swept_radius_m=float(turn_swept),
        turn_swept_radius_measured_m=float(body_turn_raw),
        turn_swept_radius_foot_only_v4_method_m=float(foot_turn_v4),
        turn_sanity=dict(turn_ge_hull_radius=bool(turn_swept >= hull_radius),
                         hull_radius_applied=bool(hull_radius > body_turn_raw)),
        turn_probe=dict(method="v4 pure-yaw exact safe levels, 6 s burst, 2 s settle, 400 ticks",
                        levels_wz=levels, seeds=TURN_SEEDS, falls=0, rows=len(turns)),
        practice=dict(courses=summary["route_courses"], seeds=ROUTE_SEEDS, routes=summary["routes"],
                      route_sim_time_s=summary["route_sim_time_s"], route_falls=summary["route_falls"],
                      collect_dir=rel(collect_dir)),
        provenance=dict(
            sha256=sha_map,
            seeds=dict(route=ROUTE_SEEDS, turn=TURN_SEEDS, route_courses=summary["route_courses"]),
            sim_time_s=dict(route=summary["route_sim_time_s"], turn=summary["turn_sim_time_s"]),
            gate_checks=checks,
            trace_sha256=trace_sha,
            follower_sha256=follower_sha,
            measure_source_sha256=sha(HERE / "measure_footprint.py"),
            comparison_v4=dict(
                source=rel(V4_CALIBRATION), source_sha256=sha(V4_CALIBRATION),
                atlantis_walk_lateral_excursion_m=v4_atlantis["lateral_excursion_m"],
                atlantis_walk_turn_swept_radius_m=v4_atlantis["turn_swept_radius_m"],
                note="v4 values (C1 gates); recorded for comparison only, not used"),
        ),
    )
    CALIBRATION.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(dict(cross_track_p995_m=p995, turn_swept_radius_m=turn_swept,
                          hull_extent_mm=extents_mm, hull_max_radius_m=hull_radius,
                          sha256=sha(CALIBRATION)), indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--collect", required=True)
    args = ap.parse_args()
    if args.phase == "collect":
        collect(Path(args.out).resolve())
    else:
        assemble(Path(args.collect).resolve())


if __name__ == "__main__":
    main()
