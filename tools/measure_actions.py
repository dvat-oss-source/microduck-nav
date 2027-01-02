"""Closed-loop measurement of the 10 heuristics and of recover on nav.sim.

Limits: training/reports/pass_marks.md (approved 2026-12-26), section "Heuristics".
Scenes, start poses, motions, maximum times: training/reports/pass_marks_evidence_heuristics.md, section 3.
tests/test_actions_sim.py calls the same functions.

    $PY tools/measure_actions.py                       # 10 heuristics, seeds 0-9
    $PY tools/measure_actions.py --only recover
    $PY tools/measure_actions.py --only lean,crouch --seeds 0-2 --out-dir /tmp/x
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav import mission as M  # noqa: E402
from nav.actions import behaviors as B  # noqa: E402
from nav.actions import skills as S  # noqa: E402
from nav.actions.base import RUNNING, SUCCESS, wrap  # noqa: E402
from nav.actions.executor import Executor, NavStack  # noqa: E402
from nav.stats import wilson_ci  # noqa: E402

HEURISTICS = ("approach", "follow", "unstick", "patrol", "explore", "lean", "crouch", "localize", "tilt_head",
              "kick")
SLOW = ("patrol", "explore", "kick")
NAV_WALKER = "atlantis_walk"

# name -> variant -> (required passes of 10, {metric: (op, bound)}).  Every row also requires 0 falls.
_FOLLOW_MIN = (">=", 0.14)
_UNSTICK = {"back_m": ("in", (0.09, 0.15)), "turn_deg": ("in", (52.0, 68.0)), "time_s": ("<=", 13.0),
            "wall_contact_steps": ("<=", 0)}
_LEAN = {"angle_deg": ("in", (6.9 - 1.7, 6.9 + 1.7)), "drift_m": ("<=", 0.02), "tilt_after_deg": ("<=", 5.0)}
LIMITS = {
    "approach": {"ball": (9, {"pos_err_m": ("<=", 0.05), "yaw_err_deg": ("<=", 10.0),
                              "object_moved_m": ("<=", 0.02)})},
    "follow": {"static": (9, {"range_err_m": ("<=", 0.10), "bearing_err_deg": ("<=", 10.0),
                              "min_range_m": _FOLLOW_MIN}),
               "moving": (9, {"range_err_m": ("<=", 0.10), "bearing_err_deg": ("<=", 20.0),
                              "min_range_m": _FOLLOW_MIN})},
    "unstick": {"open": (10, _UNSTICK), "wall": (10, {**_UNSTICK, "clearance_gain_m": (">=", 0.09)})},
    "patrol": {"apartment": (9, {"legs_done": (">=", 6), "arrival_err_m": ("<=", 0.05),
                                 "leg_time_s": ("<=", 120.0), "hole_steps": ("<=", 0), "time_s": ("<=", 720.0)})},
    "explore": {"apartment": (9, {"rooms_reached": (">=", 6), "arrival_err_m": ("<=", 0.30),
                                  "scan_left_rad": (">=", 0.70), "scan_right_rad": (">=", 0.70),
                                  "hole_steps": ("<=", 0), "time_s": ("<=", 720.0)})},
    "lean": {"pitch": (10, _LEAN), "roll": (10, _LEAN)},
    "crouch": {"stand": (10, {"drop_mm": ("in", (15.0, 25.0)), "tilt_hold_deg": ("<=", 5.0),
                              "drift_m": ("<=", 0.02), "return_err_mm": ("<=", 5.0)})},
    "localize": {"apartment": (9, {"pos_err_m": ("<=", 0.05), "yaw_err_deg": ("<=", 10.0), "time_s": ("<=", 20.0)})},
    "tilt_head": {"stand": (10, {"head_roll_rad": (">=", 0.154), "tilt_deg": ("<=", 5.0), "drift_m": ("<=", 0.02)})},
    "kick": {"ball": (8, {"ball_disp_m": (">=", 0.30), "ball_speed_mps": (">=", 0.30), "dir_err_deg": ("<=", 30.0),
                          "pre_kick_moved_m": ("<=", 0.02), "time_s": ("<=", 60.0)}),
             "refusal": (10, {"kick_policy_steps": ("<=", 0)})},
    "recover": {o: (10, {"stand_time_s": ("<=", 6.0)}) for o in ("back", "front", "side_left", "side_right")},
}

# Apartment wall scene for unstick, chosen from the map: the north end of the corridor, facing wall_north (inner
# face y = 2.94) with a 0.02 m gap ahead of the head (the head reaches 0.082 m ahead of the trunk origin).
# Nothing else is within 0.45 m and the corridor behind is free.
WALL_FACE_Y = 2.94
WALL_POSE = (-0.25, WALL_FACE_Y - 0.02 - 0.082, math.pi / 2)

LAST = {}       # monitor rows of the last trial, for replays


# ----------------------------------------------------------------------------------------------- worlds
class World:
    def __init__(self, sim, nav=None, hole=None):
        self.sim, self.nav, self.hole = sim, nav, hole
        m = sim.model
        names = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
        self.head_yaw, self.head_roll = names.index("head_yaw"), names.index("head_roll")

    def executor(self, objects=None, **kw):
        places = self.nav.room_places() if self.nav else None
        return Executor(self.sim, objects=objects, places=places, nav=self.nav, **kw)

    def ball_objects(self):
        return {"ball": lambda: self.sim.ball_pos()[:2].copy()}


def _centre_ball_mass(sim):
    """Put the mass centre of the scene ball at the ball centre, as in robot/microduck/ball.xml (same mass, size and
    inertia).  The ball that nav/sim.py adds has its mass centre about 0.30 m away from the sphere, so it rolls
    while the robot stands still, and "the object moves <= 2 cm" then measures the ball, not the approach."""
    import mujoco
    bid = sim.model.body("ball").id
    sim.model.body_ipos[bid] = 0.0
    mujoco.mj_setConst(sim.model, mujoco.MjData(sim.model))        # derived constants; scratch data only


@lru_cache(maxsize=None)
def world(scene="flat", ball=False, nav=False):
    """Skill-morphology sim (as Executor.for_scene) with an optional NavStack; built once, reset per trial."""
    from nav.checker import derive_hole
    from nav.skills import skill_sim
    sim = skill_sim(scene, "velstand", ball=ball)
    sim.reset(0, start_pose=(0.0, 0.0, 0.0), extra={"ball_xy": (1.5, 0.0)} if ball else None)
    if ball:
        _centre_ball_mass(sim)
    return World(sim, NavStack(sim, NAV_WALKER) if nav else None,
                 derive_hole(sim.model) if scene == "apartment" else None)


@lru_cache(maxsize=None)
def kick_world(morphology="walk"):
    """Benchmark ball scene.  morphology="allcollisions" is the wrong robot model for the kick contracts."""
    from nav.skills import NAV_ROOT, benchmark_ball_sim, skill_sim
    if morphology == "walk":
        sim = benchmark_ball_sim(NAV_WALKER)
    else:
        sim = skill_sim(str(NAV_ROOT / "data" / "scene_skill_apartment_ball.xml"), NAV_WALKER, ball=True)

        def place_ball(x, y, for_kick=None):       # this ball's body origin is on the floor (benchmark_ball_sim)
            sim.data.qpos[sim.ball_qadr:sim.ball_qadr + 7] = [x, y, 0.0, 1, 0, 0, 0]
            sim.data.qvel[sim.ball_vadr:sim.ball_vadr + 6] = 0.0
        sim.place_ball = place_ball
    sim.reset(0, start_pose=(0.0, 0.0, 0.0), extra={"ball_xy": (1.5, 0.0)})
    return World(sim, NavStack(sim, NAV_WALKER))


class Monitor:
    """Records ground truth after every sim step, including hand-off steps inside Sim.switch_policy."""

    def __init__(self, w: World, contacts=False):
        self.w, self.contacts, self.rows = w, contacts, []

    def __enter__(self):
        self._step = self.w.sim.step
        self.w.sim.step = self.step
        LAST["rows"] = self.rows
        return self

    def __exit__(self, *exc):
        self.w.sim.step = self._step

    def step(self, command):
        sim = self.w.sim
        policy = sim.policy_key
        gt, obs = self._step(command)
        w, x, y, z = gt.quat / np.linalg.norm(gt.quat)
        q = sim.data.qpos[sim.joint_qpos_indices] - sim.default_pose
        if sim.backlash_qpos_indices:                        # the jaw models have no backlash joints
            q = q + sim.data.qpos[sim.backlash_qpos_indices]
        row = dict(t=float(sim.t), x=float(gt.pose2[0]), y=float(gt.pose2[1]), yaw=float(gt.pose2[2]),
                   h=float(gt.height), tilt=float(gt.tilt_rad), fallen=bool(gt.fallen), policy=policy, q=q,
                   pitch=math.asin(max(-1.0, min(1.0, 2 * (w * y - x * z)))),
                   roll=math.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
                   cmd=np.asarray(command, float).ravel()[:3].copy())
        if sim.ball_qadr is not None:
            row["ball"] = sim.ball_pos()[:2]
            row["ball_v"] = sim.data.qvel[sim.ball_vadr:sim.ball_vadr + 2].copy()
        if self.contacts:
            row["contact"] = _contacts(sim)
        if self.w.hole is not None:
            row["hole"] = _over_hole(sim, self.w.hole, gt)
        self.rows.append(row)
        return gt, obs


def _contacts(sim):
    """Names of non-floor world / object geoms the robot touches."""
    out = set()
    for c in sim.data.contact[:sim.data.ncon]:
        r1, r2 = sim.robot_geoms[c.geom1], sim.robot_geoms[c.geom2]
        if r1 != r2 and c.dist <= 0:
            other = c.geom2 if r1 else c.geom1
            if other not in sim.floor_geoms:
                out.add(sim.model.geom(int(other)).name or str(int(other)))
    return sorted(out)


def _over_hole(sim, hole, gt, reach=0.35):
    """The stair-hole test of nav/checker.py: trunk centre or any low robot collision geom over the hole."""
    from nav.checker import _geom_over_hole
    j0, i0 = (int(v) for v in np.floor((gt.pose2[:2] - reach - [hole.x0, hole.y0]) / hole.res))
    n = int(math.ceil(2 * reach / hole.res)) + 1
    if not hole.mask[max(0, i0):max(0, i0 + n), max(0, j0):max(0, j0 + n)].any():
        return False
    m = sim.model
    return hole.contains(*gt.pose2[:2]) or any(
        _geom_over_hole(m, sim.data, g, hole) for g in np.flatnonzero(sim.robot_geoms)
        if m.geom_contype[g] or m.geom_conaffinity[g])


def _rng(seed):
    """Scene draws; a stream separate from the one Sim.reset uses for battery voltage and yaw."""
    return np.random.default_rng((int(seed), 1))


def _settle(sim, steps=50):
    for _ in range(steps):
        sim.step(np.zeros(3))


def _fell(rows):
    return any(r["fallen"] for r in rows)


def _drift(rows, x0, y0):
    return max(math.hypot(r["x"] - x0, r["y"] - y0) for r in rows)


def _trial(errors, rows, run, time_s=None, setup=None, **info):
    return dict(errors=errors, fell=_fell(rows) or run.status == "fell", time_s=float(run.t if time_s is None else time_s),
                status=run.status, skill_reason=run.reason, setup=setup or {}, info=info)


# ----------------------------------------------------------------------------------------------- trials
def trial_approach(seed, variant="ball"):
    w = world("flat", ball=True, nav=True)
    b = math.radians(_rng(seed).uniform(-45.0, 45.0))
    ball = np.array([math.cos(b), math.sin(b)])
    w.sim.reset(seed, start_pose=(0.0, 0.0, 0.0), extra={"ball_xy": tuple(ball)})
    ex = w.executor(w.ball_objects())
    goal = ball - 0.25 * ball / np.linalg.norm(ball)
    with Monitor(w) as mon:
        r = ex.run(S.ApproachSkill("ball"), max_time=40.0)
        n_end = max(1, len(mon.rows))
        _settle(w.sim)                       # "stops": the pose must hold for 1 s (checker.py goal dwell)
    tail = mon.rows[n_end - 1:]
    return _trial(dict(pos_err_m=max(math.hypot(p["x"] - goal[0], p["y"] - goal[1]) for p in tail),
                       yaw_err_deg=math.degrees(max(abs(wrap(p["yaw"] - b)) for p in tail)),
                       object_moved_m=max(float(np.linalg.norm(p["ball"] - ball)) for p in mon.rows)),
                  mon.rows, r, setup=dict(ball_xy=ball.tolist()),
                  pos_err_at_done_m=math.hypot(tail[0]["x"] - goal[0], tail[0]["y"] - goal[1]))


def trial_follow(seed, variant):
    w = world()
    rng = _rng(seed)
    if variant == "static":
        b = math.radians(rng.uniform(-30.0, 30.0))
        p0, vel, duration = 0.8 * np.array([math.cos(b), math.sin(b)]), np.zeros(2), 10.0
    else:
        side = 1 if rng.random() < 0.5 else -1
        a = side * math.radians(30.0)
        p0, vel, duration = np.array([0.8, 0.0]), 0.05 * np.array([math.cos(a), math.sin(a)]), 25.0
    w.sim.reset(seed, start_pose=(0.0, 0.0, 0.0))
    ex = w.executor({"t": lambda: p0 + vel * w.sim.t})
    with Monitor(w) as mon:
        r = ex.run(S.BehaviorSkill(B.FollowTarget("t", duration=duration)), max_time=30.0)
    t = np.array([p["t"] for p in mon.rows])
    d = [p0 + vel * p["t"] - [p["x"], p["y"]] for p in mon.rows]
    rng_ = np.array([np.linalg.norm(v) for v in d])
    bearing = np.array([wrap(math.atan2(v[1], v[0]) - p["yaw"]) for v, p in zip(d, mon.rows)])
    err = np.abs(rng_ - 0.35)
    if variant == "static":
        sel = t >= duration - 3.0
        e = dict(range_err_m=float(err[sel].mean()) if sel.any() else None,
                 bearing_err_deg=math.degrees(abs(bearing[-1])))
    else:
        sel = t >= 5.0
        e = dict(range_err_m=float(err[sel].mean()) if sel.any() else None,
                 bearing_err_deg=math.degrees(np.abs(bearing[sel]).mean()) if sel.any() else None)
    e["min_range_m"] = float(rng_.min())
    return _trial(e, mon.rows, r, setup=dict(target0=p0.tolist(), velocity=vel.tolist()), final_range_m=float(rng_[-1]))


def _front_y(sim):
    """Largest world y of the robot collision geoms (their position against wall_north)."""
    m = sim.model
    return max(float(sim._geom_world_aabb(g)[1][1]) for g in np.flatnonzero(sim.robot_geoms)
               if m.geom_contype[g] or m.geom_conaffinity[g])


def trial_unstick(seed, variant):
    w = world() if variant == "open" else world("apartment")
    start = (0.0, 0.0, 0.0) if variant == "open" else WALL_POSE
    gt0 = w.sim.reset(seed, start_pose=start)
    front0 = _front_y(w.sim)
    skill = S.BehaviorSkill(B.Unstick())
    back_end = []

    def hook(ex):
        if not back_end and skill.behavior.i == 1:
            back_end.append(ex.ctx.gt.pose2.copy())

    ex = w.executor(on_step=hook)
    with Monitor(w, contacts=True) as mon:
        r = ex.run(skill, max_time=15.0)
    end = ex.ctx.gt.pose2
    p = back_end[0] if back_end else end
    axis = np.array([math.cos(gt0.pose2[2]), math.sin(gt0.pose2[2])])
    e = dict(back_m=float(-(p[:2] - gt0.pose2[:2]) @ axis),
             turn_deg=math.degrees(wrap(end[2] - gt0.pose2[2])), time_s=float(r.t),
             wall_contact_steps=sum(bool(row["contact"]) for row in mon.rows))
    if variant == "wall":
        e["clearance_gain_m"] = front0 - _front_y(w.sim)
    return _trial(e, mon.rows, r, setup=dict(start=list(start), front_gap_m=WALL_FACE_Y - front0
                                             if variant == "wall" else None),
                  back_phase_done=bool(back_end),
                  touched=sorted({g for row in mon.rows for g in row["contact"]}))


def _run_chain(w, skill, max_time):
    """Run a mission Sequence; returns (result, monitor, [(child index, status, t, x, y)])."""
    legs = []

    def watch(i, child):
        tick = child.tick

        def wrapped(ctx):
            cmd, st = tick(ctx)
            if st != RUNNING:
                legs.append((i, st, float(ctx.t), float(ctx.gt.pose2[0]), float(ctx.gt.pose2[1])))
            return cmd, st
        child.tick = wrapped

    for i, child in enumerate(skill.children):
        watch(i, child)
    ex = w.executor()
    with Monitor(w) as mon:
        r = ex.run(skill, max_time=max_time)
    return r, mon, legs


def _centre_err(gm, room, x, y):
    x0, y0, x1, y1 = gm.rooms[room]
    return math.hypot(x - 0.5 * (x0 + x1), y - 0.5 * (y0 + y1))


def trial_patrol(seed, variant="apartment"):
    w = world("apartment", nav=True)
    w.sim.reset(seed)                                        # default spawn (2.0, 0.0), seeded yaw
    skill = M.patrol()
    rooms = [c.place for c in skill.children]
    r, mon, legs = _run_chain(w, skill, 720.0)
    done = [l for l in legs if l[1] == SUCCESS]
    errs = [_centre_err(w.nav.gridmap, rooms[i], x, y) for i, _, _, x, y in done]
    ends = [0.0] + [l[2] for l in legs]
    times = [b - a for a, b in zip(ends, ends[1:])]
    if len(legs) < len(rooms):
        times.append(float(r.t) - ends[-1])                  # the unfinished leg
    e = dict(legs_done=len(done), arrival_err_m=max(errs) if errs else None, leg_time_s=max(times),
             hole_steps=sum(p["hole"] for p in mon.rows), time_s=float(r.t))
    goals = [M.room_point(w.nav.gridmap, rm) for rm in rooms]
    return _trial(e, mon.rows, r, setup=dict(start=list(w.sim.params["start_pose"])),
                  legs=[dict(room=rooms[i], status=st, t=t, centre_err_m=_centre_err(w.nav.gridmap, rooms[i], x, y),
                             goal_err_m=math.hypot(x - goals[i][0], y - goals[i][1]))
                        for i, st, t, x, y in legs])


def trial_explore(seed, variant="apartment"):
    w = world("apartment", nav=True)
    w.sim.reset(seed)
    skill = M.explore()
    r, mon, legs = _run_chain(w, skill, 720.0)
    errs, left, right, rooms, start_t = [], [], [], [], 0.0
    for i, st, t, x, y in legs:
        room = M.ROOMS[i // 2]
        if st == SUCCESS and i % 2 == 0:
            errs.append(_centre_err(w.nav.gridmap, room, x, y))
            rooms.append(dict(room=room, t=t, centre_err_m=errs[-1]))
        elif st == SUCCESS:
            yaw = [p["q"][w.head_yaw] for p in mon.rows if start_t < p["t"] <= t]
            left.append(float(max(yaw)))
            right.append(float(-min(yaw)))
            rooms[-1].update(scan_left_rad=left[-1], scan_right_rad=right[-1])
        start_t = t
    full = len(errs) == len(M.ROOMS) and len(left) == len(M.ROOMS)
    e = dict(rooms_reached=sum(v <= 0.30 for v in errs), arrival_err_m=max(errs) if errs else None,
             scan_left_rad=min(left) if full else None, scan_right_rad=min(right) if full else None,
             hole_steps=sum(p["hole"] for p in mon.rows), time_s=float(r.t))
    return _trial(e, mon.rows, r, setup=dict(start=list(w.sim.params["start_pose"])), rooms=rooms)


@lru_cache(maxsize=None)
def jaw_world():
    """Flat sim with the mouth joint, which the 65/15 squat of Crouch needs (velstand holds the jaw shut)."""
    from nav.sim import Sim
    return World(Sim("flat", "velstand", dynamics="training", robot="groundcontact"))


def _posture(seed, behavior, max_time=10.0, w=None):
    """Stand, settle 1 s, act, settle 1 s.  Returns (world, result, rows, index of the first action row, t0)."""
    w = w or world()
    w.sim.reset(seed, start_pose=(0.0, 0.0, 0.0))
    if w.sim.policy_key != "velstand":
        w.sim.force_switch("velstand")
    ex = w.executor()
    with Monitor(w) as mon:
        _settle(w.sim)
        n0, t0 = len(mon.rows), float(w.sim.t)
        r = ex.run(S.BehaviorSkill(behavior), max_time=max_time)
        n1 = len(mon.rows)
        _settle(w.sim)
    return w, r, mon.rows, n0, n1, t0


def _window(rows, t0, a, b):
    return [p for p in rows if a - 1e-6 <= p["t"] - t0 <= b + 1e-6]


def trial_lean(seed, variant):
    kw = dict(pitch=0.12, roll=0.0) if variant == "pitch" else dict(pitch=0.0, roll=0.12)
    w, r, rows, n0, n1, t0 = _posture(seed, B.Lean(duration=3.0, **kw))
    pre, hold = rows[n0 - 25:n0], _window(rows[n0:], t0, 2.0, 2.5)      # ramps are 0.5 s
    e = dict(angle_deg=math.degrees(np.mean([p[variant] for p in hold]) - np.mean([p[variant] for p in pre]))
             if hold else None,
             drift_m=_drift(rows[n0:], rows[n0 - 1]["x"], rows[n0 - 1]["y"]),
             tilt_after_deg=math.degrees(rows[-1]["tilt"]))
    return _trial(e, rows, r, time_s=r.t - t0, setup=kw)


def trial_crouch(seed, variant="stand"):
    w, r, rows, n0, n1, t0 = _posture(seed, B.Crouch(depth=0.02, duration=3.0), w=jaw_world())
    pre, hold = rows[n0 - 25:n0], _window(rows[n0:], t0, 2.0, 2.5)
    h0 = float(np.mean([p["h"] for p in pre]))
    e = dict(drop_mm=1000 * (h0 - float(np.mean([p["h"] for p in hold]))) if hold else None,
             tilt_hold_deg=math.degrees(max(p["tilt"] for p in _window(rows[n0:], t0, 0.5, 2.5))) if hold else None,
             drift_m=_drift(rows[n0:], rows[n0 - 1]["x"], rows[n0 - 1]["y"]),
             return_err_mm=1000 * abs(rows[-1]["h"] - h0))
    return _trial(e, rows, r, time_s=r.t - t0, start_height_m=h0)


def trial_tilt_head(seed, variant="stand"):
    w, r, rows, n0, n1, t0 = _posture(seed, B.TiltHead(), max_time=5.0)
    hold = _window(rows[n0:n1], t0, 0.7, 1.0)
    base = float(rows[n0 - 1]["q"][w.head_roll])
    e = dict(head_roll_rad=float(np.mean([p["q"][w.head_roll] for p in hold])) if hold else None,
             tilt_deg=math.degrees(max(p["tilt"] for p in rows[n0:])),
             drift_m=_drift(rows[n0:], rows[n0 - 1]["x"], rows[n0 - 1]["y"]))
    return _trial(e, rows, r, time_s=r.t - t0, head_roll_before_rad=base)


def trial_localize(seed, variant="apartment"):
    w = world("apartment", nav=True)
    centres = w.nav.room_places()                       # the rooms whose centre is free
    room = sorted(centres)[seed % len(centres)]
    rng = _rng(seed)
    yaw, direction = rng.uniform(-math.pi, math.pi, 2)
    sign = 1 if rng.random() < 0.5 else -1
    cx, cy = centres[room][:2]
    for _ in range(20):
        try:
            gt = w.sim.reset(seed, start_pose=(cx, cy, yaw), extra={"policy": NAV_WALKER})
            break
        except ValueError:                              # the head touches furniture at this heading: draw another
            yaw = rng.uniform(-math.pi, math.pi)
    else:
        raise ValueError(f"no free heading in {room}")
    prior = (gt.pose2[0] + 0.10 * math.cos(direction), gt.pose2[1] + 0.10 * math.sin(direction),
             wrap(gt.pose2[2] + sign * math.radians(10.0)))
    skill = S.LocalizeSkill(prior=prior, p0_pos=0.10, p0_head=math.radians(10.0), seed=seed)
    ex = w.executor()
    with Monitor(w) as mon:
        r = ex.run(skill, max_time=40.0)
    est, true = skill.fsm.localizer.pose, ex.ctx.gt.pose2
    e = dict(pos_err_m=float(np.linalg.norm(est[:2] - true[:2])),
             yaw_err_deg=math.degrees(abs(wrap(est[2] - true[2]))), time_s=float(r.t))
    return _trial(e, mon.rows, r, setup=dict(room=room, start=[cx, cy, yaw], prior=[float(v) for v in prior]),
                  fiducial=dict(skill.fsm.localizer.stats), looking_s=float(skill.fsm._localize_spent),
                  events=[ev["event"] for ev in skill.fsm.localization_events])


def trial_kick(seed, variant):
    w = kick_world("walk" if variant == "ball" else "allcollisions")
    distance = (0.3, 0.5, 0.75, 1.0)[seed % 4]
    b = math.radians(_rng(seed).uniform(-45.0, 45.0))
    ball0 = distance * np.array([math.cos(b), math.sin(b)])
    w.sim.reset(seed, start_pose=(0.0, 0.0, 0.0), extra={"ball_xy": tuple(ball0)})
    ex = w.executor(w.ball_objects())
    skill = S.KickSkill("ball", direction=0.0)
    with Monitor(w) as mon:
        r = ex.run(skill, max_time=60.0)
    kick = [i for i, p in enumerate(mon.rows) if p["policy"].startswith("kick")]
    setup = dict(ball_xy=ball0.tolist(), distance_m=distance)
    events = [ev for ev in getattr(skill.fsm, "kick_events", [])]
    if variant == "refusal":
        t = _trial(dict(kick_policy_steps=len(kick)), mon.rows, r, setup=setup)
        t["expected"] = r.status == "failure" and r.reason == "skill_morphology_mismatch"
        return t
    e = dict(ball_disp_m=None, ball_speed_mps=None, dir_err_deg=None, pre_kick_moved_m=None, time_s=float(r.t))
    pre = mon.rows[:kick[0]] if kick else mon.rows
    e["pre_kick_moved_m"] = max((float(np.linalg.norm(p["ball"] - ball0)) for p in pre), default=0.0)
    if kick:
        start = mon.rows[kick[0] - 1]["ball"] if kick[0] else ball0
        window = mon.rows[kick[0]:kick[0] + 100]                        # 2.0 s after the kick policy starts
        d = window[-1]["ball"] - start
        e.update(ball_disp_m=float(np.linalg.norm(d)),
                 ball_speed_mps=float(max(np.linalg.norm(p["ball_v"]) for p in window)),
                 dir_err_deg=math.degrees(abs(math.atan2(d[1], d[0]))) if np.linalg.norm(d) > 1e-4 else None)
    return _trial(e, mon.rows, r, setup=setup, fsm_events=events)


def trial_recover(seed, variant):
    from nav.skills import make_fallen
    w = world()
    gt0 = make_fallen(w.sim, variant, seed, stand_policy="velstand")
    ex = w.executor()
    t0 = float(w.sim.t)
    settled = None
    with Monitor(w) as mon:
        r = ex.run(S.RecoverSkill(keys=("velstand",), max_time_s=6.0), max_time=8.0)
        n1 = len(mon.rows)
        if r.ok:
            settled = w.sim.switch_policy(NAV_WALKER)
            if not settled:
                w.sim.force_switch(NAV_WALKER)
            _settle(w.sim, 100)
    hand = mon.rows[n1:]
    end = w.sim.ground_truth()
    e = dict(stand_time_s=float(r.t - t0) if r.ok else None, end_tilt_deg=math.degrees(end.tilt_rad),
             end_height_m=float(end.height))
    t = _trial(e, hand, r, time_s=r.t - t0, setup=dict(start_tilt_deg=math.degrees(gt0.tilt_rad),
                                                       start_height_m=float(gt0.height)),
               handoff_settled=settled, start_fallen=bool(gt0.fallen))
    t["fell"] = _fell(hand)                              # the initial fall is the set-up
    return t


TRIALS = {n: globals()[f"trial_{n}"] for n in (*HEURISTICS, "recover")}


# ----------------------------------------------------------------------------------------------- judging
def _meets(value, op, bound):
    if value is None or not math.isfinite(value):
        return False                                     # an empty measurement is a fail
    if op == "<=":
        return value <= bound + 1e-9
    if op == ">=":
        return value >= bound - 1e-9
    return bound[0] - 1e-9 <= value <= bound[1] + 1e-9


def trial(name, variant, seed):
    """One trial with its verdict: success, fall, final error values, time and reason for a failure."""
    t = TRIALS[name](int(seed), variant)
    violated = [f"{k}={t['errors'].get(k) if t['errors'].get(k) is None else round(t['errors'][k], 4)} "
                f"(limit {op} {bound})"
                for k, (op, bound) in LIMITS[name][variant][1].items() if not _meets(t["errors"].get(k), op, bound)]
    if variant == "refusal":
        if not t.pop("expected"):
            violated.append(f"expected skill_morphology_mismatch, got {t['status']}: {t['skill_reason']}")
    elif t["status"] != SUCCESS:
        violated.insert(0, f"{t['status']}: {t['skill_reason']}")
    if t["fell"]:
        violated.insert(0, "fell")
    return dict(seed=int(seed), success=not violated, fall=t["fell"], time_s=t["time_s"], errors=t["errors"],
                reason="; ".join(violated) or None, status=t["status"], skill_reason=t["skill_reason"],
                setup=t["setup"], info=t["info"])


def _metric(values, op, bound):
    v = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not v:
        return dict(mean=None, worst=None, n=0)
    if op == "<=":
        worst = max(v)
    elif op == ">=":
        worst = min(v)
    else:
        worst = max(v, key=lambda x: abs(x - 0.5 * (bound[0] + bound[1])))
    return dict(mean=float(np.mean(v)), worst=float(worst), n=len(v))


def measure(name, seeds=range(10), verbose=False):
    """All variants of one heuristic (or recover) over `seeds`; result "pass" iff every variant meets its count
    with 0 falls."""
    seeds = [int(s) for s in seeds]
    variants = {}
    for variant, (required, limits) in LIMITS[name].items():
        rows = []
        for seed in seeds:
            rows.append(trial(name, variant, seed))
            if verbose:
                t = rows[-1]
                print(f"{name}:{variant} seed {seed} {'ok ' if t['success'] else 'FAIL'} "
                      f"{t['time_s']:.1f}s {t['reason'] or ''}", flush=True)
        k, n = sum(t["success"] for t in rows), len(rows)
        falls = sum(t["fall"] for t in rows)
        need = math.ceil(required * n / 10)
        variants[variant] = dict(
            passes=k, total=n, required=need, falls=falls, wilson_95=list(wilson_ci(k, n)),
            result="pass" if k >= need and falls == 0 else "fail",
            limits={m: [op, bound] for m, (op, bound) in limits.items()},
            metrics={m: _metric([t["errors"].get(m) for t in rows], op, bound)
                     for m, (op, bound) in limits.items()},
            trials=rows)
    out = dict(result="pass" if all(v["result"] == "pass" for v in variants.values()) else "fail",
               seeds=seeds, variants=variants)
    if name == "recover":
        k, n = sum(v["passes"] for v in variants.values()), sum(v["total"] for v in variants.values())
        out["pooled"] = dict(passes=k, total=n, wilson_95=list(wilson_ci(k, n)))
    return out


def describe(result):
    """Short failure text for the tests."""
    lines = []
    for name, v in result["variants"].items():
        lines.append(f"{name}: {v['passes']}/{v['total']} (need {v['required']}), falls {v['falls']}")
        lines += [f"  seed {t['seed']}: {t['reason']}" for t in v["trials"] if not t["success"]]
    return "\n".join(lines)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=",".join((*HEURISTICS, "recover")))
    ap.add_argument("--seeds", default="0-9", help="first-last")
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "eval"),
                    help="heuristics_step5.json goes here; heuristics_dev.json is the first record and stays as it is")
    a = ap.parse_args()
    first, last = (int(v) for v in a.seeds.split("-"))
    command = " ".join([f'MICRODUCK_ROOT="{os.environ.get("MICRODUCK_ROOT", "")}"', sys.executable, *sys.argv])
    for name in a.only.split(","):
        result = dict(command=command, **measure(name, range(first, last + 1), verbose=True))
        path = Path(a.out_dir) / ("recover_velstand_dev.json" if name == "recover" else "heuristics_step5.json")
        data = json.loads(path.read_text()) if path.exists() else {
            "limits": "training/reports/pass_marks.md, section Heuristics", "simulator": "nav.sim", "results": {}}
        if name == "recover":
            data["results"][name] = result
        else:                                            # one entry for each seed set
            data["results"].setdefault(name, {})[f"seeds_{first}_{last}"] = result
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, default=_jsonable) + "\n")
        print(f"== {name}: {result['result']}\n{describe(result)}", flush=True)


if __name__ == "__main__":
    main()
