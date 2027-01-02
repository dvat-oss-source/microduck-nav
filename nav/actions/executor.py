"""Executor: runs skills / trees / missions on nav.sim with fall monitoring, recovery and replanning.

    ex = Executor.for_scene("flat", objects={"ball": ...})
    ex.run(Sequence(nod(), bow()))
    ex.run_mission("look_around; sit; stand; goto kitchen; kick ball 0")

Per step of a mission:
    1. observe the symbolic state (posture / at / near) from ground truth, keep achieved facts
    2. plan the prerequisites with the task planner (e.g. stand before goto, recover if fallen)
    3. run them and the step itself; on a fall: RecoverSkill, re-observe, re-plan, retry (bounded)
"""
from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import commands as C
from . import task_planner as TP
from .base import FAILURE, RUNNING, SUCCESS, Ctx
from .chain import Wait
from .skills import RecoverSkill, Skill


@dataclass
class RunResult:
    status: str
    reason: str | None
    t: float
    log: list = field(default_factory=list)
    recoveries: int = 0
    executed: list = field(default_factory=list)

    @property
    def ok(self):
        return self.status == SUCCESS


def open_floor_map(sim, sigma, half=2.0, res=0.02):
    """Obstacle-free map for plane-only scenes (flat): build_map needs static geoms to size the map.
    Same construction as tools/kick_sweep.py approach_sweep."""
    from ..mapping import GridMap, _attach_footprint, robot_dimensions
    radius = robot_dimensions(sim.model, sim.data)[1]
    n = int(round(2 * half / res))
    z = np.zeros((n, n), bool)
    gm = GridMap(res, (-half, -half), z.copy(), z.copy(), z.copy(), np.zeros((n, n), np.float32),
                   np.full((n, n), 2 * half, np.float32),
                   params=dict(robot_radius=radius, lateral_sigma=sigma, r_inflate=radius + 3 * sigma,
                               decay_k=5.0))
    gm.footprint, gm.footprint_fingerprint = _attach_footprint(gm)       # the follower needs it
    return gm


def _without_mouth(sim):
    """The estimator and its learned odometry read 14 joints. On the jaw model, build them without the mouth."""
    if not getattr(sim, "has_jaw", False):
        return sim
    from ..sim import NON_MOUTH

    class View:
        joint_qpos_indices = [sim.joint_qpos_indices[i] for i in NON_MOUTH]
        joint_qvel_indices = [sim.joint_qvel_indices[i] for i in NON_MOUTH]

        def __getattr__(self, name):
            return getattr(sim, name)

    return View()


@functools.lru_cache(maxsize=2)
def _stock_kinematics(scene_xml):
    """FK of the 14-joint model. The fiducial camera renders with that model, whose head camera is rolled 90 deg
    and sits 12 mm further forward than on the jaw model."""
    from ..localization import RobotKinematics
    from ..sim import build_model
    m = build_model(Path(scene_xml), 7.4, dynamics="training")[0]
    return RobotKinematics(m, [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)])


class NavStack:
    """Planner + follower + localizer factory over the measured nav artifacts of a walker.

    Default walker atlantis_walk: the only walking policy with a passing real-Sim follower gate in
    nav/reports (follower_sim_atlantis_walk.json) and the stand policy the kick contracts were measured with.
    """

    def __init__(self, sim, policy="atlantis_walk", mode="gt", reports_dir=None, data_dir=None,
                 allow_stale_gate=True):
        from ..episode import read_artifacts
        from ..mapping import build_map
        from ..mapsigma import planning_lateral_sigma
        root = Path(os.environ.get("MICRODUCK_ROOT", Path(__file__).resolve().parents[3]))
        self.reports_dir = Path(reports_dir) if reports_dir else root / "nav" / "reports"
        kw = {"data_dir": data_dir} if data_dir else {}
        self._point_at_calibration()
        self.env, self.primitives = read_artifacts(policy, **kw)
        try:
            sigma, prov = planning_lateral_sigma(policy, self.env, self.reports_dir)
        except RuntimeError as e:
            # The gate file exists but was produced by an older follower.py (hash mismatch). Benchmarks must
            # rerun tools/follower_sim_gate.py; interactive missions may reuse the recorded closed-loop sigma,
            # flagged as stale in the provenance.
            import json
            import math as _m
            path = self.reports_dir / f"follower_sim_{policy}.json"
            if not (allow_stale_gate and path.exists()):
                raise
            gate = json.loads(path.read_text())
            if gate.get("policy_md5") != self.env["policy_md5"] or not gate.get("passed"):
                raise
            runs = gate["runs"]
            sigma = _m.sqrt(sum(r["cross_track_rms"] ** 2 for r in runs) / len(runs))
            prov = {"source": "closed_loop_follower_gate", "file": path.name, "stale_gate": True,
                    "stale_reason": str(e), "sigma": sigma, "follower_gate_passed": True}
        m = sim.model
        if all(m.geom_type[g] == 0 for g in range(m.ngeom) if m.geom_bodyid[g] == 0):   # 0 = plane
            self.gridmap = open_floor_map(sim, sigma)
        else:
            self.gridmap = build_map(sim.scene_xml, lateral_sigma=sigma,
                                     step_over_height=self.env["step_over_height"])
        self.policy, self.mode, self.sigma_provenance = policy, mode, prov

    A6_REL = "dev/v6/P2/c3_recal/calibration_c3_v1.json"
    A6_SHA256 = "b7d79c033fcd285908b3f2309bbb8500bf1d68531ef7c04e965e04f651371031"

    def _point_at_calibration(self):
        """The hash-pinned A6 footprint calibration lives in the (unversioned) reports tree. If this checkout
        lacks it, use the one under $MICRODUCK_ROOT/nav/reports, after checking the same pinned sha256."""
        import hashlib
        local = Path(__file__).resolve().parents[2] / "reports" / self.A6_REL
        if os.environ.get("MICRODUCK_A6_CALIBRATION_PATH") or local.is_file():
            return
        cand = self.reports_dir / self.A6_REL
        if cand.is_file() and hashlib.sha256(cand.read_bytes()).hexdigest() == self.A6_SHA256:
            os.environ["MICRODUCK_A6_CALIBRATION_PATH"] = str(cand)

    def make_fsm(self, ctx, mode=None, prior=None, seed=0, **loc_params):
        """NavFSM with its own localizer. prior: initial (x, y, theta) estimate (default: ground truth)."""
        from ..episode import LEARNED_ODOM_SHA256, ROOT
        from ..follower import RPPFollower
        from ..fsm import NavFSM
        from ..localization import LEARNED_MODE, Localizer
        mode = mode or self.mode
        if mode == LEARNED_MODE:
            loc_params.update(learned_model_dir=str(ROOT / "data" / "learned_odom"),
                              learned_sha256=LEARNED_ODOM_SHA256)
        loc = Localizer(_without_mouth(ctx.sim), mode=mode, seed=seed, **loc_params)
        if getattr(ctx.sim, "has_jaw", False):
            loc.kin = _stock_kinematics(ctx.sim.scene_xml)
        loc.reset(tuple(ctx.gt.pose2) if prior is None else tuple(prior))
        follower = RPPFollower(self.env, gridmap=self.gridmap)
        return NavFSM(ctx.sim, self.gridmap, self.primitives, follower, loc)

    def room_places(self):
        """Room centres of the map as named places (for 'goto kitchen' / explore)."""
        out = {}
        for name, (x0, y0, x1, y1) in self.gridmap.rooms.items():
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if not self.gridmap.is_lethal(cx, cy):
                out[name] = (cx, cy, None)
        return out


class Executor:
    def __init__(self, sim, objects=None, places=None, nav=None, recover=True, max_recoveries=3,
                 estimate=None, lock=None, on_step=None, handback=None):
        """handback: after an action run by name, give control back to velstand (default: on the jaw model)."""
        self.sim = sim
        self.handback = getattr(sim, "has_jaw", False) if handback is None else bool(handback)
        self.ctx = Ctx(sim, gt=sim.ground_truth(), estimate=estimate, objects=dict(objects or {}),
                       places=dict(places or {}), nav=nav)
        self.recover, self.max_recoveries = recover, int(max_recoveries)
        self.lock = lock if lock is not None else getattr(sim, "_lock", None)
        self.state = TP.observe_state(self.ctx)
        self.on_step = on_step

    # ---------------------------------------------------------------- construction helpers
    @classmethod
    def for_scene(cls, scene="flat", policy="velstand", seed=0, start_pose=(0.0, 0.0, 0.0), ball=None,
                  nav_policy=None, places=None, morphology="allcollisions", jaw=True, obj=None, **kw):
        """Skill-morphology Sim (every body collides, as on the real robot and in velstand's training).

        jaw=True: the 15-joint model, which runs the 61/14 walkers and every 65/15 skill. jaw=False: the
        14-joint model the older measurements used.
        obj: (x, y) of the small grasp object, or True for the training spot ahead of the robot."""
        extra = {"policy": policy}
        if jaw:
            from ..sim import Sim
            sim = Sim(scene, policy, dynamics="training", robot=morphology, ball=ball is not None,
                      grasp_object=obj is not None)
            if obj is not None and obj is not True:
                extra["object_xy"] = tuple(obj)
        else:
            from ..skills import skill_sim
            sim = skill_sim(scene, policy, dynamics="training", robot=morphology, ball=ball is not None)
        if ball is not None:
            extra["ball_xy"] = tuple(ball)
        sim.reset(seed, start_pose=start_pose, extra=extra)
        objects = {}
        if ball is not None:
            objects["ball"] = lambda: sim.ball_pos()[:2].copy()
        if obj is not None:
            objects["object"] = lambda: sim.object_pos()[:2].copy()
        nav = NavStack(sim, nav_policy) if nav_policy else None
        pl = dict(places or {})
        if nav is not None:
            pl = {**nav.room_places(), **pl}
        return cls(sim, objects=objects, places=pl, nav=nav, **kw)

    # ---------------------------------------------------------------- core loop
    def _step(self, cmd):
        gt, _ = self.sim.step(np.asarray(cmd, dtype=np.float32))
        self.ctx.gt = gt
        if self.on_step:
            self.on_step(self)
        return gt

    def run(self, skill: Skill, max_time=120.0) -> RunResult:
        """Run one skill/tree to completion. Returns status success | failure | fell | timeout."""
        ctx = self.ctx
        ctx.gt = self.sim.ground_truth()
        t_end = ctx.t + float(max_time)
        skill.start(ctx)
        ctx.note(event="start", skill=skill.name)
        while True:
            cmd, st = skill.tick(ctx)
            if st != RUNNING:
                skill.stop(ctx)
                ctx.note(event=st, skill=skill.name, reason=getattr(skill, "reason", None))
                return RunResult(st, getattr(skill, "reason", None), ctx.t, ctx.log)
            gt = self._step(cmd)
            if gt.fallen and not getattr(skill, "tolerates_fall", False):
                skill.stop(ctx)
                ctx.note(event="fell", skill=skill.name)
                return RunResult("fell", f"fell during {skill.name}", ctx.t, ctx.log)
            if ctx.t > t_end:
                skill.stop(ctx)
                return RunResult("timeout", f"{skill.name} exceeded {max_time}s", ctx.t, ctx.log)

    def _recover(self):
        res = self.run(RecoverSkill(), max_time=15.0)
        self.state = TP.observe_state(self.ctx, self.state)
        return res.ok

    def hand_back(self):
        """Control goes back to velstand, unless the robot is seated or down (that policy holds the posture)."""
        if not self.handback or self.sim.policy_key == "velstand":
            return
        gt = self.sim.ground_truth()
        if not gt.fallen and gt.height >= 0.085:
            self.sim.force_switch("velstand")

    def run_action(self, name, allow_experimental=True, max_time=120.0, **params) -> RunResult:
        """Run one catalog action by name; a direct call, so its preconditions are not planned."""
        spec = TP.K.get(name)
        why = spec.refusal(self.lock, allow_experimental)
        if why:
            return RunResult(FAILURE, why, self.ctx.t, self.ctx.log)
        args = tuple((t, params.pop(t)) for t in spec.params if t in params)
        missing = [t for t in spec.params if t not in dict(args)]
        if missing:
            return RunResult(FAILURE, f"{name} needs {missing[0]}=...", self.ctx.t, self.ctx.log)
        self.last_skill = skill = TP.Grounded(name, args, tuple(params.items())).make()
        res = self.run(skill, max_time)
        self.hand_back()
        self.state = TP.observe_state(self.ctx, self.state)
        if res.ok and spec.eff:
            self.state = TP.apply(spec, self.state, dict(args))
        return res

    def run_grounded(self, g: TP.Grounded, max_time=120.0) -> RunResult:
        res = self.run(g.make(), max_time)
        self.hand_back()
        if res.ok:
            spec = g.spec
            self.state = TP.apply(spec, TP.observe_state(self.ctx, self.state), g.binding()) \
                if spec.eff else TP.observe_state(self.ctx, self.state)
        return res

    def run_mission(self, mission, max_time_per_step=120.0, allow_experimental=True) -> RunResult:
        """allow_experimental covers the steps the mission names; planned prerequisites never use one."""
        steps = TP.parse_mission(mission) if isinstance(mission, str) else list(mission)
        executed, recoveries = [], 0
        objects, places = list(self.ctx.objects), list(self.ctx.places)
        for step in steps:
            attempts = 0
            while True:
                self.state = TP.observe_state(self.ctx, self.state)
                if self.state.posture == "fallen":
                    if not self.recover or recoveries >= self.max_recoveries or not self._recover():
                        return RunResult(FAILURE, "could not recover from fall", self.ctx.t, self.ctx.log,
                                         recoveries, executed)
                    recoveries += 1
                    executed.append("recover")
                if step.action == "wait":
                    res = self.run(Wait(step.kwargs.get("seconds", 1.0)))
                    executed.append(step.text)
                    break
                why = TP.K.get(step.action).refusal(self.lock, allow_experimental)
                if why:
                    return RunResult(FAILURE, why, self.ctx.t, self.ctx.log, recoveries, executed)
                try:
                    pre = TP.step_prerequisites(step, self.state, objects, places, self.lock)
                except RuntimeError as e:
                    return RunResult(FAILURE, str(e), self.ctx.t, self.ctx.log, recoveries, executed)
                plan = pre + [step.goal_and_grounded(objects, places)]
                self.ctx.note(event="plan", step=step.text, plan=[g.label() for g in plan])
                failed = None
                for g in plan:
                    res = self.run_grounded(g, max_time_per_step)
                    executed.append(g.label())
                    if not res.ok:
                        failed = res
                        break
                if failed is None:
                    break
                attempts += 1
                if failed.status == "fell" and self.recover and attempts <= 2:
                    continue                      # loop: observe -> recover -> replan -> retry this step
                return RunResult(FAILURE, f"{step.text}: {failed.status} ({failed.reason})", self.ctx.t,
                                 self.ctx.log, recoveries, executed)
        return RunResult(SUCCESS, None, self.ctx.t, self.ctx.log, recoveries, executed)

    def achieve(self, goal: TP.Goal, max_time_per_step=120.0, allow_experimental=False) -> RunResult:
        """Goal-directed: plan the whole chain with A*, execute, replan after falls."""
        executed, recoveries = [], 0
        for _ in range(self.max_recoveries + 1):
            self.state = TP.observe_state(self.ctx, self.state)
            if goal.satisfied(self.state):
                return RunResult(SUCCESS, None, self.ctx.t, self.ctx.log, recoveries, executed)
            plan = TP.make_plan(self.state, goal, list(self.ctx.objects), list(self.ctx.places), self.lock,
                                allow_experimental=allow_experimental)
            if plan is None:
                return RunResult(FAILURE, f"no plan from {self.state}", self.ctx.t, self.ctx.log, recoveries,
                                 executed)
            self.ctx.note(event="plan", goal=str(goal), plan=[g.label() for g in plan])
            for g in plan:
                res = self.run_grounded(g, max_time_per_step)
                executed.append(g.label())
                if not res.ok:
                    if res.status == "fell":
                        recoveries += 1
                    break
            else:
                continue
        self.state = TP.observe_state(self.ctx, self.state)
        st = SUCCESS if goal.satisfied(self.state) else FAILURE
        return RunResult(st, None if st == SUCCESS else "retries exhausted", self.ctx.t, self.ctx.log,
                         recoveries, executed)

