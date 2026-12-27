"""Skills: uniform wrappers around everything the executor can run.

    BehaviorSkill   a heuristic Behavior on its base policy (behaviors.py)
    PolicySkill     an episodic learned policy: kick_left/right, ground pick, roulade (and new trained ones)
    PostureSkill    sit / stand via the posture-flag sitstand policy
    RecoverSkill    get up from a fall (velstand v8 / alpha_stand)
    GotoSkill       planner + MPPI follower to a pose, via the existing NavFSM
    LocalizeSkill   stop-and-look until the fiducial localiser converges (NavFSM 'localize' state)
    KickSkill       NavFSM 'kick' task (plan, stage, run-in, kick)

Each skill: start(ctx) -> None; tick(ctx) -> (np.ndarray(13) command, status).
Policy switching uses Sim.switch_policy (settle + target-continuous hand-off), so skills chain safely.
"""
from __future__ import annotations

import math

import numpy as np

from . import commands as C
from .base import FAILURE, RUNNING, SUCCESS, Behavior, Ctx, wrap

UPRIGHT_TILT = math.radians(15)
STAND_HEIGHT_OK = 0.09


def _height(gt):
    h = getattr(gt, "height", None)
    return float(h) if h is not None else float(gt.pos3[2])


def is_upright(gt) -> bool:
    return (not gt.fallen) and gt.tilt_rad < UPRIGHT_TILT and _height(gt) >= STAND_HEIGHT_OK


class Skill:
    name = "skill"
    policy: str | None = None
    tolerates_fall = False      # True: the executor does not abort on a transient fall (skill checks itself)

    def start(self, ctx: Ctx):
        self.t0 = ctx.t
        self.reason = None

    def tick(self, ctx: Ctx):
        raise NotImplementedError

    def fail(self, reason):
        self.reason = reason
        return FAILURE

    def stop(self, ctx: Ctx):
        pass

    def __repr__(self):
        return f"{type(self).__name__}({self.name})"


def ensure_policy(sim, key) -> bool:
    """Switch to `key` if needed (settle-then-switch). False on hand-off timeout."""
    if key is None or sim.policy_key == key:
        return True
    ok = sim.switch_policy(key)
    if not ok:
        sim.force_switch(key)      # robot never settled (e.g. walking on a slope): switch with continuous targets
    return True


class BehaviorSkill(Skill):
    def __init__(self, behavior: Behavior, policy: str | None = None):
        self.behavior = behavior
        self.policy = policy if policy is not None else behavior.policy
        self.name = behavior.name

    def start(self, ctx):
        super().start(ctx)
        ensure_policy(ctx.sim, self.policy)
        for ch in self.behavior.channels:
            if not C.supports(ctx.sim.policy_key, ch):
                raise ValueError(f"{self.name}: policy {ctx.sim.policy_key} has no {ch} command")
        self.behavior.start(ctx)

    def tick(self, ctx):
        part, st = self.behavior.tick(ctx)
        if st == FAILURE:
            self.reason = self.behavior.reason
        return part.to_array(), st


class PolicySkill(Skill):
    """Run an episodic learned policy until Sim.skill_done (its duration / phase end), then hand
    back to `back_to` and settle. Success = upright after settling + optional postcondition(ctx, info)."""

    tolerates_fall = True

    def __init__(self, key, back_to="velstand", mirror=False, settle_s=1.0, postcondition=None,
                 name=None, pre=None, handoff="settle"):
        self.key, self.back_to, self.mirror, self.settle_s = key, back_to, mirror, float(settle_s)
        self.handoff = handoff
        self.postcondition, self.pre = postcondition, pre
        self.name = name or key
        self.policy = key

    def start(self, ctx):
        super().start(ctx)
        self.info = {}
        if self.pre is not None:
            self.pre(ctx, self.info)
        sim = ctx.sim
        if self.mirror:
            from ..skills import KickSpec, activate_kick_policy
            ok = activate_kick_policy(sim, KickSpec(self.name, self.key, "left", True))
        elif self.handoff == "force_if_settled" and sim.is_settled():
            sim.force_switch(self.key)      # already still: skip the settle loop (it can nudge a ball at the foot)
            ok = True
        else:
            ok = sim.switch_policy(self.key)
        self.phase = "run" if ok else "fail"
        if not ok:
            self.reason = "handoff_timeout"
        self.t_run = ctx.t

    def tick(self, ctx):
        sim, z = ctx.sim, C.empty()
        if self.phase == "fail":
            return z, FAILURE
        if self.phase == "run":
            if sim.skill_done or ctx.t - self.t_run > 8.0:
                sim.force_switch(self.back_to)
                self.phase, self.t_settle = "settle", ctx.t
            return z, RUNNING
        if ctx.t - self.t_settle < self.settle_s:
            return z, RUNNING
        if not is_upright(ctx.gt):
            return z, self.fail("fell_during_skill")
        if self.postcondition is not None and not self.postcondition(ctx, self.info):
            return z, self.fail("postcondition")
        return z, SUCCESS


class PostureSkill(Skill):
    """Sit (flag 1) or stand (flag 0) with the sitstand policy, then optionally hand back to `back_to`."""

    def __init__(self, target="sit", key="sitstand", back_to="velstand", hold_s=None):
        assert target in ("sit", "stand")
        self.target, self.key, self.back_to = target, key, back_to
        self.hold_s = hold_s
        self.name = target
        self.policy = key

    def start(self, ctx):
        super().start(ctx)
        sim = ctx.sim
        if sim.policy_key != self.key:
            if self.target == "stand":
                sim.force_switch(self.key)    # already sitting on some other policy: take over directly
            else:
                ensure_policy(sim, self.key)
        ramp = float(sim.policy_entry.get("ramp_s", 2.0))
        self.duration = self.hold_s if self.hold_s is not None else ramp + 1.5
        self.t_cmd = ctx.t

    def tick(self, ctx):
        # The deployment runtime ramps the posture flag over ramp_s (policies manifest: sitstand ramp_s 2.0).
        ramp = float(ctx.sim.policy_entry.get("ramp_s", 2.0)) if ctx.sim.policy_key == self.key else 2.0
        a = min(1.0, (ctx.t - self.t_cmd) / max(ramp, 1e-6))
        flag = a if self.target == "sit" else 1.0 - a
        cmd = C.empty()
        cmd[0] = flag
        elapsed = ctx.t - self.t_cmd
        if elapsed < self.duration:
            return cmd, RUNNING
        gt = ctx.gt
        if gt.fallen:
            return cmd, self.fail("fell")
        h = _height(gt)
        if self.target == "sit":
            ok = h < 0.085 and gt.tilt_rad < math.radians(35)
            if ok:
                return cmd, SUCCESS
            return cmd, RUNNING if elapsed < self.duration + 3.0 else self.fail(f"not_seated(h={h:.3f})")
        if self.back_to:
            ensure_policy(ctx.sim, self.back_to)
        return cmd, SUCCESS if is_upright(ctx.gt) else self.fail("not_standing")


class RecoverSkill(Skill):
    """Get up from a fall. velstand (Pollen v8) stood up from 3/3 front and 3/3 back falls in ~1 s on the
    skill-morphology Sim; alpha_stand also 6/6; the user's atlantis_standup_* 0/6 (tools probe, 2026-12-21)."""
    name = "recover"
    tolerates_fall = True

    def __init__(self, keys=("velstand", "stand"), max_time_s=6.0):
        self.keys, self.max_time_s = list(keys), float(max_time_s)

    def start(self, ctx):
        super().start(ctx)
        self.i = 0
        ctx.sim.force_switch(self.keys[0])
        self.t_try, self.hold = ctx.t, 0
        self.policy = self.keys[0]

    def tick(self, ctx):
        if is_upright(ctx.gt):
            self.hold += 1
            if self.hold >= 25:
                if ctx.sim.policy_key != "velstand":
                    ctx.sim.switch_policy("velstand")
                return C.empty(), SUCCESS
        else:
            self.hold = 0
        if ctx.t - self.t_try > self.max_time_s:
            self.i += 1
            if self.i >= len(self.keys):
                return C.empty(), self.fail("recovery_failed")
            ctx.sim.force_switch(self.keys[self.i])
            self.t_try = ctx.t
        return C.empty(), RUNNING


class _FSMSkill(Skill):
    """Base for skills that delegate to nav.fsm.NavFSM (planner + follower + localizer)."""
    policy = None

    def _fsm(self, ctx):
        if ctx.nav is None:
            raise RuntimeError(f"{self.name} needs ctx.nav (a NavStack)")
        return ctx.nav.make_fsm(ctx)

    def tick(self, ctx):
        cmd, state = self.fsm.tick(ctx.gt)
        out = C.empty()
        out[:3] = cmd[:3]
        if state == "done":
            return out, SUCCESS
        if state == "fail":
            return out, self.fail(self.fsm.reason)
        return out, RUNNING

    def stop(self, ctx):
        close = getattr(self.fsm.localizer, "close", None)
        if close:
            close()


class GotoSkill(_FSMSkill):
    """Plan with the lattice planner and track with the follower to a named place or Pose2."""

    def __init__(self, place):
        self.place = place
        self.name = f"goto({place if isinstance(place, str) else tuple(np.round(place, 2))})"

    def start(self, ctx):
        super().start(ctx)
        ensure_policy(ctx.sim, ctx.nav.policy)
        goal = ctx.place(self.place)
        if goal[2] is None:
            p = ctx.pose
            goal = (goal[0], goal[1], math.atan2(goal[1] - p[1], goal[0] - p[0]))
        self.fsm = self._fsm(ctx)
        self.fsm.start(goal, task="nav")


class ApproachSkill(GotoSkill):
    """Goto a pose `standoff` m short of an object, facing it (the planner's 'near' action)."""

    def __init__(self, obj, standoff=0.25):
        self.obj, self.standoff = obj, float(standoff)
        self.name = f"approach({obj})"

    def start(self, ctx):
        o = ctx.object_xy(self.obj)
        p = ctx.pose
        d = o - p[:2]
        n = float(np.linalg.norm(d))
        u = d / n if n > 1e-6 else np.array([math.cos(p[2]), math.sin(p[2])])
        g = o - u * self.standoff
        self.place = (float(g[0]), float(g[1]), math.atan2(u[1], u[0]))
        super().start(ctx)


class LocalizeSkill(_FSMSkill):
    """Stop and look until the fiducial localiser converges: the NavFSM 'localize' state, with the
    learned+fiducial localiser (the mode that enables it).

    prior: (x, y, theta) estimate to start from (default: ground truth, as GotoSkill does).
    p0_pos / p0_head: 1-sigma uncertainty of that estimate [m, rad]."""
    name = "localize"

    def __init__(self, prior=None, p0_pos=0.10, p0_head=math.radians(10), seed=0):
        self.prior, self.p0_pos, self.p0_head, self.seed = prior, float(p0_pos), float(p0_head), int(seed)

    def start(self, ctx):
        super().start(ctx)
        if ctx.nav is None:
            raise RuntimeError(f"{self.name} needs ctx.nav (a NavStack)")
        ensure_policy(ctx.sim, ctx.nav.policy)
        self.fsm = ctx.nav.make_fsm(ctx, mode="learned+fiducial", prior=self.prior, seed=self.seed,
                                    p0_pos=self.p0_pos, p0_head=self.p0_head)
        pose = self.fsm.localizer.pose.copy()
        self.fsm.start(tuple(pose), task="nav")
        self.fsm._begin_localization(pose)
        self._last_cmd = np.zeros(3)

    def tick(self, ctx):
        self.fsm.localizer.set_command(*self._last_cmd)     # learned odometry input; before fsm.tick
        cmd, state = self.fsm.tick(ctx.gt)
        out = C.empty()
        if state == "fail":
            return out, self.fail(self.fsm.reason)
        if self.fsm._converged(float(ctx.sim.t))[0]:
            return out, SUCCESS
        self._last_cmd = np.asarray(cmd, float)[:3].copy()
        out[:3] = self._last_cmd
        return out, RUNNING


class KickSkill(_FSMSkill):
    """Full nav kick: plan to a staging pose, straight run-in, hand-off to the kick policy (side chosen
    by the FSM, left = mirrored right kick when configured), settle."""

    def __init__(self, ball="ball", direction=0.0):
        self.ball, self.direction = ball, float(direction)
        self.name = f"kick({ball}@{math.degrees(self.direction):.0f}deg)"

    def start(self, ctx):
        super().start(ctx)
        ensure_policy(ctx.sim, ctx.nav.policy)
        self.fsm = self._fsm(ctx)
        obs = ctx.objects.get(self.ball)
        if obs is not None:
            self.fsm.target_observer = lambda: np.asarray(obs(), float)[:2]
            self.fsm.target_body = self.ball
        self.fsm.start(None, task="kick", target_xy=ctx.object_xy(self.ball), direction=self.direction)


def ball_moved(min_disp=0.10, name="ball"):
    """Postcondition factory for kicks: the ball moved at least min_disp."""
    def pre(ctx, info):
        info["ball0"] = ctx.object_xy(name).copy()

    def post(ctx, info):
        return float(np.linalg.norm(ctx.object_xy(name) - info["ball0"])) >= min_disp
    return pre, post


def kick_in_place(side="right", key=None, back_to="velstand", min_disp=0.10):
    """Kick a ball that is already at the foot (no approach). Left defaults to Pollen's left policy."""
    pre, post = ball_moved(min_disp)
    key = key or ("kick_right" if side == "right" else "kick_left")
    return PolicySkill(key, back_to=back_to, pre=pre, postcondition=post, name=f"kick_{side}",
                       handoff="force_if_settled")


def ground_pick(key="pick", back_to="velstand"):
    return PolicySkill(key, back_to=back_to, name="ground_pick")


def roulade(key="roulade", back_to="velstand"):
    return PolicySkill(key, back_to=back_to, settle_s=1.5, name="roulade")
