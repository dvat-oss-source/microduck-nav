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

from . import behaviors as B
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

    def stop(self, ctx):
        self.behavior.stop(ctx)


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


# ------------------------------------------------------------------------------ mouth-v1 (65/15) skills
def _pitch(gt):
    w, x, y, z = gt.quat / np.linalg.norm(gt.quat)
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - x * z))))


class MouthSkill(Skill):
    """One 65/15 skill policy on the jaw model: settle on velstand, change to the policy, run it for `seconds`
    (default: one phase period), change back to velstand, stand `settle_s`, then judge.

    Success = upright at the end and the skill's own measurement (`judge`). The limits are loose versions of the
    pass marks of training/reports/pass_marks.md: they show that the motion happened, not that it was accepted.
    A fall is reported as a failure after velstand has tried to get up."""
    tolerates_fall = True

    def __init__(self, key, seconds=None, settle_s=1.0, name=None):
        self.key, self.seconds, self.settle_s = key, seconds, float(settle_s)
        self.name = name or key
        self.policy = key

    def start(self, ctx):
        super().start(ctx)
        sim = ctx.sim
        self.m, self.recovery, self.phase = {}, None, "run"
        if not getattr(sim, "has_jaw", False):
            self.phase, self.reason = "fail", "needs_jaw_model"
            return
        ensure_policy(sim, "velstand")
        self.prepare(ctx)
        ensure_policy(sim, self.key)
        self.t_run = ctx.t
        gt = ctx.gt = sim.ground_truth()
        self.start_pos, self.start_h = gt.pos3.copy(), float(gt.height)
        if self.seconds is None:
            e = sim.policy_entry
            self.seconds = float(e["period_s"]) * float(e.get("end_phase", 1.0))

    def prepare(self, ctx):
        pass

    def observe(self, ctx):
        """Called on every tick of the skill; fill self.m."""

    def judge(self, ctx):
        """None for success, else the reason."""
        return None

    def _max(self, key, value):
        self.m[key] = max(self.m.get(key, value), value)

    def tick(self, ctx):
        sim, z = ctx.sim, C.empty()
        if self.phase == "fail":
            return z, FAILURE
        if self.phase == "run":
            self.observe(ctx)
            if ctx.t - self.t_run >= self.seconds - 1e-9:
                self.finish(ctx)
                sim.force_switch("velstand")
                self.phase, self.t_settle = "settle", ctx.t
            return z, RUNNING
        if self.phase == "settle":
            if ctx.t - self.t_settle < self.settle_s:
                return z, RUNNING
            if not is_upright(ctx.gt):
                self.recovery = RecoverSkill()
                self.recovery.start(ctx)
                self.phase = "recover"
                return z, RUNNING
            why = self.judge(ctx)
            return (z, SUCCESS) if why is None else (z, self.fail(why))
        cmd, st = self.recovery.tick(ctx)
        if st == RUNNING:
            return cmd, RUNNING
        return cmd, self.fail("fell_during_skill" if st == SUCCESS else "fell_and_did_not_get_up")

    def finish(self, ctx):
        pass


class BowDeep(MouthSkill):
    def __init__(self, key="bow_deep", **kw):
        super().__init__(key, **kw)

    def observe(self, ctx):
        self._max("pitch_deg", math.degrees(_pitch(ctx.gt)))

    def judge(self, ctx):
        return None if self.m["pitch_deg"] >= 18.0 else f"bow_too_small({self.m['pitch_deg']:.0f}deg)"


class DeepSquat(MouthSkill):
    def __init__(self, key="deep_squat", **kw):
        super().__init__(key, **kw)

    def observe(self, ctx):
        self._max("drop_mm", 1000 * (self.start_h - float(ctx.gt.height)))

    def judge(self, ctx):
        return None if self.m["drop_mm"] >= 35.0 else f"squat_too_small({self.m['drop_mm']:.0f}mm)"


class DanceSteps(MouthSkill):
    """Stepping dance, then 2 s on velstand: without the stand the next walk fell in about 8% of trials."""

    def __init__(self, key="dance_steps", seconds=6.0, settle_s=2.0, **kw):
        super().__init__(key, seconds=float(seconds), settle_s=settle_s, **kw)

    def observe(self, ctx):
        for side in ("left", "right"):
            z = float(ctx.sim.data.site(f"{side}_foot").xpos[2])
            lo = self.m.setdefault(f"{side}_z0", z)
            up = z - lo > 0.012
            if up and not self.m.get(f"{side}_up"):
                self.m[f"{side}_lifts"] = self.m.get(f"{side}_lifts", 0) + 1
            self.m[f"{side}_up"] = up

    def judge(self, ctx):
        lifts = min(self.m.get("left_lifts", 0), self.m.get("right_lifts", 0))
        return None if lifts >= 0.5 * self.seconds else f"too_few_steps({lifts})"


class LieDown(MouthSkill):
    def __init__(self, key="lie_down", **kw):
        super().__init__(key, **kw)

    def observe(self, ctx):
        if math.degrees(_pitch(ctx.gt)) >= 65.0:
            self.m["prone_s"] = self.m.get("prone_s", 0.0) + 0.02

    def judge(self, ctx):
        s = self.m.get("prone_s", 0.0)
        return None if s >= 3.0 else f"not_prone({s:.1f}s)"


class PickFromWalk(MouthSkill):
    """Walk, then change to the pick in mid-stride (how it was trained). No object is gripped."""

    def __init__(self, key="pick_from_walk", walk_s=1.5, vx=0.3, **kw):
        super().__init__(key, **kw)
        self.walk_s, self.vx = float(walk_s), float(vx)

    def prepare(self, ctx):
        sim = ctx.sim
        sim.force_switch("walk")
        for k in range(int((self.walk_s + 1.0) / 0.02)):
            gt, _ = sim.step(np.array([self.vx, 0.0, 0.0]))
            if k * 0.02 >= self.walk_s and gt.lin_vel_body[0] > 0.04 and gt.tilt_rad < 0.3:
                break
        sim.switch_policy(self.key, mode="midstride")

    def observe(self, ctx):
        z = float(ctx.sim.data.site("mouth_tip").xpos[2])
        self.m["mouth_mm"] = min(self.m.get("mouth_mm", 1e9), 1000 * z)

    def judge(self, ctx):
        return None if self.m["mouth_mm"] <= 35.0 else f"mouth_too_high({self.m['mouth_mm']:.0f}mm)"


class Grasp(MouthSkill):
    """Grasp policy. The object must be 12.5 cm straight ahead (+-1 cm); nothing steers the robot to it.
    Needs Sim(grasp_object=True). Success = the object is in the mouth and off the floor at the end."""

    def __init__(self, key="grasp_v2", seconds=8.0, **kw):       # the training episode: one 4 s period, then hold
        super().__init__(key, seconds=seconds, **kw)

    def prepare(self, ctx):
        ctx.sim.set_mouth(0.0)            # the mouth command of the training

    def finish(self, ctx):
        from ..sim import MOUTH_CLOSED
        ctx.sim.set_mouth(MOUTH_CLOSED)   # keep the jaw shut on what it holds

    def observe(self, ctx):
        if getattr(ctx.sim, "has_grip", False) and ctx.sim.holding():
            self.m["held_s"] = self.m.get("held_s", 0.0) + 0.02

    def judge(self, ctx):
        if not getattr(ctx.sim, "has_grip", False):
            return "no_grasp_object_in_this_sim"
        return None if ctx.sim.holding() else f"not_held(longest {self.m.get('held_s', 0.0):.1f}s)"


class KickFromWalk(MouthSkill):
    """Line up behind the ball, walk at it and change to the kick in mid-stride when the ball is 9 cm ahead of the
    right foot (the training start). Uses the true ball position, as the other ball actions do."""

    def __init__(self, ball="ball", direction=None, key="kick_from_walk", **kw):
        super().__init__(key, seconds=3.0, name=f"kick_from_walk({ball})", **kw)
        self.ball, self.direction = ball, direction

    def _rel(self, ctx, heading):
        """Ball position relative to the right foot: (along, left) in the heading frame."""
        d = ctx.object_xy(self.ball) - ctx.sim.data.site("right_foot").xpos[:2]
        c, s = math.cos(heading), math.sin(heading)
        return float(c * d[0] + s * d[1]), float(-s * d[0] + c * d[1])

    def prepare(self, ctx):
        sim = ctx.sim
        self.ball0 = ctx.object_xy(self.ball).copy()
        pose = sim.ground_truth().pose2
        h = self.direction if self.direction is not None else math.atan2(self.ball0[1] - pose[1],
                                                                        self.ball0[0] - pose[0])
        u = np.array([math.cos(h), math.sin(h)])
        left = np.array([-u[1], u[0]])
        stage = self.ball0 - 0.45 * u + 0.042 * left       # the right foot is 4.2 cm right of the trunk
        staged = False
        for _ in range(int(20.0 / 0.02)):         # velstand to the stage point, the training walker for the run-in
            gt = sim.ground_truth()
            if gt.fallen:
                break
            along, side = self._rel(ctx, h)
            if not staged:
                twist, staged = B.drive_to(gt.pose2, stage, h, tol=0.05, yaw_tol=0.12)
                if staged:
                    sim.force_switch("walk")
            else:
                if along <= 0.10 and gt.lin_vel_body[0] > 0.02:
                    break
                wz = float(np.clip(2.0 * wrap(h + np.clip(2.5 * side, -0.35, 0.35) - gt.pose2[2]), -0.8, 0.8))
                twist = np.array([0.3, 0.0, wz], np.float32)
            sim.step(twist)
        self.m["lineup_along_m"], self.m["lineup_side_m"] = self._rel(ctx, h)
        sim.switch_policy(self.key, mode="midstride")

    def judge(self, ctx):
        self.m["ball_m"] = float(np.linalg.norm(ctx.object_xy(self.ball) - self.ball0))
        return None if self.m["ball_m"] >= 0.30 else f"ball_moved_{self.m['ball_m']:.2f}m"


class CarryWalk(Skill):
    """Walk `distance` m at 0.15 m/s with the carry walker and the head pose it trained with."""

    def __init__(self, distance=0.5, vx=0.15, key="carry_walk"):
        self.distance, self.vx, self.key = float(distance), float(vx), key
        self.name, self.policy = "carry_walk", key

    def start(self, ctx):
        super().start(ctx)
        self.m = {}
        if not getattr(ctx.sim, "has_jaw", False):
            self.reason = "needs_jaw_model"
            return
        ensure_policy(ctx.sim, self.key)
        p = ctx.sim.ground_truth().pose2
        self.p0, self.yaw0, self.t_walk = p[:2].copy(), float(p[2]), ctx.t

    def tick(self, ctx):
        cmd = C.empty()
        if self.reason:
            return cmd, FAILURE
        d = ctx.pose[:2] - self.p0
        self.m["walked_m"] = float(d[0] * math.cos(self.yaw0) + d[1] * math.sin(self.yaw0))
        if self.m["walked_m"] >= self.distance:
            return cmd, SUCCESS
        if ctx.t - self.t_walk > 4.0 + self.distance / 0.08:
            return cmd, self.fail(f"walk_timeout({self.m['walked_m']:.2f}m)")
        cmd[0] = self.vx
        cmd[2] = float(np.clip(1.5 * wrap(self.yaw0 - ctx.pose[2]), -0.8, 0.8))
        cmd[3:7] = ctx.sim.policy_entry.get("head_pose", (0.0, 0.0, 0.0, 0.0))
        return cmd, RUNNING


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
    """Stand and look at the best markers of the surveyed map until the fiducial localiser converges.

    Every REPLAN_S the skill takes the camera azimuth whose markers (map + current estimate) reduce the estimator
    covariance the most, turns the head there, and turns the body in place when the head cannot reach it.
    Convergence is the NavFSM rule (data/convergence_threshold.json); the time limit is its look budget_s.
    The fixed NavFSM sweep (4 looks, +-1 rad) ends after about 7 s with position and yaw both above threshold.

    prior: (x, y, theta) estimate to start from (default: ground truth, as GotoSkill does).
    p0_pos / p0_head: 1-sigma uncertainty of that estimate [m, rad]."""
    name = "localize"
    REPLAN_S = 0.4
    HEAD_YAW_MAX = 1.0          # rad, head alone; beyond this the body turns too
    VIEW_HALF = 0.7             # fraction of half the horizontal field of view that counts as "in view"
    RANGE = (0.3, 3.0)          # m, marker distances worth looking at
    MAX_MISSES = 8              # camera frames aimed at a marker without a detection: it is hidden
    HORIZON_S = 2.0             # a view is judged by the covariance it gives after this time
    SLEW = 1.5                  # rad/s, time to move the camera to a view (head, or head and body)
    # px. The detector reads a marker about this much too tall, so ranges come out short (0.17 m at 3 m). Repeated
    # frames average the noise but not this, and the estimate converges on a wrong position. Measured on nav.sim
    # renders; a real camera needs its own value.
    RANGE_BIAS_PX = 0.7
    # rad. The filter's 5 deg default is about 100 times the bearing error of the renders, so the less exact ranges
    # steered the estimate and the position covariance fell too slowly for the time budget.
    SIGMA_BEARING = math.radians(1.0)

    def __init__(self, prior=None, p0_pos=0.10, p0_head=math.radians(10), seed=0):
        self.prior, self.p0_pos, self.p0_head, self.seed = prior, float(p0_pos), float(p0_head), int(seed)

    def start(self, ctx):
        super().start(ctx)
        if ctx.nav is None:
            raise RuntimeError(f"{self.name} needs ctx.nav (a NavStack)")
        ensure_policy(ctx.sim, ctx.nav.policy)
        self.fsm = ctx.nav.make_fsm(ctx, mode="learned+fiducial", prior=self.prior, seed=self.seed,
                                    p0_pos=self.p0_pos, p0_head=self.p0_head,
                                    range_bias_px=self.RANGE_BIAS_PX,
                                    sigma_bearing=self.SIGMA_BEARING)
        self.fsm.start(tuple(self.fsm.localizer.pose), task="nav")     # sets the map for the turn check
        self.fsm.localization_events.append(dict(t=ctx.t, event="localize_begin"))
        self._last_cmd = np.zeros(3)
        self._view, self._t_view, self._cam_ticks, self._misses = None, -math.inf, 0, {}
        from ..sim import NON_MOUTH
        home = ctx.sim.default_pose
        if getattr(ctx.sim, "has_jaw", False):
            home = home[NON_MOUTH]
        self._cam0 = self._camera_yaw(home)                     # head_camera looks backwards: about pi
        self._aimed = False

    def _camera_yaw(self, q):
        """Azimuth of the camera axis in the trunk frame for the joint angles q."""
        forward = -self.fsm.localizer.kin.camera_in_trunk(q)[1][:, 2]
        return math.atan2(forward[1], forward[0])

    def _line_of_sight(self, a, b):
        """No mapped obstacle between a and b.  The last 0.15 m is the wall that carries the marker."""
        v = b - a
        n = float(np.linalg.norm(v))
        s = np.arange(0.0, n - 0.15, 0.02)
        i, j = self.fsm.gridmap.world_to_cell(a[0] + v[0] / n * s, a[1] + v[1] / n * s)
        occ = self.fsm.gridmap.occ
        inside = (i >= 0) & (i < occ.shape[0]) & (j >= 0) & (j < occ.shape[1])
        return not occ[i[inside], j[inside]].any()

    def _visible(self, pose):
        """(marker, azimuth, distance) of the mapped markers that face the estimated position, with nothing
        mapped in between."""
        out = []
        for mk in self.fsm.localizer.camera.markers:
            v = mk.center[:2] - pose[:2]
            d = float(np.linalg.norm(v))
            if (self.RANGE[0] < d < self.RANGE[1] and float(-v @ mk.normal[:2]) / d > 0.35
                    and self._misses.get(mk.id, 0) < self.MAX_MISSES and self._line_of_sight(pose[:2], mk.center[:2])):
                out.append((mk, math.atan2(v[1], v[0]), d))
        return out

    def _choose_view(self, pose):
        """World azimuth for the camera: the smallest expected covariance HORIZON_S from now, relative to the
        convergence limits.  The time to turn there is lost to the camera.  One frame is not enough to compare
        views: late in the run it changes the covariance less than any fixed cost of turning, and the camera then
        stays on a poor marker."""
        from ..fsm import active_look_config
        loc = self.fsm.localizer
        lim = active_look_config()["convergence"]
        half = self.VIEW_HALF * math.atan2(loc.camera.W / 2, loc.camera.f)
        marks = self._visible(pose)
        views = [az for _, az, _ in marks]
        views += [a + 0.5 * wrap(b - a) for i, a in enumerate(views) for b in views[i + 1:]
                  if abs(wrap(b - a)) < 2 * half]
        now_az = pose[2] + self._camera_yaw(loc.last_sensor_frame.q) if loc.last_sensor_frame else pose[2] + self._cam0
        info0 = np.linalg.inv(np.array(loc.P, float))
        best, best_score = None, math.inf
        for view in [self._view, *views]:
            if view is None:
                continue
            frames = max(0.0, self.HORIZON_S - abs(wrap(view - now_az)) / self.SLEW) * loc.p.camera_hz
            info = info0.copy()
            for mk, az, d in marks:
                if abs(wrap(az - view)) > half:
                    continue
                c, s = math.cos(az), math.sin(az)
                J = np.array([[s / d, -c / d, -1.0], [-c, -s, 0.0]])          # bearing, range
                R = np.diag([loc.p.sigma_bearing ** 2, (loc.p.sigma_range_rel * d) ** 2])
                info += frames * J.T @ np.linalg.solve(R, J)
            P = np.linalg.inv(info)
            score = (float(np.trace(P[:2, :2])) / lim["xy_trace_m2"] + float(P[2, 2]) / lim["yaw_var_rad2"])
            if view == self._view:
                score *= 0.98                                                  # hysteresis
            if score < best_score:
                best, best_score = view, score
        return best

    def _count_misses(self, pose):
        loc = self.fsm.localizer
        if loc.n_cam_ticks == self._cam_ticks:
            return
        self._cam_ticks = loc.n_cam_ticks
        seen = {d.id for d in loc.last_dets}
        for mk, az, _ in self._visible(pose):
            if mk.id in seen:
                self._misses[mk.id] = 0
            elif self._view is not None and abs(wrap(az - self._view)) < 0.1 and self._aimed:
                self._misses[mk.id] = self._misses.get(mk.id, 0) + 1

    def tick(self, ctx):
        from ..fsm import active_look_config
        fsm, loc = self.fsm, self.fsm.localizer
        loc.set_command(*self._last_cmd)          # learned odometry input; before the update
        pose = loc.update(ctx.sim, gt_for_eval_only=ctx.gt)
        now = ctx.t
        fsm._note_fixes(now)
        fsm._localize_spent = now - self.t0
        out = C.empty()
        if fsm._converged(now)[0]:
            fsm.localization_events.append(dict(t=now, event="converged"))
            return out, SUCCESS
        if now - self.t0 >= active_look_config()["look"]["budget_s"]:
            fsm.localization_events.append(dict(t=now, event="localization_timeout"))
            return out, self.fail("localization_timeout")
        self._aimed = (self._view is not None
                       and abs(wrap(self._view - pose[2] - self._camera_yaw(loc.last_sensor_frame.q))) < 0.2)
        self._count_misses(pose)
        if now - self._t_view >= self.REPLAN_S:
            self._view, self._t_view = self._choose_view(pose), now
        # head angle that would put the camera on the view; nothing mapped in range: turn and search
        turn = 1.0 if self._view is None else wrap(self._view - pose[2] - self._cam0)
        out[3:7] = C.head(head_yaw=float(np.clip(turn, -self.HEAD_YAW_MAX, self.HEAD_YAW_MAX)))
        if (self._view is None or abs(turn) > 0.8 * self.HEAD_YAW_MAX) and fsm._turn_is_clear(pose):
            rot = fsm._rot_command(1 if turn > 0 else -1)
            if rot is not None:
                out[:3] = rot
        self._last_cmd = np.asarray(out[:3], float).copy()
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
