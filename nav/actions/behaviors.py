"""Heuristic behaviours: closed-loop controllers that drive an existing learned base policy through
its command interface (twist / head_pose / body_pose). No new training needed.

Measured on nav.sim (flat, training dynamics, velstand, 1.5-2 s per command):
    head_yaw  +1.0 -> +0.95 rad (positive = look left)     head_roll +0.3 -> +0.23 rad
    head_pitch +0.5 -> mouth 2.4 cm lower (positive = look down); -0.5 -> 2.0 cm higher
    neck_pitch -0.8 -> mouth 1.2 cm forward, 1.8 cm lower (negative = head forward); +0.8 is not tracked
    body pitch +0.15 -> trunk 7.4 deg nose-down;  body roll +0.15 -> 7.6 deg roll

Locomotion   WalkVelocity, WalkDistance, Strafe, BackUp, TurnInPlace, TurnToward, Orbit, FollowTarget,
             Unstick, Stop
Gaze         LookAt, HeadScan, Nod, ShakeHead, TiltHead, HeadPose
Posture      Lean, Crouch, Bow
Expressive   Wiggle, Choreography (keyframed dance), Celebrate, Greet
Composite    PushBallTo (heuristic dribble), Parallel channel merging lives in chain.py
"""
from __future__ import annotations

import math

import numpy as np

from . import commands as C
from .base import CONTROL_DT, FAILURE, RUNNING, SUCCESS, Behavior, Ctx, world_to_trunk, wrap
from .commands import Partial

HEAD_HEIGHT = 0.20          # m, mouth_tip height at HOME (measured 0.209)
EYE_FORWARD = 0.075         # m, mouth_tip ahead of the trunk origin at HOME (measured 0.078)

# Locomotion limits inside the measured velstand envelope (vx -0.3..0.5, wz +-1.5).
VX_MAX, VX_MIN, VY_MAX, WZ_MAX = 0.30, -0.30, 0.30, 1.2
# velstand stands still for small commands (measured 3 s probes, flat): vx -0.15 -> 0 m, -0.3 -> -0.29 m;
# vy 0.15 -> 0 m, 0.3 -> 0.16 m; vx +0.2 walks. Commands below these magnitudes are a dead band.
DEADBAND = {"fwd": 0.20, "back": 0.28, "side": 0.28}


def _zero_twist():
    return np.zeros(3, dtype=np.float32)


# =============================================================================== locomotion
class Stop(Behavior):
    """Zero twist for `duration` s (velstand stands still at zero command)."""
    name = "stop"
    channels = frozenset({"twist"})

    def __init__(self, duration=0.5):
        self.duration = float(duration)

    def tick(self, ctx):
        done = self.elapsed(ctx) >= self.duration
        return Partial(twist=_zero_twist()), SUCCESS if done else RUNNING


class WalkVelocity(Behavior):
    """Open-loop constant body-frame velocity for `duration` seconds."""
    name = "walk_velocity"
    channels = frozenset({"twist"})

    def __init__(self, vx=0.0, vy=0.0, wz=0.0, duration=1.0):
        self.cmd = np.array([np.clip(vx, VX_MIN, VX_MAX), np.clip(vy, -VY_MAX, VY_MAX),
                             np.clip(wz, -WZ_MAX, WZ_MAX)], dtype=np.float32)
        self.duration = float(duration)

    def tick(self, ctx):
        if self.elapsed(ctx) >= self.duration:
            return Partial(twist=_zero_twist()), SUCCESS
        return Partial(twist=self.cmd), RUNNING


class TurnInPlace(Behavior):
    """Rotate by `angle` rad (relative) or to `heading` (absolute), closed loop on yaw."""
    name = "turn_in_place"
    channels = frozenset({"twist"})

    def __init__(self, angle=None, heading=None, tol=math.radians(8), kp=2.0, wz_max=WZ_MAX):
        if (angle is None) == (heading is None):
            raise ValueError("give exactly one of angle / heading")
        self.angle, self.heading, self.tol, self.kp = angle, heading, float(tol), float(kp)
        self.wz_max = float(wz_max)

    def start(self, ctx):
        super().start(ctx)
        self.target = float(self.heading) if self.heading is not None else wrap(ctx.pose[2] + float(self.angle))
        self.hold = 0
        self.timeout_s = 4.0 + abs(wrap(self.target - ctx.pose[2])) / 0.4

    def tick(self, ctx):
        err = wrap(self.target - ctx.pose[2])
        if abs(err) < self.tol:
            self.hold += 1
            if self.hold >= 10:
                return Partial(twist=_zero_twist()), SUCCESS
        else:
            self.hold = 0
        if self.elapsed(ctx) > self.timeout_s:
            return Partial(twist=_zero_twist()), self.fail("turn_timeout")
        wz = float(np.clip(self.kp * err, -self.wz_max, self.wz_max))
        if abs(wz) < 0.5 and abs(err) >= self.tol:      # below ~0.5 rad/s the gait barely turns
            wz = math.copysign(0.5, err)
        return Partial(twist=np.array([0.0, 0.0, wz], np.float32)), RUNNING


class TurnToward(TurnInPlace):
    """Turn in place to face an object or a point."""
    name = "turn_toward"

    def __init__(self, target, tol=math.radians(10)):
        self.target_ref = target
        super().__init__(heading=0.0, tol=tol)

    def start(self, ctx):
        xy = ctx.object_xy(self.target_ref)
        p = ctx.pose
        self.heading = math.atan2(xy[1] - p[1], xy[0] - p[0])
        super().start(ctx)


class WalkDistance(Behavior):
    """Walk `distance` m along a body-frame direction (deg; 0 forward, 90 left, 180 back),
    holding the start heading. Closed loop on position."""
    name = "walk_distance"
    channels = frozenset({"twist"})

    def __init__(self, distance, direction_deg=0.0, speed=0.2, tol=0.03, floor=None):
        self.floor = floor             # smallest command to use instead of DEADBAND (may exceed VX_MIN)
        self.distance, self.dir = float(distance), math.radians(direction_deg)
        self.speed, self.tol = float(speed), float(tol)

    def start(self, ctx):
        super().start(ctx)
        p = ctx.pose
        self.p0, self.yaw0 = p[:2].copy(), float(p[2])
        a = self.yaw0 + self.dir
        self.axis = np.array([math.cos(a), math.sin(a)])
        self.timeout_s = 5.0 + abs(self.distance) / max(0.03, 0.4 * self.speed)

    def tick(self, ctx):
        p = ctx.pose
        along = float((p[:2] - self.p0) @ self.axis)
        remaining = self.distance - along
        if remaining <= self.tol:
            return Partial(twist=_zero_twist()), SUCCESS
        if self.elapsed(ctx) > self.timeout_s:
            return Partial(twist=_zero_twist()), self.fail("walk_timeout")
        c, s = math.cos(p[2]), math.sin(p[2])
        u = np.array([c * self.axis[0] + s * self.axis[1], -s * self.axis[0] + c * self.axis[1]])
        kind = "fwd" if u[0] > 0.7 else "back" if u[0] < -0.7 else "side"
        v = max(self.floor or DEADBAND[kind], min(self.speed, 0.12 + 1.5 * remaining))
        vb = u * v
        wz = float(np.clip(1.5 * wrap(self.yaw0 - p[2]), -0.8, 0.8))
        lo = min(VX_MIN, -self.floor) if self.floor else VX_MIN
        cmd = np.array([np.clip(vb[0], lo, VX_MAX), np.clip(vb[1], -VY_MAX, VY_MAX), wz], np.float32)
        return Partial(twist=cmd), RUNNING


def Strafe(distance, speed=0.3):
    """Sidestep; positive distance = left."""
    return WalkDistance(abs(distance), 90.0 if distance >= 0 else -90.0, speed=speed)


def BackUp(distance=0.15, speed=0.35):
    """Backwards walking needs |vx| >= ~0.28 on the 14-joint model and 0.35 on the jaw model, where -0.3 does
    not move velstand: its dead band is wider going backwards."""
    return WalkDistance(abs(distance), 180.0, speed=speed, floor=0.35)


class Orbit(Behavior):
    """Circle around an object at `radius`, sweeping `angle` rad (positive = counter-clockwise),
    walking forward along the circle. Follow with TurnToward to face the object."""
    name = "orbit"
    channels = frozenset({"twist"})

    def __init__(self, target, radius=0.3, angle=math.pi, speed=0.2):
        self.target, self.radius, self.angle, self.speed = target, float(radius), float(angle), float(speed)

    def start(self, ctx):
        super().start(ctx)
        c = ctx.object_xy(self.target)
        p = ctx.pose
        self.phi0 = math.atan2(p[1] - c[1], p[0] - c[0])
        self.swept, self.last_phi = 0.0, self.phi0
        self.timeout_s = 10.0 + abs(self.angle) * self.radius / (0.4 * self.speed)

    def tick(self, ctx):
        c = ctx.object_xy(self.target)
        p = ctx.pose
        phi = math.atan2(p[1] - c[1], p[0] - c[0])
        self.swept += wrap(phi - self.last_phi)
        self.last_phi = phi
        if abs(self.swept) >= abs(self.angle):
            return Partial(twist=_zero_twist()), SUCCESS
        if self.elapsed(ctx) > self.timeout_s:
            return Partial(twist=_zero_twist()), self.fail("orbit_timeout")
        d = math.hypot(p[0] - c[0], p[1] - c[1])
        sign = 1.0 if self.angle >= 0 else -1.0
        # Walk forward along the circle (velstand's lateral gain is tiny, so no crab-walking):
        # heading = tangent, bent toward / away from the centre by the radius error.
        tangent = phi + sign * math.pi / 2
        radial_err = d - self.radius
        desired = tangent + sign * float(np.clip(2.5 * radial_err, -0.6, 0.6))
        wz = float(np.clip(sign * self.speed / max(self.radius, 0.1) + 2.0 * wrap(desired - p[2]), -WZ_MAX, WZ_MAX))
        return Partial(twist=np.array([self.speed, 0.0, wz], np.float32)), RUNNING


class FollowTarget(Behavior):
    """Keep `distance` m behind a (possibly moving) object, facing it. Runs until `duration`.

    Forward speed is PI on the range error. The integral term holds the command that a moving target needs:
    with P alone the robot stayed about 13 cm too far behind a target at 0.05 m/s (0.8 * 0.13 = 0.10 command,
    which velstand walks at about 0.05 m/s)."""
    name = "follow_target"
    channels = frozenset({"twist"})
    KI = 0.3                    # 1/s^2
    I_MAX = 0.12                # m/s, limit of the integral term
    I_ZONE = 0.2                # m, integrate only near the set distance (no wind-up during the run-up)

    def __init__(self, target, distance=0.35, duration=10.0):
        self.target, self.distance, self.duration = target, float(distance), float(duration)

    def start(self, ctx):
        super().start(ctx)
        self.integral = 0.0

    def tick(self, ctx):
        if self.elapsed(ctx) >= self.duration:
            return Partial(twist=_zero_twist()), SUCCESS
        c = ctx.object_xy(self.target)
        p = ctx.pose
        bx, by = world_to_trunk(p, c)
        bearing = math.atan2(by, bx)
        rng = math.hypot(bx, by)
        err = rng - self.distance
        vx = 0.0
        if abs(bearing) < 0.8:
            if abs(err) < self.I_ZONE:
                self.integral = float(np.clip(self.integral + self.KI * err * CONTROL_DT, -self.I_MAX, self.I_MAX))
            vx = float(np.clip(0.8 * err + self.integral, VX_MIN, VX_MAX))
        wz = float(np.clip(2.0 * bearing, -WZ_MAX, WZ_MAX))
        return Partial(twist=np.array([vx, 0.0, wz], np.float32)), RUNNING


class Unstick(Behavior):
    """Back off and turn away: the generic 'I am stuck' escape.

    velstand sometimes does not start its gait on a backward command (from the exact reset pose it stood with
    frozen joints for 6 s).  If the trunk has moved less than STALL_M after STALL_S of the back-off, the action
    commands zero twist for PAUSE_S and starts the back-off again.  The turn is relative to the heading at the start
    of the action, so the heading drift of the back-off and of the restarts does not add to it.

    The back-off stops up to WalkDistance's 3 cm tolerance short, so the default distance is 13 cm: at 12 cm one
    wall trial in 40 gained only 8.95 cm of clearance (limit 9)."""
    name = "unstick"
    channels = frozenset({"twist"})
    STALL_S, STALL_M, PAUSE_S, MAX_RESTARTS = 1.0, 0.01, 0.5, 2

    def __init__(self, back=0.13, turn=math.radians(60)):
        self.turn = float(turn)
        self.seq = [BackUp(back), TurnInPlace(angle=turn)]

    def start(self, ctx):
        super().start(ctx)
        self.i = 0
        self.seq[1] = TurnInPlace(heading=wrap(float(ctx.pose[2]) + self.turn))
        self.restarts, self.pause_until = 0, None
        self.seq[0].start(ctx)

    def tick(self, ctx):
        if self.pause_until is not None:
            if ctx.t < self.pause_until:
                return Partial(twist=_zero_twist()), RUNNING
            self.pause_until = None
            self.seq[0].start(ctx)
        back = self.seq[0]
        if (self.i == 0 and self.restarts < self.MAX_RESTARTS and back.elapsed(ctx) >= self.STALL_S
                and float(np.linalg.norm(ctx.pose[:2] - back.p0)) < self.STALL_M):
            self.restarts += 1
            self.pause_until = ctx.t + self.PAUSE_S
            return Partial(twist=_zero_twist()), RUNNING
        part, st = self.seq[self.i].tick(ctx)
        if st == FAILURE:
            return part, self.fail(self.seq[self.i].reason)
        if st == SUCCESS:
            self.i += 1
            if self.i == len(self.seq):
                return part, SUCCESS
            self.seq[self.i].start(ctx)
        return part, RUNNING


# =============================================================================== gaze (head channel)
class HeadPose(Behavior):
    """Hold a head pose for `duration` s (then succeed). Smoothly ramps to it."""
    name = "head_pose"
    channels = frozenset({"head"})

    def __init__(self, neck_pitch=0.0, head_pitch=0.0, head_yaw=0.0, head_roll=0.0, duration=1.0, ramp=0.4):
        self.target = C.head(neck_pitch, head_pitch, head_yaw, head_roll)
        self.duration, self.ramp = float(duration), float(ramp)

    def tick(self, ctx):
        a = min(1.0, self.elapsed(ctx) / max(self.ramp, 1e-6))
        st = SUCCESS if self.elapsed(ctx) >= self.duration else RUNNING
        return Partial(head=a * self.target), st


def look_angles(pose, target_xyz):
    """Head yaw / pitch (rad) that point the face at a world point (positive pitch = look down)."""
    tx, ty = world_to_trunk(pose, target_xyz[:2])
    tz = target_xyz[2] if len(target_xyz) > 2 else 0.0
    yaw = math.atan2(ty, tx - EYE_FORWARD)
    horiz = math.hypot(tx - EYE_FORWARD, ty)
    pitch_down = math.atan2(HEAD_HEIGHT - tz, max(horiz, 1e-3))
    return yaw, pitch_down


def gaze_command(yaw, pitch_down):
    """head_pitch carries the pitch; beyond 0.6 rad down the neck folds forward (negative neck_pitch),
    because positive neck_pitch is not tracked by velstand."""
    head_pitch = float(np.clip(pitch_down, -0.9, 0.6))
    neck = -max(0.0, pitch_down - 0.6)
    return C.head(neck_pitch=neck, head_pitch=head_pitch, head_yaw=yaw)


class LookAt(Behavior):
    """Point the head at an object / point and keep tracking it (works while walking).
    Runs for `duration` (None = forever, use inside Parallel)."""
    name = "look_at"
    channels = frozenset({"head"})

    def __init__(self, target, duration=2.0, z=0.0):
        self.target, self.duration, self.z = target, duration, float(z)

    def tick(self, ctx):
        xy = ctx.object_xy(self.target)
        yaw, pitch = look_angles(ctx.pose, (xy[0], xy[1], self.z))
        h = gaze_command(yaw, pitch)
        done = self.duration is not None and self.elapsed(ctx) >= self.duration
        return Partial(head=h), SUCCESS if done else RUNNING


class HeadScan(Behavior):
    """Sweep the head left-right (look around / search / localise). Sinusoid on head_yaw."""
    name = "head_scan"
    channels = frozenset({"head"})

    def __init__(self, amplitude=1.0, period=3.0, cycles=1.0, pitch=0.15):
        self.amp, self.period, self.cycles, self.pitch = float(amplitude), float(period), float(cycles), float(pitch)

    def tick(self, ctx):
        t = self.elapsed(ctx)
        if t >= self.cycles * self.period:
            return Partial(head=C.head()), SUCCESS
        yaw = self.amp * math.sin(2 * math.pi * t / self.period)
        return Partial(head=C.head(head_pitch=self.pitch, head_yaw=yaw)), RUNNING


class _Oscillate(Behavior):
    channels = frozenset({"head"})
    index, amp = 0, 0.3

    def __init__(self, times=2, amplitude=None, period=0.6):
        self.times, self.period = int(times), float(period)
        if amplitude is not None:
            self.amp = float(amplitude)

    def tick(self, ctx):
        t = self.elapsed(ctx)
        if t >= self.times * self.period:
            return Partial(head=C.head()), SUCCESS
        h = np.zeros(4, np.float32)
        h[self.index] = self.amp * math.sin(2 * math.pi * t / self.period)
        return Partial(head=C.clamp_head(h)), RUNNING


class Nod(_Oscillate):
    """'Yes': head_pitch oscillation."""
    name, index, amp = "nod", 1, 0.35


class ShakeHead(_Oscillate):
    """'No': head_yaw oscillation."""
    name, index, amp = "shake_head", 2, 0.5


class TiltHead(HeadPose):
    """Curious head tilt (head_roll)."""
    name = "tilt_head"

    def __init__(self, roll=0.22, duration=1.0):
        super().__init__(head_roll=roll, duration=duration)


# =============================================================================== posture (body channel)
class BodyPose(Behavior):
    """Hold a trunk pose (standing only; body_pose is standing-gated in training)."""
    name = "body_pose"
    channels = frozenset({"body", "twist"})

    def __init__(self, z=0.0, roll=0.0, pitch=0.0, duration=1.5, ramp=0.5):
        self.target = C.body(z=z, roll=roll, pitch=pitch)
        self.duration, self.ramp = float(duration), float(ramp)

    def tick(self, ctx):
        t = self.elapsed(ctx)
        # ramp in, hold, ramp out over the last `ramp` seconds so the next action starts from HOME
        a = min(1.0, t / self.ramp, max(0.0, (self.duration - t) / self.ramp))
        st = SUCCESS if t >= self.duration else RUNNING
        return Partial(body=a * self.target, twist=_zero_twist()), st


def Lean(roll=0.0, pitch=0.12, duration=1.5):
    return BodyPose(roll=roll, pitch=pitch, duration=duration)


class Crouch(Behavior):
    """Lower the trunk by `depth` m: hold the deep_squat policy at a partial phase, then return.

    velstand does not follow the body height command (0.1 mm for -22 mm), so the trunk is lowered with the trained
    squat.  Its phase is set directly (sim.policy_steps): ramp in, hold, ramp out.  deep_squat is a 65/15 policy,
    so the sim needs a model with a mouth joint.  On stop the sim goes back to velstand, before the phase can run
    on into the full squat."""
    name = "crouch"
    channels = frozenset()
    policy = "deep_squat"
    # held phase -> trunk drop [m], measured on flat, training dynamics (same on both jaw models)
    PHASE = (0.0, 0.075, 0.115, 0.145, 0.175, 0.195, 0.245, 0.295)
    DROP = (0.0, 0.0084, 0.0188, 0.0275, 0.0345, 0.0382, 0.0452, 0.0494)

    def __init__(self, depth=0.02, duration=1.5, ramp=0.5):
        self.phase = float(np.interp(abs(depth), self.DROP, self.PHASE))
        self.duration, self.ramp = float(duration), float(ramp)

    def tick(self, ctx):
        t = self.elapsed(ctx)
        a = max(0.0, min(1.0, t / self.ramp, (self.duration - t) / self.ramp))
        steps_per_period = float(ctx.sim.policy_entry["period_s"]) / CONTROL_DT
        ctx.sim.policy_steps = int(round(a * self.phase * steps_per_period))
        return Partial(), SUCCESS if t >= self.duration else RUNNING

    def stop(self, ctx):
        ctx.sim.force_switch("velstand")


class Bow(Behavior):
    """Greeting bow: trunk pitches forward while the neck folds, then returns."""
    name = "bow"
    channels = frozenset({"body", "head", "twist"})

    def __init__(self, depth=0.16, duration=2.0):
        self.depth, self.duration = float(depth), float(duration)

    def tick(self, ctx):
        t = self.elapsed(ctx)
        a = math.sin(math.pi * min(1.0, t / self.duration))
        st = SUCCESS if t >= self.duration else RUNNING
        return Partial(body=C.body(z=-0.01 * a, pitch=self.depth * a),
                       head=C.head(neck_pitch=-0.6 * a, head_pitch=0.35 * a),
                       twist=_zero_twist()), st


# =============================================================================== expressive
class Choreography(Behavior):
    """Keyframed dance. keyframes: [(t_s, {"twist": [...], "head": [...], "body": [...]}), ...];
    linear interpolation per channel between keyframes, holds the last frame until the end."""
    name = "choreography"
    policy = "velstand"

    def __init__(self, keyframes, name=None):
        self.keyframes = sorted(keyframes, key=lambda kf: kf[0])
        chans = set()
        for _, f in self.keyframes:
            chans |= set(f)
        self.channels = frozenset(chans)
        if name:
            self.name = name

    def _value(self, ch, t):
        pts = [(kt, np.asarray(f[ch], np.float32)) for kt, f in self.keyframes if ch in f]
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1e-6)
                return v0 + a * (v1 - v0)
        return pts[-1][1]

    def tick(self, ctx):
        t = self.elapsed(ctx)
        parts = {}
        for ch in self.channels:
            v = self._value(ch, t)
            parts[ch] = C.clamp_head(v) if ch == "head" else C.clamp_body(v) if ch == "body" else v
        st = SUCCESS if t >= self.keyframes[-1][0] else RUNNING
        return Partial(**parts), st


def Wiggle(times=3, period=0.8, roll=0.14):
    """Side-to-side trunk wiggle (body roll), head counter-rolls."""
    kfs = []
    for i in range(times):
        t = i * period
        kfs += [(t, {"body": [0, 0, 0, 0, 0, 0], "head": [0, 0, 0, 0], "twist": [0, 0, 0]}),
                (t + period / 4, {"body": [0, 0, 0, roll, 0, 0], "head": [0, 0, 0, -0.2], "twist": [0, 0, 0]}),
                (t + 3 * period / 4, {"body": [0, 0, 0, -roll, 0, 0], "head": [0, 0, 0, 0.2], "twist": [0, 0, 0]})]
    kfs.append((times * period, {"body": [0] * 6, "head": [0] * 4, "twist": [0, 0, 0]}))
    return Choreography(kfs, name="wiggle")


def Dance(bars=2):
    """A small routine: bob, look left/right, wiggle, spin a quarter turn each way."""
    z = [0, 0, 0, 0, 0, 0]
    kfs = []
    t = 0.0
    for _ in range(bars):
        kfs += [(t, {"body": z, "head": [0, 0, 0, 0], "twist": [0, 0, 0]}),
                (t + 0.5, {"body": [0, 0, -0.018, 0, 0.05, 0], "head": [-0.2, 0, 0.6, 0], "twist": [0, 0, 0]}),
                (t + 1.0, {"body": z, "head": [0, 0, 0, 0], "twist": [0, 0, 0]}),
                (t + 1.5, {"body": [0, 0, -0.018, 0, 0.05, 0], "head": [-0.2, 0, -0.6, 0], "twist": [0, 0, 0]}),
                (t + 2.0, {"body": [0, 0, 0, 0.12, 0, 0], "head": [0, 0, 0, -0.2], "twist": [0, 0, 0]}),
                (t + 2.5, {"body": [0, 0, 0, -0.12, 0, 0], "head": [0, 0, 0, 0.2], "twist": [0, 0, 0]}),
                (t + 3.0, {"body": z, "head": [0, 0, 0, 0], "twist": [0, 0, 1.0]}),
                (t + 4.5, {"body": z, "head": [0, 0, 0, 0], "twist": [0, 0, -1.0]}),
                (t + 6.0, {"body": z, "head": [0, 0, 0, 0], "twist": [0, 0, 0]})]
        t += 6.0
    return Choreography(kfs, name="dance")


def Celebrate():
    return Choreography([(0.0, {"head": [0, -0.3, 0, 0], "body": [0, 0, 0, 0, -0.08, 0], "twist": [0, 0, 0]}),
                         (0.4, {"head": [0, 0.3, 0, 0.2], "body": [0, 0, -0.015, 0.1, 0, 0], "twist": [0, 0, 0]}),
                         (0.8, {"head": [0, -0.3, 0, -0.2], "body": [0, 0, 0, -0.1, -0.05, 0], "twist": [0, 0, 0]}),
                         (1.2, {"head": [0, 0.3, 0, 0.2], "body": [0, 0, -0.015, 0.1, 0, 0], "twist": [0, 0, 0]}),
                         (1.6, {"head": [0, 0, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]})], name="celebrate")


def Greet():
    """Look up at a person, nod, bow."""
    return Choreography([(0.0, {"head": [0, 0, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]}),
                         (0.5, {"head": [0, -0.45, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]}),
                         (0.8, {"head": [0, -0.1, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]}),
                         (1.1, {"head": [0, -0.45, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]}),
                         (1.8, {"head": [-0.5, 0.35, 0, 0], "body": [0, 0, -0.01, 0, 0.15, 0], "twist": [0, 0, 0]}),
                         (2.6, {"head": [0, 0, 0, 0], "body": [0] * 6, "twist": [0, 0, 0]})], name="greet")


# =============================================================================== composite heuristics
def drive_to(pose, target_xy, final_heading=None, tol=0.06, yaw_tol=0.2, speed=0.22):
    """Forward-walking point controller (turn, then walk with heading correction, then align).
    Returns (twist, arrived_and_aligned)."""
    dx, dy = target_xy[0] - pose[0], target_xy[1] - pose[1]
    dist = math.hypot(dx, dy)
    if dist > tol:
        bearing = wrap(math.atan2(dy, dx) - pose[2])
        if abs(bearing) > 0.6:
            return np.array([0.0, 0.0, math.copysign(max(0.6, min(WZ_MAX, 2 * abs(bearing))), bearing)], np.float32), False
        return np.array([max(DEADBAND["fwd"], min(speed, 0.1 + dist)), 0.0, 2.0 * bearing], np.float32), False
    if final_heading is None:
        return np.zeros(3, np.float32), True
    err = wrap(final_heading - pose[2])
    if abs(err) <= yaw_tol:
        return np.zeros(3, np.float32), True
    return np.array([0.0, 0.0, math.copysign(max(0.5, min(WZ_MAX, 2 * abs(err))), err)], np.float32), False


class PushBallTo(Behavior):
    """Heuristic dribble: line up behind the ball on the ball->goal line, then walk through it with
    heading control; repeat until the ball is within `tol` of the goal. Blind policies can't see the
    ball, so this lives in the nav layer (GT or detector observation of the ball)."""
    name = "push_ball_to"
    channels = frozenset({"twist"})

    def __init__(self, ball="ball", goal=(0.0, 0.0), tol=0.15, standoff=0.20, max_time=90.0):
        self.ball, self.goal, self.tol, self.standoff = ball, np.asarray(goal, float), float(tol), float(standoff)
        self.timeout_s = float(max_time)

    def start(self, ctx):
        super().start(ctx)
        self.mode = "lineup"
        self.pushes = 0

    def tick(self, ctx):
        b = ctx.object_xy(self.ball)
        p = ctx.pose
        to_goal = self.goal - b
        dist_goal = float(np.linalg.norm(to_goal))
        if dist_goal <= self.tol:
            return Partial(twist=_zero_twist()), SUCCESS
        if self.elapsed(ctx) > self.timeout_s:
            return Partial(twist=_zero_twist()), self.fail("push_timeout")
        u = to_goal / max(dist_goal, 1e-6)
        n = np.array([-u[1], u[0]])
        push_heading = math.atan2(u[1], u[0])
        rel = p[:2] - b
        along, lateral = float(rel @ u), float(rel @ n)
        if self.mode == "push":
            if along > -0.02 and np.linalg.norm(rel) > 0.12 or abs(lateral) > 0.08 or along < -0.45:
                self.mode = "lineup"          # ball escaped sideways / was pushed far ahead
            else:
                desired = push_heading - float(np.clip(3.0 * lateral, -0.4, 0.4))
                wz = float(np.clip(2.0 * wrap(desired - p[2]), -0.8, 0.8))
                return Partial(twist=np.array([0.22, 0.0, wz], np.float32)), RUNNING
        # lineup: reach the stage point behind the ball, going around it if on the wrong side
        stage = b - u * self.standoff
        if along > -0.10 and np.linalg.norm(rel) < 0.35:
            side = n if lateral >= 0 else -n
            target = b + side * 0.28 - u * 0.24        # diagonal point behind the ball, clear of it
            twist, _ = drive_to(p, target, tol=0.05)
            return Partial(twist=twist), RUNNING
        twist, ready = drive_to(p, stage, push_heading, tol=0.05, yaw_tol=0.15)
        if ready:
            self.mode = "push"
            self.pushes += 1
        return Partial(twist=twist), RUNNING


REGISTRY = {
    "stop": Stop, "walk_velocity": WalkVelocity, "walk_distance": WalkDistance, "strafe": Strafe,
    "back_up": BackUp, "turn_in_place": TurnInPlace, "turn_toward": TurnToward, "orbit": Orbit,
    "follow_target": FollowTarget, "unstick": Unstick,
    "head_pose": HeadPose, "look_at": LookAt, "head_scan": HeadScan, "nod": Nod, "shake_head": ShakeHead,
    "tilt_head": TiltHead, "body_pose": BodyPose, "lean": Lean, "crouch": Crouch, "bow": Bow,
    "wiggle": Wiggle, "dance": Dance, "celebrate": Celebrate, "greet": Greet, "push_ball_to": PushBallTo,
}
