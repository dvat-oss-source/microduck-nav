"""Chaining: behaviour-tree combinators over skills.

    Sequence(a, b, c)          run in order, fail fast
    Fallback(a, b)             try a, on failure try b (selector)
    Retry(a, n)                re-run a up to n times
    Parallel(primary, *extra)  run behaviours side by side, merged by command channel
                               (e.g. Goto + LookAt: walk the planned path while tracking the ball with the head)
    Loop(a, n)                 repeat n times (n=None: forever)
    Wait(s)                    stand still for s seconds
    Step(fn)                   one-shot python side effect (logging, spawning objects in sim, ...)

All nodes are Skills, so trees nest and the Executor treats them uniformly.
"""
from __future__ import annotations

import numpy as np

from . import commands as C
from .base import FAILURE, RUNNING, SUCCESS
from .behaviors import Stop
from .skills import BehaviorSkill, Skill


def as_skill(x) -> Skill:
    if isinstance(x, Skill):
        return x
    from .base import Behavior
    if isinstance(x, Behavior):
        return BehaviorSkill(x)
    raise TypeError(f"not a skill or behaviour: {x!r}")


class Sequence(Skill):
    def __init__(self, *children, name="sequence"):
        self.children = [as_skill(c) for c in children]
        self.name = name

    def start(self, ctx):
        super().start(ctx)
        self.i = 0
        if self.children:
            self.children[0].start(ctx)

    @property
    def current(self):
        return self.children[self.i] if self.i < len(self.children) else None

    @property
    def policy(self):
        c = self.current
        return getattr(c, "policy", None) if c is not None else None

    @property
    def tolerates_fall(self):
        return bool(getattr(self.current, "tolerates_fall", False))

    def tick(self, ctx):
        if not self.children:
            return C.empty(), SUCCESS
        cmd, st = self.children[self.i].tick(ctx)
        if st == FAILURE:
            self.children[self.i].stop(ctx)
            self.reason = f"{self.children[self.i].name}: {self.children[self.i].reason}"
            return cmd, FAILURE
        if st == SUCCESS:
            self.children[self.i].stop(ctx)
            ctx.note(event="done", skill=self.children[self.i].name)
            self.i += 1
            if self.i == len(self.children):
                return cmd, SUCCESS
            self.children[self.i].start(ctx)
            ctx.note(event="start", skill=self.children[self.i].name)
        return cmd, RUNNING


class Fallback(Skill):
    def __init__(self, *children, name="fallback"):
        self.children = [as_skill(c) for c in children]
        self.name = name

    def start(self, ctx):
        super().start(ctx)
        self.i = 0
        self.reasons = []
        self.children[0].start(ctx)

    def tick(self, ctx):
        cmd, st = self.children[self.i].tick(ctx)
        if st == SUCCESS:
            return cmd, SUCCESS
        if st == FAILURE:
            self.reasons.append(self.children[self.i].reason)
            self.children[self.i].stop(ctx)
            self.i += 1
            if self.i == len(self.children):
                self.reason = "; ".join(map(str, self.reasons))
                return cmd, FAILURE
            ctx.note(event="fallback", to=self.children[self.i].name)
            self.children[self.i].start(ctx)
        return cmd, RUNNING


class Retry(Skill):
    def __init__(self, child, times=2):
        self.child, self.times = as_skill(child), int(times)
        self.name = f"retry({self.child.name})"

    def start(self, ctx):
        super().start(ctx)
        self.n = 0
        self.child.start(ctx)

    def tick(self, ctx):
        cmd, st = self.child.tick(ctx)
        if st == FAILURE:
            self.n += 1
            if self.n > self.times:
                self.reason = self.child.reason
                return cmd, FAILURE
            ctx.note(event="retry", skill=self.child.name, attempt=self.n)
            self.child.start(ctx)
            return cmd, RUNNING
        return cmd, st


class Loop(Skill):
    def __init__(self, child, times=None):
        self.child, self.times = as_skill(child), times
        self.name = f"loop({self.child.name})"

    def start(self, ctx):
        super().start(ctx)
        self.n = 0
        self.child.start(ctx)

    def tick(self, ctx):
        cmd, st = self.child.tick(ctx)
        if st == FAILURE:
            self.reason = self.child.reason
            return cmd, FAILURE
        if st == SUCCESS:
            self.n += 1
            if self.times is not None and self.n >= self.times:
                return cmd, SUCCESS
            self.child.start(ctx)
        return cmd, RUNNING


class Parallel(Skill):
    """Primary decides completion; secondaries are behaviours on other channels, merged in.
    A secondary that finishes early simply stops contributing; a failing secondary is ignored
    unless strict=True."""

    def __init__(self, primary, *secondaries, strict=False):
        self.primary = as_skill(primary)
        self.secondaries = [as_skill(s) for s in secondaries]
        for s in self.secondaries:
            if not isinstance(s, BehaviorSkill):
                raise TypeError("Parallel secondaries must be behaviours (they share the primary's policy)")
        self.strict = strict
        self.name = "+".join([self.primary.name] + [s.name for s in self.secondaries])

    @property
    def policy(self):
        return getattr(self.primary, "policy", None)

    def start(self, ctx):
        super().start(ctx)
        self.primary.start(ctx)
        self.active = []
        for s in self.secondaries:
            s.behavior.start(ctx)               # no policy switch: run on the primary's policy
            self.active.append(s)

    def tick(self, ctx):
        cmd, st = self.primary.tick(ctx)
        still = []
        for s in self.active:
            if not all(C.supports(ctx.sim.policy_key, ch) for ch in s.behavior.channels):
                still.append(s)                 # primary is on a policy without that channel (e.g. mid-kick)
                continue
            part, sst = s.behavior.tick(ctx)
            if sst == FAILURE and self.strict:
                self.reason = f"{s.name}: {s.behavior.reason}"
                return cmd, FAILURE
            cmd = part.merged_into(cmd) if sst != FAILURE else cmd
            if sst == RUNNING:
                still.append(s)
        self.active = still
        if st == FAILURE:
            self.reason = self.primary.reason
        return cmd, st

    def stop(self, ctx):
        self.primary.stop(ctx)


def Wait(seconds=1.0):
    return BehaviorSkill(Stop(seconds))


class Step(Skill):
    """Instant python side effect; fn(ctx) may return False to fail."""

    def __init__(self, fn, name="step"):
        self.fn, self.name = fn, name

    def tick(self, ctx):
        ok = self.fn(ctx)
        return C.empty(), FAILURE if ok is False else SUCCESS
