"""Core types shared by behaviours, skills and the executor."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .commands import Partial

RUNNING, SUCCESS, FAILURE = "running", "success", "failure"
CONTROL_DT = 0.02


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def world_to_trunk(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = p[0] - pose[0], p[1] - pose[1]
    return (c * dx + s * dy, -s * dx + c * dy)


def trunk_to_world(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (pose[0] + c * p[0] - s * p[1], pose[1] + s * p[0] + c * p[1])


@dataclass
class Ctx:
    """What an action sees each 50 Hz tick.

    sim:      nav.sim.Sim (or a stub with .t, .policy_key, .step, .switch_policy, .force_switch)
    gt:       latest GroundTruth (evaluation / GT-mode control)
    estimate: optional callable () -> Pose2 estimate (localizer); defaults to gt.pose2
    objects:  name -> callable returning the object's current xy (GT observer or detector)
    places:   name -> (x, y, theta) named locations (rooms, home, docks)
    nav:      optional NavStack (planner / follower / localizer factory) for goto-type skills
    """
    sim: object
    gt: object = None
    estimate: Callable | None = None
    objects: dict = field(default_factory=dict)
    places: dict = field(default_factory=dict)
    nav: object = None
    log: list = field(default_factory=list)

    @property
    def t(self) -> float:
        return float(self.sim.t)

    @property
    def pose(self) -> np.ndarray:
        if self.estimate is not None:
            return np.asarray(self.estimate(), dtype=float)
        return np.asarray(self.gt.pose2, dtype=float)

    def object_xy(self, name):
        if isinstance(name, (tuple, list, np.ndarray)):
            return np.asarray(name, dtype=float)[:2]
        if name not in self.objects:
            raise KeyError(f"unknown object {name!r}; known: {sorted(self.objects)}")
        return np.asarray(self.objects[name](), dtype=float)[:2]

    def place(self, name):
        if isinstance(name, (tuple, list, np.ndarray)):
            p = list(name) + [None] * (3 - len(name))
            return tuple(p[:3])
        if name not in self.places:
            raise KeyError(f"unknown place {name!r}; known: {sorted(self.places)}")
        return tuple(self.places[name])

    def note(self, **kw):
        kw.setdefault("t", self.t)
        self.log.append(kw)


class Behavior:
    """A closed-loop action that emits a partial 13D command every tick.

    Subclasses set `channels` (which parts of the command they own) and `policy` (the learned base
    policy they drive; None = whatever runs now). `start` is called once, `tick` every 20 ms.
    """
    name = "behavior"
    channels: frozenset = frozenset()
    policy: str | None = "velstand"
    timeout_s: float = 30.0

    def start(self, ctx: Ctx):
        self.t0 = ctx.t
        self.reason = None

    def elapsed(self, ctx) -> float:
        return ctx.t - self.t0

    def tick(self, ctx: Ctx) -> tuple[Partial, str]:
        raise NotImplementedError

    def fail(self, reason):
        self.reason = reason
        return FAILURE

    def stop(self, ctx: Ctx):
        """Called when the behaviour ends or is pre-empted."""

    def __repr__(self):
        return f"{type(self).__name__}()"
