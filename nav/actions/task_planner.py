"""Symbolic task planner: chains catalog actions to reach a goal, inserting prerequisites.

    state = State(posture="sitting", at="hall")
    plan  = make_plan(state, Goal(facts={"kicked:ball"}, posture="sitting"), objects=["ball"], places=[...])
    -> [stand, approach(ball)?, kick(ball), sit]

A* over symbolic states; action cost = catalog cost_s. Only actions whose factory exists and whose
policies are in the lock are used, so new policies join the planner automatically once trained and locked.

Mission language (one step per ';' or newline), e.g.
    "goto kitchen; look_around; kick ball 90; sit; nod 3"
Each step is planned from the current symbolic state, so "sit; goto kitchen" inserts "stand".
"""
from __future__ import annotations

import heapq
import itertools
import math
import shlex
from dataclasses import dataclass, field, replace

import numpy as np

from . import catalog as K


@dataclass(frozen=True)
class State:
    posture: str = "standing"
    at: str | None = None
    near: str | None = None
    facts: frozenset = frozenset()

    def key(self):
        return (self.posture, self.at, self.near, self.facts)


@dataclass
class Goal:
    posture: str | None = None
    at: str | None = None
    near: str | None = None
    facts: set = field(default_factory=set)

    def satisfied(self, s: State) -> bool:
        return ((self.posture is None or s.posture == self.posture) and (self.at is None or s.at == self.at)
                and (self.near is None or s.near == self.near) and set(self.facts) <= s.facts)

    def distance(self, s: State) -> int:
        d = len(set(self.facts) - s.facts)
        d += int(self.posture is not None and s.posture != self.posture)
        d += int(self.at is not None and s.at != self.at)
        d += int(self.near is not None and s.near != self.near)
        return d


@dataclass(frozen=True)
class Grounded:
    spec_name: str
    args: tuple            # ((param_type, value), ...)
    kwargs: tuple = ()     # numeric / free parameters passed to the factory

    @property
    def spec(self):
        return K.get(self.spec_name)

    def binding(self):
        return {t: v for t, v in self.args}

    def label(self):
        a = [v for _, v in self.args] + [f"{k}={v}" for k, v in self.kwargs]
        return f"{self.spec_name}({', '.join(map(str, a))})" if a else self.spec_name

    def make(self):
        spec = self.spec
        kw = dict(self.kwargs)
        b = self.binding()
        if spec.name == "approach":
            from .skills import ApproachSkill
            return ApproachSkill(b["object"], **kw)
        if spec.factory is None:
            raise RuntimeError(f"{spec.name} has no executable factory yet ({spec.impl}, {spec.status})")
        for t in spec.params:
            kw[t] = b[t]
        return spec.factory(**kw)


def _sub(v, b):
    """Bind "$object" / "$place" (whole value, or inside a fact string like "kicked:$object")."""
    if isinstance(v, str) and "$" in v:
        if v.startswith("$") and v[1:] in b:
            return b[v[1:]]
        for k, val in b.items():
            v = v.replace("$" + k, str(val))
    return v


def applicable(spec: K.ActionSpec, s: State, b: dict) -> bool:
    for k, want in spec.pre.items():
        if k == "facts":
            if not {_sub(f, b) for f in want} <= s.facts:
                return False
            continue
        have = getattr(s, k)
        want = _sub(want, b) if not isinstance(want, tuple) else want
        if isinstance(want, tuple):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def apply(spec: K.ActionSpec, s: State, b: dict) -> State:
    facts = set(s.facts)
    upd = {}
    for k, v in spec.eff.items():
        if k == "add":
            facts |= {_sub(f, b) for f in v}
        elif k == "del":
            facts -= {_sub(f, b) for f in v}
        else:
            upd[k] = _sub(v, b)
    return replace(s, facts=frozenset(facts), **upd)


def domain(lock: dict | None = None, include=None, exclude=(), allow_experimental=False):
    """Catalog actions usable for planning (symbolic pre/eff and an executable factory). A plan the planner
    makes alone uses no experimental action unless allow_experimental is set."""
    out = []
    for a in K.CATALOG:
        if include is not None and a.name not in include:
            continue
        if a.name in exclude:
            continue
        if not allow_experimental and a.status_in(lock) == "experimental":
            continue
        if a.name == "approach" or a.available(lock):
            if a.pre or a.eff:
                out.append(a)
    return out


def ground(spec, objects, places):
    pools = {"object": list(objects), "place": list(places)}
    if not spec.params:
        yield ()
        return
    for combo in itertools.product(*[pools[t] for t in spec.params]):
        yield tuple(zip(spec.params, combo))


# Movement heuristics with side effects on 'at/near': used only for a goal that asks for their own fact.
MOVES = ("walk_velocity", "walk_distance", "strafe", "back_up", "turn_in_place", "unstick", "orbit", "follow",
         "push_ball", "walk_rough", "turn_in_place_fast")


def make_plan(start: State, goal: Goal, objects=(), places=(), lock=None, max_expansions=20000,
              include=None, exclude=None, allow_experimental=False):
    """A* plan (list of Grounded) or None. Movement heuristics with side effects on 'at/near' that the
    goal never asks for are excluded by default to keep plans short and deterministic."""
    if exclude is None:
        asked = {f.split(":")[0] for f in goal.facts}
        exclude = [n for n in MOVES if not asked & {f.split(":")[0] for f in K.get(n).eff.get("add", ())}]
    acts = domain(lock, include, exclude, allow_experimental)
    grounded = [(a, args) for a in acts for args in ground(a, objects, places)]
    tie = itertools.count()
    frontier = [(goal.distance(start), next(tie), 0.0, start, [])]
    seen = {start.key(): 0.0}
    n = 0
    while frontier and n < max_expansions:
        _, _, g, s, path = heapq.heappop(frontier)
        if goal.satisfied(s):
            return path
        n += 1
        for a, args in grounded:
            b = dict(args)
            if not applicable(a, s, b):
                continue
            s2 = apply(a, s, b)
            if s2.key() == s.key():
                continue
            g2 = g + a.cost_s
            if seen.get(s2.key(), math.inf) <= g2:
                continue
            seen[s2.key()] = g2
            heapq.heappush(frontier, (g2 + 2.0 * goal.distance(s2), next(tie), g2, s2,
                                      path + [Grounded(a.name, args)]))
    return None


# ------------------------------------------------------------------------------ state from the sim
def observe_state(ctx, prev: State | None = None, near_radius=0.35, at_radius=0.30) -> State:
    """Symbolic state from ground truth (posture from tilt/height; at/near from distances).
    Facts are carried over from `prev` (they record what was achieved)."""
    gt = ctx.gt
    h = float(getattr(gt, "height", gt.pos3[2]))
    if gt.fallen:
        posture = "fallen"
    elif h < 0.085:
        posture = "sitting"
    else:
        posture = "standing"
    p = np.asarray(gt.pose2, float)
    at = None
    for name, pl in ctx.places.items():
        if math.hypot(pl[0] - p[0], pl[1] - p[1]) <= at_radius:
            at = name
    near = None
    best = near_radius
    for name in ctx.objects:
        d = float(np.linalg.norm(ctx.object_xy(name) - p[:2]))
        if d <= best:
            near, best = name, d
    facts = prev.facts if prev is not None else frozenset()
    return State(posture, at, near, facts)


# ------------------------------------------------------------------------------ mission language
_ALIASES = {"turn": "turn_in_place", "look": "look_around", "scan": "look_around", "kick": "kick",
            "pick": "ground_pick",
            "get_up": "recover", "goto": "goto", "go": "goto", "dribble": "push_ball"}


@dataclass
class MissionStep:
    action: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    text: str = ""

    def goal_and_grounded(self, objects, places):
        spec = K.get(self.action)
        bind = list(zip(spec.params, self.args))
        g = Grounded(spec.name, tuple(bind), tuple(sorted(self.kwargs.items())))
        return g


def parse_mission(text: str) -> list[MissionStep]:
    """'goto kitchen; kick ball 90; nod times=3' -> steps. Numbers after the grounded params map to the
    action's main numeric parameter (kick: direction in deg; nod/shake: times; turn: angle in deg;
    walk_distance: distance m; wait: seconds); key=value pairs pass through."""
    steps = []
    for raw in text.replace("\n", ";").split(";"):
        raw = raw.strip()
        if not raw:
            continue
        toks = shlex.split(raw)
        name = _ALIASES.get(toks[0], toks[0])
        if name == "wait":
            steps.append(MissionStep("wait", (), {"seconds": float(toks[1]) if len(toks) > 1 else 1.0}, raw))
            continue
        spec = K.get(name)
        args, kwargs, rest = [], {}, toks[1:]
        for t in spec.params:
            if not rest:
                raise ValueError(f"{raw!r}: {name} needs a {t}")
            args.append(rest.pop(0))
        for tok in rest:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kwargs[k] = _num(v)
            else:
                kwargs.update(_positional(name, _num(tok)))
        steps.append(MissionStep(name, tuple(args), kwargs, raw))
    return steps


def _num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in str(v) else f
    except ValueError:
        return v


def _positional(name, v):
    if name == "kick":
        return {"direction": math.radians(float(v))}
    if name in ("nod", "shake_head", "wiggle"):
        return {"times": int(v)}
    if name == "turn_in_place":
        return {"angle": math.radians(float(v))}
    if name in ("walk_distance", "strafe", "back_up"):
        return {"distance": float(v)}
    if name == "dance":
        return {"bars": int(v)}
    raise ValueError(f"{name} takes no positional number ({v})")


def step_prerequisites(step: MissionStep, state: State, objects, places, lock=None):
    """Plan the actions needed to make `step` applicable from `state` (e.g. stand before goto)."""
    if step.action == "wait":
        return []
    spec = K.get(step.action)
    b = dict(zip(spec.params, step.args))
    if applicable(spec, state, b):
        return []
    want = Goal()
    for k, v in spec.pre.items():
        v = _sub(v, b) if not isinstance(v, tuple) else v
        if k == "facts":
            want.facts |= {_sub(f, b) for f in v}
        elif isinstance(v, tuple):
            if getattr(state, k) not in v:
                setattr(want, k, v[0])
        else:
            setattr(want, k, v)
    plan = make_plan(state, want, objects, places, lock)
    if plan is None:
        raise RuntimeError(f"cannot reach the preconditions of {step.text!r} from {state}")
    return plan
