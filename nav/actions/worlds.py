"""A start scene for every catalog action, so that one command can run any of them by name in the simulator.

    executor, params = setup(name, seed)
    result = executor.run_action(name, **params)

The scene gives the action what its preconditions ask for (a ball, the grasp object, a seated or fallen robot).
"""
from __future__ import annotations

from functools import lru_cache

from . import behaviors as B
from . import skills as S
from .executor import Executor, NavStack

NAV_WALKER = "atlantis_walk"
MAX_TIME = {"patrol": 720.0, "explore": 720.0, "push_ball": 100.0, "kick": 60.0, "goto": 120.0}

_NAV = ("goto", "localize", "patrol", "explore")
_GRASP = ("grasp", "grasp_v3")
# action -> where the ball lies at the start (x, y)
_BALL = {"turn_toward": (0.8, 0.5), "look_at": (0.8, 0.5), "orbit": (0.3, 0.0), "follow": (0.8, 0.0),
         "push_ball": (0.6, 0.0), "kick_in_place": (0.5, 0.5), "ground_pick": (1.0, 1.0),
         "pick_from_walk": (1.0, 1.0), "kick_from_walk": (0.5, 0.0), "approach": (1.0, 0.3)}


def _kind(name):
    if name == "kick":
        return "kick"
    if name in _NAV:
        return "apartment"
    if name == "approach":
        return "nav_ball"
    if name in _GRASP:
        return "grasp"
    return "ball" if name in _BALL else "flat"


@lru_cache(maxsize=2)
def world(kind):
    """(sim, NavStack or None); built once and reset for each run."""
    from ..sim import Sim
    if kind == "kick":            # the contracts of the nav kick hold only on the benchmark ball and walk model
        from ..skills import benchmark_ball_sim
        sim = benchmark_ball_sim(NAV_WALKER)
        sim.reset(0, start_pose=(0.0, 0.0, 0.0), extra={"ball_xy": (1.5, 0.0)})
        return sim, NavStack(sim, NAV_WALKER)
    scene = "apartment" if kind == "apartment" else "flat"
    sim = Sim(scene, "velstand", dynamics="training", robot="allcollisions",
              ball=kind in ("ball", "nav_ball"), grasp_object=kind == "grasp", record=False)
    sim.reset(0)
    return sim, NavStack(sim, NAV_WALKER) if kind in ("apartment", "nav_ball") else None


def setup(name, seed=0):
    """(Executor, the parameters the action needs here)."""
    kind = _kind(name)
    sim, nav = world(kind)
    ball_xy = _BALL.get(name, (1.2, 0.0) if name == "kick" else None)
    extra = {"policy": "velstand" if kind != "kick" else NAV_WALKER}
    if sim.ball_qadr is not None:
        extra["ball_xy"] = ball_xy or (5.0, 5.0)
    sim.reset(seed, start_pose=None if kind == "apartment" else (0.0, 0.0, 0.0), extra=extra)
    objects = {}
    if sim.ball_qadr is not None:
        objects["ball"] = lambda: sim.ball_pos()[:2].copy()
    if kind == "grasp":
        objects["object"] = lambda: sim.object_pos()[:2].copy()
    ex = Executor(sim, objects=objects, places=nav.room_places() if nav else None, nav=nav)

    params = {}
    spec_params = {"goto": {"place": "corridor"}, "grasp": {"object": "object"}, "grasp_v3": {"object": "object"}}
    params.update(spec_params.get(name, {}))
    from . import catalog as K
    if "object" in K.get(name).params and "object" not in params:
        params["object"] = "ball"
    if name == "push_ball":
        params["goal"] = (1.4, 0.3)
    if name == "stand":
        ex.run(S.PostureSkill("sit"))
    elif name == "recover":
        from ..skills import make_fallen
        make_fallen(sim, ("front", "back")[seed % 2], seed, stand_policy="velstand")
        ex.ctx.gt = sim.ground_truth()
    elif name == "kick_in_place":
        from ..mirror import kick_ball_target
        from .base import trunk_to_world
        ex.run(S.BehaviorSkill(B.Stop(1.0)))
        sim.place_ball(*trunk_to_world(ex.ctx.gt.pose2, kick_ball_target("right")))
    return ex, params


def run(name, seed=0, allow_experimental=True, walk_after=True, **overrides):
    """Set up, run by name, then walk again. Returns a dict with what happened."""
    from . import catalog as K
    ex, params = setup(name, seed)
    params.update(overrides)
    t0 = ex.ctx.t
    res = ex.run_action(name, allow_experimental=allow_experimental,
                        max_time=MAX_TIME.get(name, 60.0), **params)
    gt = ex.sim.ground_truth()
    out = dict(action=name, seed=seed, status=res.status, reason=res.reason, success=res.ok,
               fell=bool(gt.fallen or res.status == "fell" or "fell" in str(res.reason)),
               time_s=round(float(res.t - t0), 1), walk_after=None,
               values={k: round(float(v), 3) for k, v in getattr(getattr(ex, "last_skill", None), "m", {}).items()
                       if not k.endswith(("_z0", "_up"))})
    if walk_after:
        if gt.height < 0.085 and not gt.fallen:
            ex.run_action("stand")
        if not ex.sim.ground_truth().fallen:
            after = ex.run(S.BehaviorSkill(B.WalkDistance(0.2, speed=0.25), policy="velstand"), max_time=20.0)
            out["walk_after"] = bool(after.ok)
    return out
