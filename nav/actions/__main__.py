"""Run any catalog action by name in the simulator.

    python -m nav.actions list
    python -m nav.actions NAME [key=value ...] [--seed N] [--seeds N] [--no-experimental]

Examples: "bow_deep"; "walk_distance distance=0.4 policy=velocity_hard"; "goto place=office".
Needs $MICRODUCK_ROOT and $MICRODUCK_RL_ROOT (see README.md, "Skills").
"""
from __future__ import annotations

import argparse
import json
import sys

from .. import policies as pol
from . import catalog as K

TYPES = {"learned": "policy", "new_policy": "policy", "heuristic": "heuristic", "nav": "heuristic (nav)",
         "composite": "heuristic (chain)", "hardware": "hardware", "infeasible": "infeasible"}
# how to call each locked policy by name
POLICY_CALLS = {
    "walk": "walk_distance policy=walk", "velstand": "walk_distance, and most heuristics",
    "stand": "recover (second choice)", "sitstand": "sit, stand", "pick": "ground_pick",
    "kick_left": "kick_in_place side=left", "kick_right": "kick_in_place", "roulade": "roulade",
    "atlantis_walk": "goto; walk_distance policy=atlantis_walk",
    "atlantis_sitstand_flat": "sit key=atlantis_sitstand_flat",
    "atlantis_sitstand_rough": "sit key=atlantis_sitstand_rough",
    "atlantis_standup_flat": "recover keys=atlantis_standup_flat (0/6 in the 2026-12-21 probe)",
    "standup_rough": "recover keys=standup_rough (0/6 in the 2026-12-21 probe)",
    "atlantis_pick_flat": "ground_pick key=atlantis_pick_flat", "pick_user_20k": "ground_pick key=pick_user_20k",
    "roulade_user": "roulade key=roulade_user", "kick_right_user": "kick_in_place key=kick_right_user",
    **{k: f"walk_distance policy={k}" for k in
       ("atlantis_velstand_rough_wip", "velstand_flat", "velstand_rough", "velocity_hard")},
    "kick_from_walk": "kick_from_walk", "deep_squat": "deep_squat, crouch", "carry_walk": "carry_walk",
    "bow_deep": "bow_deep", "dance_steps": "dance_steps", "lie_down": "lie_down",
    "turn_fast": "turn_in_place_fast", "pick_from_walk": "pick_from_walk", "grasp_v2": "grasp",
    "grasp_v3": "grasp_v3",
}


def listing(lock) -> str:
    lines = [f"{'action':20s} {'type':18s} {'status':13s} callable"]
    for a in K.CATALOG:
        why = a.refusal(lock, True)
        lines.append(f"{a.name:20s} {TYPES[a.impl]:18s} {a.status_in(lock):13s} "
                     + ("yes" if why is None else "no: " + why.split(": ", 1)[1]))
    lines += ["", f"{'policy':28s} {'status':13s} call by name"]
    for key in lock:
        if key.startswith("_"):
            continue
        status = lock[key].get("status", "-")
        call = "no: rejected, it stands still" if status == "rejected" else POLICY_CALLS.get(key, "no action")
        lines.append(f"{key:28s} {status:13s} {call}")
    lines.append(f"{'multi_skill_distilled':28s} {'-':13s} no: failed its final check; not in the lock "
                 "(models/combined)")
    return "\n".join(lines)


def value(text: str):
    if "," in text:
        return tuple(value(t) for t in text.split(",") if t)
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nav.actions", description=__doc__.split("\n")[0])
    ap.add_argument("name", help='an action name, or "list"')
    ap.add_argument("params", nargs="*", help="key=value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="run this many seeds, from --seed")
    ap.add_argument("--no-experimental", action="store_true")
    a = ap.parse_args(argv)
    lock = pol.load_lock()
    if a.name == "list":
        print(listing(lock))
        return 0
    if a.name not in K.BY_NAME:
        print(f'no action {a.name!r}; "python -m nav.actions list" shows them')
        return 2
    why = K.get(a.name).refusal(lock, not a.no_experimental)
    if why:
        print(why)
        return 2
    from . import worlds
    kwargs = {k: value(v) for k, v in (p.split("=", 1) for p in a.params)}
    if isinstance(kwargs.get("keys"), str):
        kwargs["keys"] = (kwargs["keys"],)
    ok = True
    for seed in range(a.seed, a.seed + a.seeds):
        out = worlds.run(a.name, seed, **kwargs)
        ok &= out["success"]
        print(json.dumps(out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
