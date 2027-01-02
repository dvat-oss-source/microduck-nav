"""Run a mission string on nav.sim and print the executed chain.

    $PY tools/run_mission.py "nod 2; bow; turn_in_place 90; walk_distance 0.3; dance 1"
    $PY tools/run_mission.py --scene apartment --nav "look_around; sit; goto corridor; nod 2"
    $PY tools/run_mission.py --scene apartment --nav --ball 3.0 0.0 \
        "localize; goto corridor; turn 90; bow_deep; goto office; kick_from_walk ball; dance_steps; goto corridor"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav.actions.executor import Executor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mission")
    ap.add_argument("--scene", default="flat")
    ap.add_argument("--nav", action="store_true", help="enable goto/approach via the planner + follower")
    ap.add_argument("--nav-policy", default="atlantis_walk")
    ap.add_argument("--ball", type=float, nargs=2, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-experimental", action="store_true", help="refuse experimental actions")
    a = ap.parse_args()
    start = None if a.scene == "apartment" else (0.0, 0.0, 0.0)
    ex = Executor.for_scene(a.scene, seed=a.seed, start_pose=start, ball=a.ball,
                            nav_policy=a.nav_policy if a.nav else None)
    if ex.ctx.places:
        print("places:", ", ".join(sorted(ex.ctx.places)))
    r = ex.run_mission(a.mission, allow_experimental=not a.no_experimental)
    fell = ex.sim.ground_truth().fallen
    print("executed:", " , ".join(r.executed), "| fallen at the end:", fell)
    for e in r.log:
        if e.get("event") == "plan":
            print(f"[{e['t']:6.1f}s] {e['step']!r:28s} -> {' , '.join(e['plan'])}")
    print(f"{r.status} after {r.t:.1f} s sim, {r.recoveries} recoveries" + (f" ({r.reason})" if r.reason else ""))
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
