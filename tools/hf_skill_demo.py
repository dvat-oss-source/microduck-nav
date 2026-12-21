"""Run an optional Hugging Face skill in the flat MuJoCo scene."""
import argparse
import json

from nav.hf_skills import SKILLS, evaluate, simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=SKILLS)
    parser.add_argument("--download", action="store_true", help="fetch pinned weights if missing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--support", choices=("left", "right"), default="right")
    parser.add_argument("--dynamics", choices=("infer", "training"), default="infer")
    args = parser.parse_args()
    sim = simulator(args.skill, args.download, args.dynamics)
    result = evaluate(sim, args.seed, args.support)
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
