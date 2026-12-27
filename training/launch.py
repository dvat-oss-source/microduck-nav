"""Explicit entry point for the person running PPO."""

import sys


def main():
    from .tasks import register, SKILLS

    if len(sys.argv) < 2 or sys.argv[1] not in SKILLS:
        raise SystemExit("Choose one task: " + ", ".join(SKILLS))
    register()
    from mjlab.scripts.train import main as train

    train()


if __name__ == "__main__":
    main()
