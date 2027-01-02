"""Explicit entry point for the person running PPO."""

import os
import sys


def set_fast_defaults(task):
    """Turn on the switches of fast_ppo.py on every platform. An explicit 0 or 1 wins.

    mjlab already sets cuDNN benchmark mode and TF32. turn_fast stays in FP32: FP16 gave NaN losses at update 5048.
    """
    for name in ("FUSED", "FP16", "COMPILE"):
        os.environ.setdefault(f"DUCK_PPO_{name}", "0" if (name, task) == ("FP16", "turn_fast") else "1")


def main():
    from .tasks import register, SKILLS

    if len(sys.argv) < 2 or sys.argv[1] not in SKILLS:
        raise SystemExit("Choose one task: " + ", ".join(SKILLS))
    set_fast_defaults(sys.argv[1])
    register()
    from mjlab.scripts.train import main as train

    train()


if __name__ == "__main__":
    main()
