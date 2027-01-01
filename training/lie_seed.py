"""Initialize the lie-down actor with the supported rest trajectory before PPO.

The actor remains an ordinary 65-input MLP. Bound the residual features
so the first policy update can learn feedback without amplifying the
phase input. The initial open-loop motion is for simulation only.
"""

import argparse
from pathlib import Path

import torch
from mjlab_microduck import layout
from torch.nn import functional as F

from nav.sim import DEFAULT_POSE_MOUTH
from .gestures import LIE_POSE, LIE_SEED_UNITS, lie_blend

# Size of the hidden features that enter the output layer. Adam moves each
# weight by about one learning rate per step, whatever the feature size. At
# full size the basis reaches 11 and 20 updates moved a joint 0.17 rad.
FEATURE_SCALE = .25


def initialize(actor):
    """Fit a smooth phase-only reference using the existing ELU layers."""
    phase_col = layout.OBS["twist"][0]
    mu = actor["obs_normalizer._mean"][0, phase_col]
    sigma = actor["obs_normalizer._std"][0, phase_col]
    if not (torch.isfinite(mu) and sigma > 0.1):
        raise ValueError("Invalid phase normalization")
    x = torch.linspace(-1, 1, 2001, dtype=torch.double)
    phase = x.acos() / (2 * torch.pi)
    target = lie_blend(phase)
    n = LIE_SEED_UNITS
    centers = torch.linspace(-.32, .66, n, dtype=x.dtype)
    gain = 6.
    # Keep the phase units near zero at the standing start.
    basis = 1 + F.elu(gain * (centers - x[:, None]))
    design = torch.column_stack((basis, torch.ones_like(x)))
    weights = torch.linalg.lstsq(design, target, driver="gelsd").solution
    if (design @ weights - target).abs().max() > .005:
        raise ValueError("Inaccurate reference")
    delta = torch.tensor(LIE_POSE) - torch.as_tensor(DEFAULT_POSE_MOUTH)
    for i in (0, 2, 4):
        w, b = actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"]
        if i:
            w[n:, :n].zero_()
        # Layer 2 also shrinks the residual features that reach the output.
        w[n:].renorm_(2, 0, .6 * (FEATURE_SCALE if i == 2 else 1.))
        b[n:].zero_()
        w[:n].zero_()
        if i == 0:
            w[:n, phase_col] = -gain * (sigma + .01)
            b[:n] = gain * (centers - mu)
        else:
            gain_i = FEATURE_SCALE if i == 2 else 1.
            w[:n, :n] = gain_i * torch.eye(n)
            b[:n].fill_(gain_i if i == 2 else 0.)
    out = actor["mlp.6.weight"]
    out.zero_()
    out[:, :n] = delta[:, None] * weights[:-1] / FEATURE_SCALE
    actor["mlp.6.bias"][:] = delta * weights[-1]
    actor["distribution.std_param"].clamp_(min=.04, max=.07)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    if "lie_down" not in args.source.parts:
        cli.error("Expected a lie_down run directory")
    state = torch.load(args.source, map_location="cpu", weights_only=False)
    initialize(state["actor_state_dict"])
    # Old Adam moments would immediately undo the new output projection.
    state["optimizer_state_dict"]["state"].clear()
    for group in state["optimizer_state_dict"]["param_groups"]:
        group["lr"] = 1.e-5
    state.pop("grad_scaler_state_dict", None)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with args.dest.open("xb") as out:
        torch.save(state, out)


if __name__ == "__main__":
    main()
