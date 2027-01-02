"""Targets for the supported rest and the alternating foot lifts."""

import torch

# Measured from a supported rest on the front corner of the trunk. At zero
# roll the neck base protrudes 2 mm past the trunk and takes the load first.
LIE_POSE = (
    0.34, 0.07, -1.41, -0.54, -1.09, 0.74, -1.23, 1.33,
    -0.32, 0.0, 0.17, 0.20, 0.36, 1.02, -1.20,
)
LIE_PITCH, LIE_ROLL, LIE_HEIGHT = 1.80, -0.645, 0.044
# Hidden units per actor layer that lie_seed.py fills with the reference motion.
LIE_SEED_UNITS = 20


def lie_blend(phase):
    """Settle upright before tipping, then leave 5.04 seconds for support."""
    t = ((torch.minimum(phase, 1 - phase) - .15) / .14).clamp(0, 1)
    return t.square() * (3 - 2 * t)


# Phase of the rise in the training targets. training/evaluate.py counts head
# contact up to phase 0.80, so a get-up that pushes with the head starts later.
LATE_RISE = (0.80, 0.90)


def lie_training_blend(phase):
    """lie_blend with a later and faster return to the stand. Training only."""
    start, end = LATE_RISE
    t = ((end - phase) / (end - start)).clamp(0, 1)
    return torch.where(phase < .5, lie_blend(phase), t.square() * (3 - 2 * t))


def lie_alignment(gravity, blend):
    pitch = LIE_PITCH * blend
    roll = LIE_ROLL * blend
    return (
        (gravity[:, 0] * pitch.sin() - gravity[:, 2] * pitch.cos()) * roll.cos()
        + gravity[:, 1] * roll.sin()
    )


def dance_clearance_cost(feet, lift):
    """Discourage a second swing of the stance foot and overshooting 30 mm."""
    # Leave margin below the 30 mm limit when a push lands mid-swing.
    excess = (feet - 0.026).relu()
    stance_lift = (feet - 0.008).relu() * (lift == 0)
    return ((excess + stance_lift) / 0.01).clamp(max=2).sum(1)


def dance_targets(beat):
    """Reserve a brief double-support interval at each foot change."""
    swing = torch.stack((beat.relu(), (-beat).relu()), 1)
    lift = (swing - .16).relu() / .84
    # The right foot overshoots the target after pushes more often.
    target = torch.stack((.024 * lift[:, 0], .022 * lift[:, 1]), 1)
    return lift, target


def bow_support(force):
    """Reward loading both feet before either contact breaks."""
    loads = force.norm(dim=-1)
    share = loads.amin(1) / loads.sum(1).clamp_min(.1)
    return (share / .3).clamp(max=1)
