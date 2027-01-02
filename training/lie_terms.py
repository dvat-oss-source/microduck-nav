"""Training-only terms for lie_down: a slow descent, a rise and a stand.

Make the bank of settled prone states from a lie_down policy that reaches the rest:

    python -m training.lie_terms POLICY.onnx training/banks/rest.npz

The play=True configuration does not use this module.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply
from mjlab_microduck.tasks import mdp

from .gestures import LATE_RISE, LIE_HEIGHT

BANK = Path(__file__).resolve().parent / "banks" / "rest.npz"
FIELDS = ("root", "velocity", "q", "dq", "last", "previous")
STAND_Z = .115
RISE_PHASE, RISE_DEADLINE = LATE_RISE
STEPS_PER_SPEED = 5  # 0.1 s, the window of training/evaluate.py


def _trunk(env):
    """Trunk height above the env origin, tilt from vertical and cycle phase."""
    data = env.scene["robot"].data
    z = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
    return z, tilt, mdp._gp_phase(env, "twist")


class descent_speed_cost:
    """Squared excess of the downward trunk speed, as training/evaluate.py measures it."""

    def __init__(self, cfg, env):
        self.z = torch.zeros(env.num_envs, STEPS_PER_SPEED, device=env.device)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        self.count[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env, limit, rise_scale=1.):
        z, _, phase = _trunk(env)
        speed = (self.z[:, 0] - z) / (STEPS_PER_SPEED * env.step_dt)
        speed = torch.where(self.count >= STEPS_PER_SPEED, speed, 0.)
        self.z = torch.cat((self.z[:, 1:], z[:, None]), 1)
        # Fill the window after a reset so no old height enters the next speed.
        self.count += 1
        cost = ((speed - limit).relu() / .1).square().clamp(max=25)
        # A failed rise falls back. Charge less for it so PPO keeps trying.
        return torch.where(phase > RISE_PHASE, rise_scale, 1.) * cost


def rise_progress(env):
    """Trunk height and upright angle, only after the rise starts."""
    z, tilt, phase = _trunk(env)
    height = ((z - LIE_HEIGHT) / (STAND_Z - LIE_HEIGHT)).clamp(0, 1)
    upright = (1 - tilt / 2.).clamp(0, 1)
    # The evaluator declares a fall beyond 60 degrees at phase .90.
    # Reward clearing that angle before the deadline, even if still crouched.
    clearance = ((1.25 - tilt) / .4).clamp(0, 1)
    urgency = ((phase - RISE_PHASE) / (RISE_DEADLINE - RISE_PHASE)).clamp(0, 1)
    return (phase > RISE_PHASE) * (height + upright + urgency * clearance) / (2 + urgency)


def rise_roll_cost(env):
    """Reduce lateral tilt during recovery before the side-roll cutoff of 0.70."""
    phase = mdp._gp_phase(env, "twist")
    side = env.scene["robot"].data.projected_gravity_b[:, 1].abs()
    # The supported rest needs about 0.57. Begin centering only on the rise.
    progress = ((phase - RISE_PHASE) / (RISE_DEADLINE - RISE_PHASE)).clamp(0, 1)
    margin = .60 - .45 * progress
    return (phase > RISE_PHASE) * ((side - margin).relu() / .25).square().clamp(max=2.)


def cycle_end_stand(env):
    """A stable stand before the cycle end. The limits are 5 deg and 105 mm."""
    z, tilt, phase = _trunk(env)
    standing = torch.exp(-(tilt / .2).square()) * ((z - .08) / .025).clamp(0, 1)
    still = torch.exp(-env.scene["robot"].data.root_link_ang_vel_w.square().sum(1))
    return (phase >= .9) * standing * (.5 + .5 * still)


def prone_head_contact(env):
    """1 while the head carries load in the window that training/evaluate.py scores."""
    phase = mdp._gp_phase(env, "twist")
    force = env.scene["head_impact_contact"].data.force.sum(dim=1).norm(dim=-1)
    return ((phase >= .20) & (phase <= RISE_PHASE) & (force > 1.)).float()


class rise_assist:
    """Lift and right the trunk during the rise. A training aid, never in the test.

    Each environment has its own level. It drops by 0.1 when the robot stands at
    the cycle end and grows by 0.02 when it does not. The term returns zero.
    """

    def __init__(self, cfg, env):
        self.level = torch.ones(env.num_envs, device=env.device)
        self.last = torch.zeros(env.num_envs, device=env.device)
        robot = env.scene["robot"]
        self.body = robot.find_bodies("trunk_base")[0]
        self.weight = float(env.sim.mj_model.body_mass.sum()) * 9.81

    def __call__(self, env, force, torque):
        z, tilt, phase = _trunk(env)
        ended = (self.last >= RISE_PHASE) & (self.last < .98) & (phase >= .98)
        stood = (tilt < .17) & (z >= .105)
        change = torch.where(stood, -.1, .02)
        self.level = torch.where(ended, (self.level + change).clamp(0, 1), self.level)
        self.last = phase.clone()
        data = env.scene["robot"].data
        # Finish the rise without external support. Taper over 0.48 seconds
        # so the last 0.12 seconds before the fall check are unassisted.
        taper = ((RISE_DEADLINE - .01 - phase) / .04).clamp(0, 1)
        gain = self.level * (phase >= RISE_PHASE) * taper
        up = torch.zeros_like(data.root_link_pos_w)
        up[:, 2] = 1.
        righting = torch.linalg.cross(quat_apply(data.root_link_quat_w, up), up)
        torques = gain[:, None] * (torque * righting - .02 * data.root_link_ang_vel_w)
        env.scene["robot"].write_external_wrench_to_sim(
            (gain * force * self.weight)[:, None, None] * up[:, None],
            torques[:, None], body_ids=self.body)
        return torch.zeros_like(z)


def load(path, device):
    with np.load(path, allow_pickle=False) as src:
        data = {k: torch.tensor(src[k], device=device, dtype=torch.float32) for k in FIELDS}
    n = len(data["root"])
    if not n or any(len(v) != n or not torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid prone state bank")
    return data


class ProneStart:
    """Start a share of the episodes in a settled prone rest, just before the rise."""

    def __init__(self, cfg, env):
        self.env = env
        self.bank = load(cfg.params.get("bank", BANK), env.device)
        self.pending = None

    def __call__(self, env, env_ids, fraction, phases, bank=None):
        ids = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
        rows = torch.randint(len(self.bank["root"]), (len(ids),), device=env.device)
        state = {k: v[rows] for k, v in self.bank.items()}
        self.pending = ids, state, phases
        if not len(ids):
            return
        robot = env.scene["robot"]
        root = state["root"].clone()
        root[:, :3] += env.scene.env_origins[ids]
        robot.write_root_link_pose_to_sim(root, ids)
        robot.write_root_link_velocity_to_sim(state["velocity"], ids)
        robot.write_joint_state_to_sim(state["q"], state["dq"], env_ids=ids)

    def reset(self, env_ids=None):
        # Runs after the action and command resets, which clear actions and phase.
        if self.pending is None:
            return
        ids, state, (low, high) = self.pending
        self.pending = None
        if not len(ids):
            return
        env = self.env
        env.action_manager.action[ids] = state["last"]
        env.action_manager.prev_action[ids] = state["previous"]
        mdp.reset_action_history(env, ids)
        twist = env.command_manager.get_term("twist")
        phase = low + (high - low) * torch.rand(len(ids), device=env.device)
        twist._gp_phase[ids] = phase
        twist.vel_command_b[ids, 0] = torch.cos(2 * torch.pi * phase)
        twist.vel_command_b[ids, 1] = torch.sin(2 * torch.pi * phase)


def capture(model, path, envs=64, seed=3000):
    """Record supported prone states at phase 0.62 to 0.70 of the first cycle."""
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv

    from .evaluate import _found, _head_contact
    from .tasks import build

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    cfg, _ = build("lie_down", play=True)
    cfg.seed, cfg.scene.num_envs = seed, envs
    torch.manual_seed(seed)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    rows = {k: [] for k in FIELDS}
    try:
        robot, twist = env.scene["robot"], env.command_manager.get_term("twist")
        obs, _ = env.reset(seed=seed)
        lost = torch.zeros(envs, dtype=torch.bool)
        for _ in range(round(.70 * twist._period / env.step_dt)):
            x = obs["actor"].numpy().astype(np.float32)
            action = np.concatenate([session.run(None, {name: row[None]})[0] for row in x])
            obs, _, done, timeout, _ = env.step(torch.from_numpy(action))
            lost |= done | timeout
            phase = float(twist._gp_phase[0])
            if phase < .62 or env.common_step_counter % 5:
                continue
            g = robot.data.projected_gravity_b
            ok = (~lost & torch.from_numpy(_found(env, "belly", envs) > 0)
                  & ~torch.from_numpy(_head_contact(env, envs))
                  & (torch.atan2(g[:, 0], -g[:, 2]) >= np.radians(65)))
            root = robot.data.root_link_pose_w.clone()
            root[:, :3] -= env.scene.env_origins
            state = dict(root=root, velocity=robot.data.root_link_vel_w,
                         q=robot.data.joint_pos, dq=robot.data.joint_vel,
                         last=env.action_manager.action, previous=env.action_manager.prev_action)
            for key, value in state.items():
                rows[key].append(value[ok].numpy().copy())
    finally:
        env.close()
    data = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez_compressed(path, **data)
    load(path, "cpu")
    print(f"{len(data['root'])} states -> {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", type=Path)
    cli.add_argument("path", type=Path)
    capture(**vars(cli.parse_args()))
