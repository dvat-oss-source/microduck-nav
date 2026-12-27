"""MicroDuck task factories. Importing this module never starts a runner."""

import math
from copy import deepcopy

import torch
import mjlab_microduck.tasks as base
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.tasks.registry import register_mjlab_task, list_tasks

PERIOD = dict(lie_down=12.0, deep_squat=4.0, bow_deep=4.0, dance_steps=1.2)
SKILLS = (
    "turn_fast",
    "kick_from_walk",
    "carry_walk",
    "pick_from_walk",
    *PERIOD,
    "grasp_v2",
    "grasp_v3",
)


def reward(fn, weight, **params):
    return RewardTermCfg(func=fn, weight=weight, params=params)


TURN_TAU = 0.5  # s, time constant of the net-turn filters
TURN_STILL = 0.2  # rad/s, below this |command| net_yaw_progress pays nothing


class _NetTurn:
    """Base for the turn_fast rewards that score the NET yaw over about 0.5 s.

    The instantaneous yaw rewards let the policy twist at the commanded rate for
    0.4 s, snap back at 5 to 10 rad/s for 0.1 s, and still pay about half the
    maximum while the net heading change is near zero. A first-order low-pass
    with tau = TURN_TAU removes that cycle, so only sustained yaw at the command
    pays. A 3 Hz stepping gait survives, since the filter attenuates it by about 10x.

    Each term keeps its own per-env filter state, starting at zero. The states
    are rebound, never edited in place, and reset() zeroes only the given envs.
    """

    def __init__(self, cfg, env):
        self.n = env.num_envs
        self.device = env.device
        self.decay = math.exp(-env.step_dt / TURN_TAU)
        self.err_f = torch.zeros(self.n, device=self.device)
        self.signed_f = torch.zeros(self.n, device=self.device)
        self.vxy_f = torch.zeros(self.n, 2, device=self.device)
        self.cmd_abs = torch.zeros(self.n, device=self.device)

    def reset(self, env_ids=None):
        keep = torch.ones(self.n, device=self.device)
        keep[slice(None) if env_ids is None else env_ids] = 0.0
        self.err_f = self.err_f * keep
        self.signed_f = self.signed_f * keep
        self.vxy_f = self.vxy_f * keep[:, None]

    def _update(self, env):
        d = env.scene["robot"].data
        cmd = env.command_manager.get_command("twist")[:, 2]
        yaw = d.root_link_ang_vel_w[:, 2]
        a = self.decay
        self.err_f = a * self.err_f + (1 - a) * (yaw - cmd)
        self.signed_f = a * self.signed_f + (1 - a) * (yaw * torch.sign(cmd))
        self.vxy_f = a * self.vxy_f + (1 - a) * d.root_link_lin_vel_w[:, :2]
        self.cmd_abs = cmd.abs()


class net_yaw_track(_NetTurn):
    def __call__(self, env):
        self._update(env)
        return torch.exp(-self.err_f.square() / 0.5)


class net_yaw_exact(_NetTurn):
    """A narrow copy of net_yaw_track. A 10% error at 1.57 rad/s costs 46% here and 5% there."""

    def __call__(self, env):
        self._update(env)
        return torch.exp(-self.err_f.square() / 0.04)


class net_pivot(_NetTurn):
    def __call__(self, env):
        self._update(env)
        return torch.exp(
            -self.err_f.square() / 0.25 - self.vxy_f.square().sum(1) / 0.0036
        )


class net_yaw_progress(_NetTurn):
    def __call__(self, env):
        self._update(env)
        # The value falls again above the command rate: a clamp at 1 made overshoot free.
        ratio = self.signed_f / self.cmd_abs.clamp_min(1e-6)
        progress = (1 - (ratio - 1).abs()).clamp(-1.0, 1.0)
        return torch.where(self.cmd_abs < TURN_STILL, torch.zeros_like(progress), progress)


def carry(env, asset_cfg):
    d = env.scene["robot"].data
    sid, bid = asset_cfg.site_ids[0], asset_cfg.body_ids[0]
    force = torch.zeros_like(d.site_pos_w[:, sid])
    force[:, 2] = -9.81 * env._mouth_payload_kg
    arm = d.site_pos_w[:, sid] - d.body_com_pos_w[:, bid]
    env.scene["robot"].write_external_wrench_to_sim(
        forces=force[:, None],
        torques=torch.cross(arm, force, dim=-1)[:, None],
        body_ids=[bid],
    )
    return d.site_ang_vel_w[:, sid].square().sum(1)


def velocity(skill, play):
    cfg = base.make_microduck_velocity_env_cfg(play=play)
    cmd = cfg.commands["twist"]
    if skill == "turn_fast":
        cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (-2.5, 2.5)
        cmd.rel_forward_envs = cmd.rel_heading_envs = 0.0
        cmd.rel_turn_in_place_envs = 0.8
        cmd.rel_standing_envs = 0.05
        cmd.resampling_time_range = (0.8, 2.0)
        cfg.curriculum.pop("standing_envs", None)
        cfg.rewards["track_angular_velocity"] = reward(net_yaw_track, 2.0)
        cfg.rewards["net_yaw_exact"] = reward(net_yaw_exact, 4.0)
        cfg.rewards["pivot"] = reward(net_pivot, 4.0)
        cfg.rewards["net_yaw_progress"] = reward(net_yaw_progress, 2.0)
        # The evaluator (play mode) pushes this often. Upstream trains with 3-6 s.
        cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
    else:
        cfg.events["payload"] = EventTermCfg(
            func=mdp.sample_mouth_payload, mode="reset"
        )
        cfg.rewards["carry"] = reward(
            carry,
            -0.04,
            asset_cfg=SceneEntityCfg(
                "robot", site_names=["mouth_tip"], body_names=["bottom_head_shell"]
            ),
        )
        cfg.curriculum.pop("head_pose_range", None)
        head = cfg.commands["head_pose"]
        head.ranges = ((0.0, 0.0), (-0.2, -0.2), (0.0, 0.0), (0.0, 0.0))
        head.zero_command_prob = 0.0
        cfg.commands["mouth"].zero_command_prob = 1.0
    return cfg, base.MicroduckRlCfg


class dance_still:
    """Up to 3 for no net motion of the trunk.

    The displacement is taken over exactly one beat period, so the side-to-side weight shift
    cancels. A low-passed velocity let a steady slide of 1.6 cm per beat hide in that sway.
    """

    def __init__(self, cfg, env):
        self.env = env
        self.n = round(PERIOD["dance_steps"] / env.step_dt)
        self.decay = math.exp(-1 / self.n)
        self.past = torch.zeros(self.n, env.num_envs, 2, device=env.device)
        self.start = torch.zeros(env.num_envs, 2, device=env.device)
        self.wz = torch.zeros(env.num_envs, device=env.device)
        self.k = 0

    def reset(self, env_ids=None):
        # Runs after the reset events, so qpos already holds the new pose.
        mask = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        mask[slice(None) if env_ids is None else env_ids] = True
        robot = self.env.scene["robot"]
        xy = self.env.sim.data.qpos[:, robot.indexing.free_joint_q_adr[:2]]
        self.start = torch.where(mask[:, None], xy, self.start)
        self.past = torch.where(mask[None, :, None], xy[None], self.past)
        self.wz = self.wz * ~mask

    def __call__(self, env):
        d = env.scene["robot"].data
        xy = d.root_link_pos_w[:, :2]
        beat = (xy - self.past[self.k]).norm(dim=1)
        self.past = self.past.clone()
        self.past[self.k] = xy
        self.k = (self.k + 1) % self.n
        self.wz = self.decay * self.wz + (1 - self.decay) * d.root_link_ang_vel_w[:, 2]
        return (
            (1 - beat / 0.02).clamp_min(-1.0)
            + torch.exp(-(xy - self.start).square().sum(1) / 0.03**2)
            + torch.exp(-self.wz.square() / 0.3**2)
        )


class hold_position:
    """exp(-(distance from the hand-off point / 2 cm)^2), only in the return of the pick.

    During the reach the trunk must move to balance the head, so the term is off there.
    """

    def __init__(self, cfg, env):
        self.env = env
        self.start = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        # Runs after the reset events, so qpos already holds the hand-off pose.
        mask = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        mask[slice(None) if env_ids is None else env_ids] = True
        robot = self.env.scene["robot"]
        xy = self.env.sim.data.qpos[:, robot.indexing.free_joint_q_adr[:2]]
        self.start = torch.where(mask[:, None], xy, self.start)

    def __call__(self, env):
        xy = env.scene["robot"].data.root_link_pos_w[:, :2]
        back = (mdp._gp_phase(env, "twist") > 0.6).float()
        return back * torch.exp(-(xy - self.start).square().sum(1) / 0.02**2)


def both_feet_grounded(env, sensor_name):
    """1 only when each foot touches the floor. `found` is a match count (0 to 4) per foot."""
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, 2)
    return (found > 0).all(1).float()


def bad_lie(env):
    """Supine (g_x < -0.5) or side lie (|g_y| > 0.7). Prone (g_x > 0) never fires."""
    g = env.scene["robot"].data.projected_gravity_b
    return (g[:, 0] < -0.5) | (g[:, 1].abs() > 0.7)


def gesture(env, skill, asset_cfg):
    robot = env.scene["robot"]
    d = robot.data
    phase = mdp._gp_phase(env, "twist")
    # Leave 5.52 s at the prone target, enough to measure a continuous 5 s hold.
    ramp = 0.27 if skill == "lie_down" else 0.33
    blend = torch.minimum(phase, 1 - phase).div(ramp).clamp(0, 1)
    blend = blend.square() * (3 - 2 * blend)
    z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    pitch = torch.zeros_like(z)
    height = torch.full_like(z, 0.115)
    bonus = torch.zeros_like(z)
    pose = mdp._servo_default_joint_pos(env, robot).clone()
    if skill == "dance_steps":
        beat = torch.sin(2 * torch.pi * phase)
        lift = torch.stack((beat.relu(), (-beat).relu()), 1)
        feet = d.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
        # found is a match count (0 to 4) per foot, so count > 0 is the contact flag.
        touch = (env.scene["feet_ground_contact"].data.found.reshape(-1, 2) > 0).float()
        # Reward the commanded swing foot only while the opposite foot supports it.
        # The old mean over both feet paid for standing on the support foot alone.
        support = touch.flip(1)
        tracking = torch.exp(-((feet - 0.024 * lift) / 0.012).square())
        bonus = 10 * (support * lift * tracking).sum(1)
        bonus += 4 * (support * lift * (1 - touch)).sum(1)
        bonus -= 3 * (touch * lift).sum(1)
        pose[:, layout.LEFT_LEG[3]] += 0.65 * lift[:, 0]
        pose[:, layout.RIGHT_LEG[3]] -= 0.65 * lift[:, 1]
    elif skill == "bow_deep":
        # 26 deg. The policy holds about 1.4 deg less than the target; the limit is 22-28 deg.
        pitch = 0.454 * blend
        pose[:, layout.NECK[0]] -= 0.8 * blend
        pose[:, layout.NECK[1]] += 0.4 * blend
    else:
        prone = skill == "lie_down"
        height -= (0.084 if prone else 0.05) * blend
        for leg, sign in [(layout.LEFT_LEG, 1), (layout.RIGHT_LEG, -1)]:
            for idx, target in zip(leg[2:], (-0.95, 1.4 if prone else 1.1, 0.12)):
                pose[:, idx] = pose[:, idx] * (1 - blend) + sign * target * blend
        if prone:
            pitch = 1.45 * blend
            pose[:, layout.NECK[0]] -= 0.75 * blend
            # found is a match count, so count > 0 is the contact flag.
            contact = (env.scene["belly"].data.found.flatten() > 0).float()
            head_force = env.scene["head_impact_contact"].data.force.sum(dim=1).norm(dim=-1)
            supported = contact * (head_force <= 1.0).float()
            bonus = -3 * contact * (1 - blend)
    g = d.projected_gravity_b
    alignment = g[:, 0] * pitch.sin() - g[:, 2] * pitch.cos()
    upright = alignment.clamp(0, 1)
    error = (mdp._servo_joint_pos(env, robot) - pose)[:, list(layout.NON_MOUTH)]
    still = torch.exp(-d.root_link_ang_vel_w.square().sum(1))
    sharpness = 60 if skill == "bow_deep" else 10
    score = (
        upright * 5 * torch.exp(-((z - height) / 0.018).square())
        + 6 * torch.exp(sharpness * (alignment - 1))
        + 3 * torch.exp(-4 * error.square().mean(1))
        + bonus
        + upright * still * (2 * blend - 1).abs()
    )
    if skill == "lie_down":
        # c08 matched the pitch while balancing on its feet 28 mm off the ground.
        # Pay full pose and stillness rewards at the hold only with belly support.
        # A broad, continuous height term guides exploration before first contact.
        approach = torch.exp(-((z - height) / 0.04).square())
        score = score * (1 - 0.8 * blend * (1 - supported))
        score += blend * upright * (6 * approach + 5 * supported * still)
    return score


def recover_after_kick(env, std, joint_indices, target_overrides):
    score = mdp.pose_target_match(
        env, std=std, joint_indices=joint_indices, target_overrides=target_overrides
    )
    return score * (env.episode_length_buf * env.step_dt >= 0.30)


def build(skill, play=False):
    if skill not in SKILLS:
        raise ValueError(skill)
    if skill in ("turn_fast", "carry_walk"):
        return velocity(skill, play)
    kick = skill == "kick_from_walk"
    cfg = (
        base.make_microduck_ball_kick_env_cfg
        if kick
        else base.make_microduck_ground_pick_env_cfg
    )(play=play)
    rl = base.MicroduckBallKickRlCfg if kick else base.MicroduckGroundPickRlCfg
    if not kick:
        cfg.commands["twist"].randomize_phase = False
    if skill.endswith("_from_walk"):
        from .handoff import Handoff

        ball = cfg.events.pop("reset_ball", None)
        cfg.events["handoff"] = EventTermCfg(func=Handoff, mode="reset")
        if ball:
            cfg.events["reset_ball"] = ball
            cfg.rewards["pose_stand_legs"].func = recover_after_kick
        if skill == "pick_from_walk":
            # With std 0.4 a 5 deg end lean cost almost nothing.
            cfg.rewards["return_upright"].params["std"] = 0.1
            cfg.rewards["hold_position"] = reward(hold_position, 4.0)
            # With std 0.10 a mouth at 35 mm still got 88%, so the policy stopped above the object.
            cfg.rewards["mouth_ground_proximity"].params["std"] = 0.04
            cfg.rewards["mouth_ground_proximity"].weight = 5.0
            cfg.rewards["head_impact_penalty"].weight = -5.0
        return cfg, rl
    cfg.events.pop("sample_mouth_payload", None)
    for key in (
        "mouth_payload_force",
        "mouth_ground_proximity",
        "mouth_perpendicular_to_ground",
    ):
        cfg.rewards.pop(key, None)
    if skill.startswith("grasp"):
        from .objects import configure

        configure(cfg, skill)
        return cfg, rl
    for key in (
        "ground_pick_return_pose_legs",
        "ground_pick_return_pose_neck",
        "return_upright",
        "neck_vel_descent",
        "soft_landing",
    ):
        cfg.rewards.pop(key, None)
    cfg.commands["twist"].period = PERIOD[skill]
    cfg.episode_length_s = PERIOD[skill] * 3
    if skill == "bow_deep":
        # The evaluator (play mode) pushes this often. Upstream trains with 3-6 s.
        cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
        # Upstream clamps the match count of both feet, so one flat foot paid the full value.
        cfg.rewards["feet_grounded"].func = both_feet_grounded
    if skill in ("dance_steps", "lie_down"):
        cfg.rewards.pop("feet_grounded")
        cfg.rewards.pop("feet_flat")
    if skill == "dance_steps":
        # Ground-pick's -2.0 action-rate cost prevented alternating leg swings.
        cfg.curriculum.pop("action_rate_weight")
        cfg.rewards["action_rate_l2"].weight = -0.5
        cfg.rewards["still"] = reward(dance_still, 4.0)
    if skill == "lie_down":
        cfg.scene.entities["robot"] = deepcopy(MICRODUCK_ALLCOLLISIONS_ROBOT_CFG)
        # Same hardening as upstream's sit/stand env: a prone body needs far more contacts than
        # the walking default (35). Dropped contacts let the trunk sink and produce NaNs.
        cfg.sim.nconmax = 200
        cfg.sim.contact_sensor_maxmatch = 500
        cfg.sim.mujoco.iterations = 30
        cfg.sim.mujoco.ls_iterations = 50
        cfg.terminations.pop("fell_over", None)
        cfg.terminations["bad_lie"] = TerminationTermCfg(func=bad_lie, time_out=False)
        cfg.rewards.pop("upright", None)
        cfg.scene.sensors += (
            ContactSensorCfg(
                name="belly",
                primary=ContactMatch(mode="body", pattern="trunk_base", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found",),
                reduce="maxforce",
                num_slots=1,
            ),
        )
    cfg.rewards["gesture"] = reward(
        gesture,
        1.0,
        skill=skill,
        asset_cfg=SceneEntityCfg("robot", site_names=["left_foot", "right_foot"]),
    )
    return cfg, rl


def register():
    from .fast_ppo import switches

    for skill in SKILLS:
        if skill in list_tasks():
            continue
        cfg, template = build(skill)
        agent = deepcopy(template)
        agent.experiment_name = skill
        agent.save_interval = 100
        if any(switches().values()):
            agent.algorithm.class_name = "training.fast_ppo:FastPPO"
        register_mjlab_task(
            skill, cfg, build(skill, True)[0], agent, base.MicroduckOnPolicyRunner
        )
