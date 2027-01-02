"""MicroDuck task factories. Importing this module never starts a runner."""

import math
from copy import deepcopy

import torch
from . import gestures, lie_terms
import mjlab_microduck.tasks as base
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
from mjlab.utils.lab_api.math import quat_apply_inverse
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


class turn_anchor:
    """Measure displacement from the first frame of each yaw command.

    A constant offset after a push disappears from filtered velocity. Keep
    penalizing it until the next command, even after yaw tracking recovers.
    """

    def __init__(self, cfg, env):
        self.origin = torch.zeros(env.num_envs, 2, device=env.device)
        self.command = torch.full((env.num_envs,), torch.nan, device=env.device)
        self.elapsed = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.command[slice(None) if env_ids is None else env_ids] = torch.nan

    def __call__(self, env):
        cmd = env.command_manager.get_command("twist")[:, 2]
        xy = env.scene["robot"].data.root_link_pos_w[:, :2]
        changed = cmd != self.command
        self.origin = torch.where(changed[:, None], xy, self.origin)
        self.elapsed = torch.where(changed, 0., self.elapsed + env.step_dt)
        self.command = cmd.clone()
        drift = (xy - self.origin).square().sum(1)
        score = 1 / (1 + drift / 0.02**2)
        # The first quarter turn must stay centered even after a reversal.
        # Later recovery cannot undo displacement at that point.
        angle = self.elapsed * cmd.abs()
        near_quarter = (1 - (angle - math.pi / 2).abs() / 0.85).relu()
        return score - 1.5 * near_quarter * (1 - score)


# A push displaces the trunk by about dv * sqrt(height / g), so every extra cm of height costs drift.
# Walking height (0.105) lost the drift limit; a 0.073 crouch fell at the walker hand-back.
TURN_HEIGHT_FLOOR = 0.090  # m


def turn_height(env):
    """Keep the trunk high enough for the walker to take over mid-stride, and no higher."""
    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return -((TURN_HEIGHT_FLOOR - z).relu() / 0.015).clamp(max=2)


def turn_brake(env):
    """Stop a push early. net_pivot is flat at the speed a push gives, so it has no gradient there."""
    v = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
    return -(v.norm(dim=1) / 0.2).clamp(max=2)


class carry_tracking:
    """Score forward progress and mouth stability in the evaluator's frames."""

    def __init__(self, cfg, env):
        self.count = torch.zeros(env.num_envs, 1, device=env.device)
        self.mean = torch.zeros(env.num_envs, 3, device=env.device)
        self.speed = torch.zeros(env.num_envs, device=env.device)
        self.decay = math.exp(-env.step_dt / 0.25)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.count[ids] = 0
        self.mean[ids] = 0
        self.speed[ids] = 0

    def __call__(self, env, asset_cfg):
        d = env.scene["robot"].data
        tip = quat_apply_inverse(
            d.root_link_quat_w, d.site_pos_w[:, asset_cfg.site_ids[0]] - d.root_link_pos_w
        )
        self.count += 1
        self.mean += (tip - self.mean) / self.count
        excursion = (tip - self.mean).square().sum(1)
        self.speed = self.decay * self.speed + (1 - self.decay) * d.root_link_lin_vel_b[:, 0]
        target = env.command_manager.get_command("twist")[:, 0]
        progress = torch.exp(-((self.speed - target) / 0.075).square())
        return progress + 1 / (1 + excursion / 0.008**2)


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
        cfg.rewards["anchor"] = reward(turn_anchor, 4.0)
        if not play:
            cfg.rewards["turn_height"] = reward(turn_height, 3.0)
            cfg.rewards["turn_brake"] = reward(turn_brake, 1.5)
            cmd.turn_in_place_min_frac = 0.6
            cmd.resampling_time_range = (1.5, 4.0)
            cfg.curriculum.pop("head_pose_range", None)
            cfg.commands["head_pose"].zero_command_prob = 1.0
        # The evaluator (play mode) pushes this often. Upstream trains with 3-6 s.
        cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
    else:
        if not play:
            # The forward-only sampler clamps speed to >= 0.3 m/s. Sample
            # directly around the loaded walk command instead.
            cmd.rel_forward_envs = cmd.rel_heading_envs = cmd.rel_world_envs = 0.0
            cmd.rel_turn_in_place_envs = cmd.rel_standing_envs = 0.0
            cmd.ranges.lin_vel_x = (0.12, 0.20)
            cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
            cfg.curriculum.pop("standing_envs", None)
            cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
        cfg.rewards["carry_tracking"] = reward(
            carry_tracking, 3.0,
            asset_cfg=SceneEntityCfg("robot", site_names=["mouth_tip"]),
        )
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
    """Reward returning to the starting position at each cycle boundary.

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
        # The drift test samples the end of the cycle. Give the robot room
        # to transfer weight mid-beat, then bring the trunk back before landing.
        phase = mdp._gp_phase(env, "twist")
        landing = ((phase - .85) / .15).clamp(0, 1)
        distance = (xy - self.start).norm(dim=1)
        return (
            - landing * ((distance - .025).relu() / .0125).clamp(max=4)
            + (1 - beat / 0.02).clamp_min(-1.0)
            + 2.5 / (1 + (xy - self.start).square().sum(1) / 0.03**2)
            + torch.exp(-self.wz.square() / 0.3**2)
        )


class hold_position:
    """Brake after hand-off and return to the same point after the reach."""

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
        phase = mdp._gp_phase(env, "twist")
        # Allow the forward lean during the reach. A rational tail still
        # rewards recovery from an overshoot of several centimetres.
        weight = (phase > 0.6).float() + (phase < 0.15).float()
        speed_sq = env.scene["robot"].data.root_link_lin_vel_w[:, :2].square().sum(1)
        return weight * (
            1 / (1 + (xy - self.start).square().sum(1) / 0.02**2)
            + 0.35 / (1 + speed_sq / 0.06**2)
        )


def both_feet_grounded(env, sensor_name):
    """1 only when each foot touches the floor. `found` is a match count (0 to 4) per foot."""
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, 2)
    return (found > 0).all(1).float()


def bad_lie(env):
    """Supine (g_x < -0.5) or side lie (|g_y| > 0.7). Prone (g_x > 0) never fires."""
    g = env.scene["robot"].data.projected_gravity_b
    return (g[:, 0] < -0.5) | (g[:, 1].abs() > 0.7)


def gesture(env, skill, asset_cfg, free_rise=False):
    robot = env.scene["robot"]
    d = robot.data
    phase = mdp._gp_phase(env, "twist")
    if skill == "lie_down":
        blend = (gestures.lie_training_blend if free_rise else gestures.lie_blend)(phase)
    else:
        blend = torch.minimum(phase, 1 - phase).div(0.33).clamp(0, 1)
        blend = blend.square() * (3 - 2 * blend)
    z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    pitch = torch.zeros_like(z)
    height = torch.full_like(z, 0.115)
    bonus = torch.zeros_like(z)
    pose = mdp._servo_default_joint_pos(env, robot).clone()
    if skill == "dance_steps":
        beat = torch.sin(2 * torch.pi * phase)
        lift, target = gestures.dance_targets(beat)
        feet = d.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
        # found is a match count (0 to 4) per foot, so count > 0 is the contact flag.
        touch = (env.scene["feet_ground_contact"].data.found.reshape(-1, 2) > 0).float()
        # Reward the commanded swing foot only while the opposite foot supports it.
        # The old mean over both feet paid for standing on the support foot alone.
        support = touch.flip(1)
        tracking = torch.exp(-((feet - target) / 0.010).square())
        bonus = 10 * (support * lift * tracking).sum(1)
        bonus += 4 * (support * lift * (1 - touch)).sum(1)
        bonus -= 3 * (touch * lift).sum(1)
        bonus -= 3 * gestures.dance_clearance_cost(feet, lift)
        # Each cycle boundary is a possible mid-stride switch to walking.
        landing = (1 - beat.abs() / .32).relu()
        speed_sq = d.root_link_lin_vel_w.square().sum(1)
        bonus += landing * (5 * touch.prod(1) + 3 * torch.exp(-speed_sq / .08**2))
        pose[:, layout.LEFT_LEG[3]] += 0.65 * lift[:, 0]
        pose[:, layout.RIGHT_LEG[3]] -= 0.60 * lift[:, 1]
    elif skill == "bow_deep":
        # 26 deg. The policy holds about 1.4 deg less than the target; the limit is 22-28 deg.
        pitch = 0.454 * blend
        # Sideways sway after pushes often precedes a lost foot contact.
        bonus -= 2 * (d.projected_gravity_b[:, 1] / 0.08).square().clamp(max=2)
        forces = env.scene["feet_ground_contact"].data.force.reshape(-1, 2, 3)
        bonus += 3 * gestures.bow_support(forces)
        pose[:, layout.NECK[0]] -= 0.8 * blend
        pose[:, layout.NECK[1]] += 0.4 * blend
    else:
        prone = skill == "lie_down"
        if not prone:
            height -= 0.05 * blend
            for leg, sign in [(layout.LEFT_LEG, 1), (layout.RIGHT_LEG, -1)]:
                for idx, target in zip(leg[2:], (-0.95, 1.1, 0.12)):
                    pose[:, idx] = pose[:, idx] * (1 - blend) + sign * target * blend
        else:
            height -= (0.115 - gestures.LIE_HEIGHT) * blend
            pose += (pose.new_tensor(gestures.LIE_POSE) - pose) * blend[:, None]
            # found is a match count, so count > 0 is the contact flag.
            contact = (env.scene["belly"].data.found.flatten() > 0).float()
            head_force = env.scene["head_impact_contact"].data.force.sum(dim=1).norm(dim=-1)
            supported = contact * (head_force <= 1.0).float()
            bonus = -3 * contact * (1 - blend)
    g = d.projected_gravity_b
    alignment = g[:, 0] * pitch.sin() - g[:, 2] * pitch.cos()
    if skill == "lie_down":
        alignment = gestures.lie_alignment(g, blend)
        # Exclude a full side roll even though the rest target is asymmetric.
        upright = ((alignment - 0.6) / 0.4).clamp(0, 1)
    else:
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
        # Training only: the rise must leave the belly support, so stop asking
        # for it once the rise starts. It cost up to 80% of the score.
        hold = 1 - (phase > lie_terms.RISE_PHASE).float() if free_rise else 1
        score = score * (1 - 0.8 * blend * (1 - supported) * hold)
        score += blend * upright * (6 * approach + 5 * supported * still * hold)
        # Track each joint separately so one large neck error cannot
        # flatten the gradient for the legs. Encourage rising after the hold.
        score += 4 * torch.exp(-error.square() / .32**2).mean(1)
        score += 5 * (phase > .71) * (1 - blend) * (1 - g[:, 2]) / 2
    return score


def recover_after_kick(env, std, joint_indices, target_overrides):
    score = mdp.pose_target_match(
        env, std=std, joint_indices=joint_indices, target_overrides=target_overrides
    )
    return score * (env.episode_length_buf * env.step_dt >= 0.30)


def oversample_low_voltage(env, env_ids, low_range, low_fraction):
    """Redraw the battery voltage of a random share of environments from low_range.

    The others keep the actuator's draw from its full range, so the policy still
    trains at every voltage that the evaluation samples.
    """
    vin = env.scene["robot"].actuators[0].vin_tensor
    ids = slice(None) if env_ids is None else env_ids
    drawn = vin[ids]
    low = torch.empty_like(drawn).uniform_(*low_range)
    vin[ids] = torch.where(torch.rand_like(drawn) < low_fraction, low, drawn)


def practice_low_voltage(cfg):
    # Never narrow the evaluation range or change another task's actuators.
    robot_cfg = deepcopy(cfg.scene.entities["robot"])
    robot_cfg.articulation.actuators[0].vin_range = (6.5, 7.55)
    cfg.scene.entities["robot"] = robot_cfg
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 0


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
            cfg.rewards["return_upright"].params["std"] = 0.07
            cfg.rewards["return_upright"].weight = 6.0
            cfg.rewards["hold_position"] = reward(hold_position, 11.0)
            # Aim above the floor. A zero-height target rewarded impacts.
            cfg.rewards["mouth_ground_proximity"].params.update(
                target_height=0.023, std=0.012
            )
            # mjlab skips zero-weight terms. This hook returns zeros but
            # applies the sampled wrench on the rise.
            cfg.rewards["mouth_payload_force"].weight = 1.0
            if not play:
                # The inference failures clustered under 6.85 V. Exercise
                # this region with both current and delayed joint velocities.
                practice_low_voltage(cfg)
                # Sample fast approaches more often to train braking before pickup.
                cfg.events["handoff"].params["fast_fraction"] = 0.25
                cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
                # The test scores drift on the first cycle but head contact
                # across both. The second descent starts from a standing pose.
                cfg.episode_length_s = 2 * cfg.commands["twist"].period
            cfg.rewards["mouth_ground_proximity"].weight = 6.0
            cfg.rewards["head_impact_penalty"].params["threshold"] = 0.3
            cfg.rewards["head_impact_penalty"].weight = -10.0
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
        # Increase disturbance exposure in training only.
        cfg.events["push_robot"].interval_range_s = (2.0, 4.0) if play else (1.0, 2.5)
        if not play:
            # Training only below 7.55 V lost the high range (0/47 to 6/47 failures).
            cfg.events["low_voltage"] = EventTermCfg(
                func=oversample_low_voltage,
                mode="startup",
                params=dict(low_range=(6.5, 7.55), low_fraction=0.4),
            )
        # Upstream clamps the match count of both feet, so one flat foot paid the full value.
        cfg.rewards["feet_grounded"].func = both_feet_grounded
        cfg.rewards["feet_grounded"].weight = 9.0
    if skill in ("dance_steps", "lie_down"):
        cfg.rewards.pop("feet_grounded")
        cfg.rewards.pop("feet_flat")
    if skill == "dance_steps":
        # Ground-pick's -2.0 action-rate cost prevented alternating leg swings.
        cfg.curriculum.pop("action_rate_weight")
        cfg.rewards["action_rate_l2"].weight = -0.5
        cfg.rewards["still"] = reward(dance_still, 4.0)
        if not play:
            cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
            cfg.episode_length_s = 5 * PERIOD[skill]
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
    if skill == "lie_down" and not play:
        practice_rise(cfg)
    return cfg, rl


def practice_rise(cfg):
    """Teach a slow descent and a rise. Training only."""
    cfg.rewards["gesture"].params["free_rise"] = True
    # Head contact must stay under 1% of the prone frames.
    cfg.rewards["prone_head_contact"] = reward(lie_terms.prone_head_contact, -10.0)
    # A force that fades as each environment learns to stand. It finds the motion.
    cfg.rewards["rise_assist"] = reward(lie_terms.rise_assist, 1.0, force=0.5, torque=0.3)
    cfg.rewards["descent_speed"] = reward(lie_terms.descent_speed_cost, -30.0, limit=0.07, rise_scale=0.2)
    cfg.rewards["rise_roll"] = reward(lie_terms.rise_roll_cost, -12.0)
    cfg.rewards["rise_progress"] = reward(lie_terms.rise_progress, 30.0)
    cfg.rewards["cycle_end_stand"] = reward(lie_terms.cycle_end_stand, 25.0)
    # Phase 0 starts reach the rise late and seldom. Keep most of them.
    cfg.events["prone_start"] = EventTermCfg(
        func=lie_terms.ProneStart, mode="reset",
        params={"fraction": 0.5, "phases": (0.74, 0.79)},
    )


def register():
    from .fast_ppo import switches

    for skill in SKILLS:
        if skill in list_tasks():
            continue
        cfg, template = build(skill)
        agent = deepcopy(template)
        agent.experiment_name = skill
        agent.save_interval = 100
        if skill == "lie_down":
            # Start at the adaptive schedule's floor. The previous 1e-3
            # start destroyed the pose initializer in the first update.
            agent.algorithm.learning_rate = 1.e-5
            # Protects the seeded motion, with or without the speed switches.
            agent.algorithm.class_name = "training.fast_ppo:LieDownPPO"
        elif any(switches().values()):
            agent.algorithm.class_name = "training.fast_ppo:FastPPO"
        register_mjlab_task(
            skill, cfg, build(skill, True)[0], agent, base.MicroduckOnPolicyRunner
        )
