"""Free rigid objects for jaw manipulation. One target per world, no welds."""

from copy import deepcopy
from functools import partial
import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
from mjlab_microduck.tasks import mdp
from mjlab_microduck import layout

# Finite library keeps the same Warp topology across environments.
OBJECTS = (
    ("sphere", 0.011, 0.020),
    ("box", 0.009, 0.010),
    ("cylinder", 0.012, 0.040),
    ("sphere", 0.013, 0.030),
    ("box", 0.011, 0.035),
    ("cylinder", 0.009, 0.015),
)

# Lift credit needs the object center within this distance of mouth_tip.
GRASP_REACH = max(radius for _, radius, _ in OBJECTS) + 0.015


def spec(shape, r, mass):
    size = {"sphere": f"{r}", "box": f"{r} {r} {r}", "cylinder": f"{r} {r}"}[shape]
    return mujoco.MjSpec.from_string(f"""<mujoco><worldbody>
        <body name="target"><freejoint name="free"/>
        <geom name="object" type="{shape}" size="{size}" mass="{mass}"
              priority="2" condim="4" friction="1.2 0.003 0.0001"/>
        </body></worldbody></mujoco>""")


def place(env, env_ids, count):
    n = len(env_ids)
    chosen = torch.randint(count, (n,), device=env.device)
    if not hasattr(env, "grasp_index"):
        env.grasp_index = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env.grasp_index[env_ids] = chosen
    root = env.sim.data.qpos[env_ids][:, env.scene["robot"].indexing.free_joint_q_adr]
    w, x, y, z = root[:, 3:].unbind(1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    offset = (torch.rand(n, 2, device=env.device) - 0.5) * (
        0.035 if count > 1 else 0.006
    )
    offset[:, 0] += 0.125
    for i, (_, radius, _) in enumerate(OBJECTS[:count]):
        pose = torch.zeros(n, 7, device=env.device)
        pose[:, :3] = env.scene.env_origins[env_ids]
        pose[:, 0] += 1.0 + i * 0.15
        pose[:, 2] += radius + 0.001
        pose[:, 3] = 1
        active = chosen == i
        xy = torch.stack(
            (
                yaw.cos() * offset[:, 0] - yaw.sin() * offset[:, 1],
                yaw.sin() * offset[:, 0] + yaw.cos() * offset[:, 1],
            ),
            1,
        )
        pose[active, :2] = (root[:, :2] + xy)[active]
        item = env.scene[f"obj{i}"]
        item.write_root_link_pose_to_sim(pose, env_ids)
        item.write_root_link_velocity_to_sim(
            torch.zeros(n, 6, device=env.device), env_ids
        )


def grasp(env, count, asset_cfg):
    ids = torch.arange(env.num_envs, device=env.device)

    def select(values):
        return torch.stack(values, 1)[ids, env.grasp_index]

    pos = select([env.scene[f"obj{i}"].data.root_link_pos_w for i in range(count)])
    dist = (env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids[0]] - pos).norm(
        dim=1
    )

    def contact(part):
        return select(
            [mdp._sensor_any_contact(env, f"{part}{i}") for i in range(count)]
        )

    pinch = contact("upper") & contact("lower")
    lifted = ((pos[:, 2] - env.scene.env_origins[:, 2] - 0.016) / 0.07).clamp(0, 1)
    phase = mdp._gp_phase(env, "twist")
    jaw = mdp._servo_joint_pos(env, env.scene["robot"])[:, layout.MOUTH]
    target = torch.where((phase < 0.27) & ~pinch, 0.46, -0.06)
    near = torch.exp(-(dist / 0.055).square())
    return (
        5 * near
        + torch.exp(-((jaw - target) / 0.18).square())
        + 6 * pinch.float()
        + 15 * pinch.float() * lifted * (dist <= GRASP_REACH).float()
        - 2 * lifted * (1 - near)
    )


def configure(cfg, skill):
    from .tasks import reward

    count = 1 if skill == "grasp_v2" else len(OBJECTS)
    cfg.scene.entities["robot"] = deepcopy(MICRODUCK_ALLCOLLISIONS_ROBOT_CFG)
    cfg.sim.nconmax = 128
    for i, args in enumerate(OBJECTS[:count]):
        key = f"obj{i}"
        cfg.scene.entities[key] = EntityCfg(
            spec_fn=partial(spec, *args),
            init_state=EntityCfg.InitialStateCfg(pos=(1.0 + i * 0.15, 0.0, 0.015)),
        )
        for label, part in [("upper", "bottom_head_shell"), ("lower", "jaw")]:
            cfg.scene.sensors += (
                ContactSensorCfg(
                    name=f"{label}{i}",
                    primary=ContactMatch(mode="body", pattern=part, entity="robot"),
                    secondary=ContactMatch(mode="body", pattern="target", entity=key),
                    fields=("found", "force"),
                    reduce="netforce",
                    num_slots=1,
                ),
            )
    cfg.events["target"] = EventTermCfg(
        func=place, mode="reset", params=dict(count=count)
    )
    cfg.rewards.pop("mouth_tracking", None)
    cfg.commands["mouth"].zero_command_prob = 1.0
    cfg.episode_length_s = 4.0 if count == 1 else 12.0
    cfg.rewards["grasp"] = reward(
        grasp,
        1.0,
        count=count,
        asset_cfg=SceneEntityCfg("robot", site_names=["mouth_tip"]),
    )
