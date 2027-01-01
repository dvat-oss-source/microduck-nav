"""Free rigid objects for jaw manipulation. One target per world, no welds."""

from copy import deepcopy
from functools import partial
import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import quat_apply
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

# Contact softness for grasp objects. Object priority 2 makes these values apply
# to its contacts with the robot.
SOLREF = (0.01, 1.0)
SOLIMP = (0.95, 0.99, 0.001)

# Training-only collision shapes for the mouth. The stock mouth meshes form a
# single convex hull and fill the opening; the lower soft jaw has no collider.
# Coordinates are millimetres in the bottom_head_shell frame at mouth joint 0.
MOUTH_MESHES = ("bottom_head_shell", "soft_mouth_top", "jaw")


def _pair(name, x, y, z):
    return ((name + "_l", x, y, z), (name + "_r", (-x[1], -x[0]), y, z))


UPPER_BOXES = (
    ("upper_pad", (-42.0, 42.0), (5.0, 7.3), (-74.4, -52.6)),
    ("upper_lip", (-44.0, 44.0), (4.5, 9.3), (-74.2, -72.6)),
    ("upper_front", (-44.5, 44.5), (4.5, 8.2), (-75.75, -74.2)),
    *_pair("upper_arm", (32.25, 41.0), (4.7, 7.15), (-53.0, -41.7)),
    ("head_floor", (-40.0, 40.0), (14.0, 17.0), (-37.0, 38.0)),
)
UPPER_LIPS = (
    ("upper_side_l", (42.9, -72.6), (41.0, -41.7), 0.85, (5.0, 9.3)),
    ("upper_side_r", (-42.9, -72.6), (-41.0, -41.7), 0.85, (5.0, 9.3)),
)
LOWER_BOXES = (
    ("lower_pad", (-41.5, 41.5), (7.5, 17.2), (-71.6, -50.7)),
    ("lower_bevel", (-43.5, 43.5), (9.7, 16.3), (-74.2, -71.6)),
    ("lower_lip", (-44.0, 44.0), (8.3, 13.2), (-75.7, -74.2)),
    *_pair("lower_wall", (43.3, 45.6), (8.2, 14.5), (-74.0, -48.0)),
    *_pair("lower_edge", (41.5, 43.3), (9.5, 15.5), (-71.6, -50.0)),
    *_pair("lower_arm", (28.0, 40.5), (7.5, 16.8), (-50.7, -42.5)),
)
LOWER_CAPSULES = (
    ("lower_link_l", (42.3, 12.0, -44.0), (42.8, -1.0, -15.0), 3.0),
    ("lower_link_r", (-42.3, 12.0, -44.0), (-42.8, -1.0, -15.0), 3.0),
)


def add_mouth_shapes(spec):
    """Replace mouth hull collisions with grasp-task collision shapes."""
    head, jaw = spec.body("bottom_head_shell"), spec.body("jaw")
    for geom in [*head.geoms, *jaw.geoms]:
        if geom.meshname in MOUTH_MESHES and (geom.contype or geom.conaffinity):
            spec.delete(geom)
    offset = np.array(jaw.pos, float)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.array(jaw.quat, float))
    rot = rot.reshape(3, 3)
    added = []

    def add(body, name, kind, size, pos, mat):
        if body is jaw:
            pos, mat = rot.T @ (pos - offset), rot.T @ mat
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(mat).ravel())
        added.append(body.add_geom(
            name=f"mouth_{name}_collision", type=kind, size=size,
            pos=pos, quat=quat, mass=0.0, group=3,
        ))

    def box(body, name, x, y, z):
        lo = np.array([x[0], y[0], z[0]]) / 1000
        hi = np.array([x[1], y[1], z[1]]) / 1000
        add(body, name, mujoco.mjtGeom.mjGEOM_BOX, (hi - lo) / 2, (hi + lo) / 2,
            np.eye(3))

    for entry in UPPER_BOXES:
        box(head, *entry)
    for name, front, rear, half, (y0, y1) in UPPER_LIPS:
        along = np.array([rear[0] - front[0], 0.0, rear[1] - front[1]])
        length = np.linalg.norm(along)
        zaxis = along / length
        yaxis = np.array([0.0, 1.0, 0.0])
        mat = np.column_stack((np.cross(yaxis, zaxis), yaxis, zaxis))
        pos = np.array([front[0] + rear[0], y0 + y1, front[1] + rear[1]]) / 2000
        add(head, name, mujoco.mjtGeom.mjGEOM_BOX,
            np.array([half, (y1 - y0) / 2, length / 2]) / 1000, pos, mat)
    for entry in LOWER_BOXES:
        box(jaw, *entry)
    for name, a, b, radius in LOWER_CAPSULES:
        a, b = np.array(a) / 1000, np.array(b) / 1000
        zaxis = (b - a) / np.linalg.norm(b - a)
        xaxis = np.cross([0.0, 1.0, 0.0], zaxis)
        xaxis /= np.linalg.norm(xaxis)
        mat = np.column_stack((xaxis, np.cross(zaxis, xaxis), zaxis))
        add(jaw, name, mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.array([radius / 1000, np.linalg.norm(b - a) / 2, 0.0]), (a + b) / 2, mat)
    return added


def mouth_robot_spec():
    spec = MICRODUCK_ALLCOLLISIONS_ROBOT_CFG.spec_fn()
    add_mouth_shapes(spec)
    return spec


def spec(shape, r, mass):
    size = {"sphere": f"{r}", "box": f"{r} {r} {r}", "cylinder": f"{r} {r}"}[shape]
    return mujoco.MjSpec.from_string(f"""<mujoco><worldbody>
        <body name="target"><freejoint name="free"/>
        <geom name="object" type="{shape}" size="{size}" mass="{mass}"
              priority="2" condim="4" friction="1.2 0.003 0.0001"
              solref="{' '.join(map(str, SOLREF))}" solimp="{' '.join(map(str, SOLIMP))}"/>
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


def grasp_state(env, count, tip):
    ids = torch.arange(env.num_envs, device=env.device)

    def select(values):
        return torch.stack(values, 1)[ids, env.grasp_index]

    pos = select([env.scene[f"obj{i}"].data.root_link_pos_w for i in range(count)])
    dist = (env.scene["robot"].data.site_pos_w[:, tip] - pos).norm(
        dim=1
    )

    def contact(part):
        return select(
            [mdp._sensor_any_contact(env, f"{part}{i}") for i in range(count)]
        )

    # The upper sensor covers the whole head shell. Remote shell contact
    # must neither close the jaw early nor earn a pinch reward.
    pinch = contact("upper") & contact("lower") & (dist <= GRASP_REACH)
    return pos, dist, pinch


def grasp_gap(data, tip, head, pos, radii):
    """Distance to the center of a seated object, measured in the moving jaw."""
    forward = quat_apply(data.site_quat_w[:, tip], pos.new_tensor([1., 0., 0.]).expand_as(pos))
    down = quat_apply(data.body_link_quat_w[:, head], pos.new_tensor([0., 1., 0.]).expand_as(pos))
    center = data.site_pos_w[:, tip] - .008 * forward + (radii[:, None] + .0006) * down
    return (pos - center).norm(dim=1)


def grasp(env, count, asset_cfg):
    pos, dist, pinch = grasp_state(env, count, asset_cfg.site_ids[0])
    radii = pos.new_tensor([obj[1] for obj in OBJECTS[:count]])[env.grasp_index]
    gap = grasp_gap(env.scene["robot"].data, asset_cfg.site_ids[0], asset_cfg.body_ids[0], pos, radii)
    lifted = ((pos[:, 2] - env.scene.env_origins[:, 2] - radii - .005) / .07).clamp(0, 1)
    phase = mdp._gp_phase(env, "twist")
    jaw = mdp._servo_joint_pos(env, env.scene["robot"])[:, layout.MOUTH]
    # The whole-body probe reached the object at phase .33. Closing at .27
    # blocked entry. Stop asking for an open jaw as soon as both pads touch.
    target = torch.where((phase < .35) & ~pinch, .445, -.087)
    near = torch.exp(-(dist / 0.055).square())
    return (
        5 * near
        + 5 * torch.exp(-(gap / .014).square())
        + torch.exp(-((jaw - target) / 0.18).square())
        + 6 * pinch.float()
        + 15 * pinch.float() * lifted
        - 2 * lifted * (1 - near)
    )


def configure(cfg, skill):
    from .tasks import reward

    count = 1 if skill == "grasp_v2" else len(OBJECTS)
    cfg.scene.entities["robot"] = deepcopy(MICRODUCK_ALLCOLLISIONS_ROBOT_CFG)
    cfg.scene.entities["robot"].spec_fn = mouth_robot_spec
    cfg.sim.nconmax = 128
    cfg.sim.contact_sensor_maxmatch = 128
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 10.0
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
        asset_cfg=SceneEntityCfg("robot", site_names=["mouth_tip"], body_names=["bottom_head_shell"]),
    )
