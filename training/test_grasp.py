"""Simulator-free checks for the grasp reward's contact and reach gates.

Run with ``../microduck_rl/.venv/bin/python -m training.test_grasp``.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import mujoco

from . import objects
from mjlab_microduck.tasks import mdp


class _Scene(dict):
    def __init__(self, robot, obj):
        super().__init__(robot=robot, obj0=obj)
        self.env_origins = torch.zeros(1, 3)


def _env(object_pos, mouth_pos, upper_contact, lower_contact):
    robot = SimpleNamespace(
        data=SimpleNamespace(site_pos_w=torch.tensor([[mouth_pos]], dtype=torch.float32))
    )
    robot.data.site_quat_w = robot.data.body_link_quat_w = torch.tensor([[[1., 0., 0., 0.]]])
    obj = SimpleNamespace(
        data=SimpleNamespace(root_link_pos_w=torch.tensor([object_pos], dtype=torch.float32))
    )
    return SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        grasp_index=torch.zeros(1, dtype=torch.long),
        scene=_Scene(robot, obj),
        upper=upper_contact,
        lower=lower_contact,
    )


def _score(env):
    def contact(_env, name):
        return torch.tensor([getattr(_env, "upper" if name.startswith("upper") else "lower")])

    with (
        patch.object(mdp, "_sensor_any_contact", contact),
        patch.object(mdp, "_gp_phase", lambda *_: torch.tensor([0.5])),
        patch.object(mdp, "_servo_joint_pos", lambda *_: torch.full((1, 15), -0.06)),
    ):
        return objects.grasp(env, 1, SimpleNamespace(site_ids=[0], body_ids=[0]))


def check_lift_credit_requires_both_contacts_and_mouth_reach():
    mouth = [0.0, 0.0, 0.10]
    near_lifted = _score(_env([0.0, 0.0, 0.10], mouth, True, True))
    head_pushed_far = _score(_env([0.20, 0.0, 0.10], mouth, True, True))
    one_sided_contact = _score(_env([0.0, 0.0, 0.10], mouth, True, False))

    assert near_lifted.item() > head_pushed_far.item() + 10.0
    assert near_lifted.item() > one_sided_contact.item() + 10.0
    print("PASS grasp reward: lift bonus requires two-sided contact near mouth_tip")


def test_hold_excludes_bounces_and_broken_contact():
    from .evaluate import ground_pick_metrics

    z = np.array([0., .01, .01, .01, .01, .01])[:, None, None]
    rec = dict(obj_z=z, grasp_index=np.zeros((6, 1), int),
               ok=np.ones((6, 1), bool), tip_z=z[:, :, 0],
               head_c=np.zeros((6, 1), bool),
               pinch=np.array([False, True, True, False, True, False])[:, None])
    scores = ground_pick_metrics(rec, .02, True)
    assert scores["object_hold_time_s"] == .06
    assert scores["object_longest_hold_s"] == .04
    assert scores["grasp_held_2s_without_loss"] == 0

    # Both objects stay pinched for two seconds. The second robot then falls.
    heights = np.full((102, 2, 2), .012)
    heights[1:, 0, 0] += .01
    heights[1:, 1, 1] += .01
    ok = np.ones((102, 2), bool)
    ok[-1, 1] = False
    rec = dict(obj_z=heights, grasp_index=np.tile([0, 1], (102, 1)), ok=ok,
               tip_z=heights[:, :, 0], head_c=np.zeros_like(ok), pinch=np.ones_like(ok))
    scores = ground_pick_metrics(rec, .02, True)
    assert scores["grasp_lost"] == 1
    assert scores["grasp_held_2s_without_loss"] == 1
    assert scores["grasp_by_object"]["1"] == {"trials": 1, "held_2s_without_loss": 0}


def test_mouth_shapes_replace_the_hulls():
    spec = objects.mouth_robot_spec()
    model = spec.compile()
    names = [model.geom(i).name for i in range(model.ngeom)]
    shapes = [n for n in names if n.startswith("mouth_")]
    assert 0 < len(shapes) <= 20
    for part in ("upper_pad", "lower_pad", "upper_lip", "lower_lip"):
        assert f"mouth_{part}_collision" in names
    hulls = [
        i for i in range(model.ngeom)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        and (model.geom_contype[i] or model.geom_conaffinity[i])
        and model.mesh(model.geom_dataid[i]).name in objects.MOUTH_MESHES
    ]
    assert not hulls
    print(f"PASS mouth: {len(shapes)} simple shapes, no mouth mesh hull collides")


def main():
    env = _env([0., 0., 0.], [0., 0., 0.], False, False)
    data = env.scene["robot"].data
    for sign in (1, -1):
        if sign < 0:
            data.site_quat_w = data.body_link_quat_w = torch.tensor([[[0., 0., 0., 1.]]])
        center = sign * torch.tensor([[-.008, .0116, 0.]])
        gap = objects.grasp_gap(data, 0, 0, center, torch.tensor([.011]))
        torch.testing.assert_close(gap, torch.zeros(1))
    test_mouth_shapes_replace_the_hulls()
    test_hold_excludes_bounces_and_broken_contact()
    check_lift_credit_requires_both_contacts_and_mouth_reach()


if __name__ == "__main__":
    main()
