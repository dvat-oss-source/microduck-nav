"""Simulator-free unit checks for the turn and pickup pilot interfaces."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import handoff, tasks


class _Robot:
    def __init__(self):
        self.root_ids = self.velocity_ids = self.joint_ids = None

    def write_root_link_pose_to_sim(self, pose, ids):
        self.root_ids = ids.clone()

    def write_root_link_velocity_to_sim(self, velocity, ids):
        self.velocity_ids = ids.clone()

    def write_joint_state_to_sim(self, q, dq, env_ids):
        self.joint_ids = env_ids.clone()


def _bank():
    # Row 1 moves forward at 0.4 m/s at a 90-degree yaw; row 2 at 0.6 m/s.
    yaw = math.pi / 2
    quat = torch.tensor([
        [1., 0., 0., 0.],
        [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)],
        [1., 0., 0., 0.],
    ])
    return {
        "root": torch.cat((torch.zeros(3, 3), quat), dim=1),
        "velocity": torch.tensor([[.10, 0., 0., 0., 0., 0.],
                                   [0., .40, 0., 0., 0., 0.],
                                   [.60, 0., 0., 0., 0., 0.]]),
        "q": torch.arange(45, dtype=torch.float32).reshape(3, 15),
        "dq": torch.zeros(3, 15),
        "last": torch.zeros(3, 15),
        "previous": torch.zeros(3, 15),
        "foot": torch.zeros(3, 2),
    }


def _env(n=4):
    robot = _Robot()
    class Scene(dict):
        pass

    scene = Scene(robot=robot)
    scene.env_origins = torch.zeros(n, 3)
    env = SimpleNamespace(
        device=torch.device("cpu"), num_envs=n, common_step_counter=0,
        scene=scene,
    )
    return env, robot


def _handoff(env):
    with patch.object(handoff, "load", return_value=_bank()):
        return handoff.Handoff(None, env)


class PcPilots(unittest.TestCase):
    def test_turn_forces_all_requested_mid_stride_resets(self):
        env, robot = _env()
        term = _handoff(env)
        env_ids = torch.tensor([0, 2])

        term(env, env_ids, force_mid_stride=True)

        torch.testing.assert_close(robot.root_ids, env_ids)
        torch.testing.assert_close(robot.velocity_ids, env_ids)
        torch.testing.assert_close(robot.joint_ids, env_ids)
        self.assertTrue(torch.all(env.handoff_row[env_ids] >= 0))
        self.assertEqual(env.handoff_row[1].item(), -1)

    def test_pickup_oversamples_forward_fast_rows_in_heading_frame(self):
        env, _ = _env()
        term = _handoff(env)
        env_ids = torch.arange(env.num_envs)
        torch.manual_seed(17)

        term(env, env_ids, force_mid_stride=True, fast_fraction=1.0, fast_speed=0.25)

        rows = env.handoff_row[env_ids]
        self.assertTrue(torch.all(rows != 0), "slow row was selected for every fast practice start")
        self.assertTrue(torch.all(term.forward[rows] > 0.25))
        self.assertGreater(term.forward[1].item(), 0.39,
                           "yaw projection should count lateral world velocity as forward")

    def test_turn_and_pickup_configs_expose_pilot_settings(self):
        turn, _ = tasks.build("turn_fast")
        command = turn.commands["twist"]
        self.assertEqual(command.ranges.ang_vel_z, (-2.5, 2.5))
        self.assertIs(turn.rewards["track_angular_velocity"].func, tasks.net_yaw_track)
        self.assertIn("net_yaw_progress", turn.rewards)

        pick, _ = tasks.build("pick_from_walk")
        self.assertEqual(pick.events["handoff"].params, {"fast_fraction": 0.25})


if __name__ == "__main__":
    unittest.main()
