"""Independent orientation and gait checks for the revised training targets."""

import math
import unittest

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from . import gestures, tasks

# World X rotation followed in the local frame by the 103-degree pitch.
a, b = 0.645 / 2, 1.80 / 2
REST_QUAT = [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b),
             math.cos(a) * math.sin(b), math.sin(a) * math.sin(b)]


class Gestures(unittest.TestCase):
    def test_lie_seed_tracks_reference_in_both_directions(self):
        from .lie_seed import DEFAULT_POSE_MOUTH, initialize

        actor = {"obs_normalizer._mean": torch.full((1, 65), .09),
                 "obs_normalizer._std": torch.full((1, 65), .72),
                 "distribution.std_param": torch.ones(15)}
        for i, rows, cols in [(0, 32, 65), (2, 32, 32), (4, 32, 32), (6, 15, 32)]:
            actor[f"mlp.{i}.weight"] = torch.randn(rows, cols) * .01
            actor[f"mlp.{i}.bias"] = torch.zeros(rows)
        initialize(actor)
        phase = torch.arange(601) / 600.
        obs = torch.randn(len(phase), 65)
        obs[:, 51] = (phase * 2 * torch.pi).cos()
        x = (obs - .09) / .73
        for i in (0, 2, 4, 6):
            x = torch.nn.functional.linear(x, actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"])
            if i != 6:
                x = torch.nn.functional.elu(x)
        ramp = ((torch.minimum(phase, 1 - phase) - .15) / .14).clamp(0., 1.)
        target = ramp.square() * (3 - 2 * ramp)
        delta = torch.tensor(gestures.LIE_POSE) - torch.as_tensor(DEFAULT_POSE_MOUTH)
        torch.testing.assert_close(x, target[:, None] * delta, atol=.008, rtol=0)

    def test_alignment(self):
        g = quat_apply_inverse(torch.tensor([REST_QUAT]), torch.tensor([[0., 0., -1.]]))
        torch.testing.assert_close(gestures.lie_alignment(g, torch.ones(1)), torch.ones(1))
        self.assertLess(abs(g[0, 1]), 0.7)
        self.assertGreater(math.atan2(g[0, 0], -g[0, 2]), math.radians(65))

    def test_dance(self):
        feet = torch.tensor([[0.024, 0.], [0.024, 0.014], [0.027, 0.], [0.035, 0.]])
        costs = gestures.dance_clearance_cost(feet, torch.tensor([[1., 0.]]))
        self.assertEqual(costs[0], 0)
        self.assertTrue((costs[1:] > 0).all())
        self.assertGreater(costs[3], costs[2])

    def test_dance_targets(self):
        lift, target = gestures.dance_targets(torch.tensor([1., -1., 0., -.11, .11]))
        torch.testing.assert_close(lift[:2], torch.eye(2))
        torch.testing.assert_close(target[:2], torch.diag(torch.tensor([.024, .022])))
        self.assertEqual(lift[2:].count_nonzero(), 0)

    def test_pick_exposes_second_descent(self):
        cfg, _ = tasks.build("pick_from_walk")
        self.assertEqual(cfg.episode_length_s, 2 * cfg.commands["twist"].period)
        self.assertGreater(cfg.rewards["mouth_payload_force"].weight, 0)

    def test_bow(self):
        cfg, _ = tasks.build("bow_deep")
        self.assertIs(cfg.rewards["feet_grounded"].func, tasks.both_feet_grounded)
        self.assertGreater(cfg.rewards["feet_grounded"].weight, 6.0)
        play, _ = tasks.build("bow_deep", play=True)
        self.assertEqual(play.events["push_robot"].interval_range_s, (2.0, 4.0))
        self.assertLess(cfg.events["push_robot"].interval_range_s[1], 4.0)
        self.assertEqual(play.scene.entities["robot"].articulation.actuators[0].vin_range, (6.5, 8.2))

    def test_bow_support(self):
        force = torch.zeros(4, 2, 3)
        force[:, :, 2] = torch.tensor([[0., 0.], [-6., 0.], [5., 1.], [3., 3.]])
        torch.testing.assert_close(gestures.bow_support(force), torch.tensor([0., 0., 5/9, 1.]))


if __name__ == "__main__":
    unittest.main()
