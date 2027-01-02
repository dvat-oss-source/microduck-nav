"""Small carry harness checks without a simulator or model weights."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import carry_nav_accept as carry


class CarryTests(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(
            qpos=np.zeros(7), qvel=np.zeros(6), site_xpos=np.array([[.12, .01, .2]]),
            xipos=np.array([[.02, .03, .15]]), xfrc_applied=np.zeros((1, 6)),
        )
        self.sim = SimpleNamespace(
            model=SimpleNamespace(site=lambda name: SimpleNamespace(id=0),
                                  body=lambda name: SimpleNamespace(id=0)),
            data=self.data, reset=lambda *args, **kwargs: None,
            _quat_rotate_inverse=lambda q, vec: vec,
        )

    def test_load_and_moment_do_not_accumulate(self):
        for kg in (.01, .025, .04):
            carry.apply_payload(self.sim, kg)
            np.testing.assert_allclose(self.data.xfrc_applied[0],
                                       9.81 * kg * np.array([0, 0, -1, .02, .1, 0]))

    def test_lost_after_valid_frame_still_fails(self):
        calls = []

        def step(cmd):
            calls.append(self.data.xfrc_applied[0, 2])
            self.assertAlmostEqual(cmd[4], -.2)
            self.assertAlmostEqual(cmd[0], .15)
            return SimpleNamespace(quat=np.array([1., 0., 0., 0.]), pos3=np.zeros(3),
                                   lin_vel_body=np.array([.15, 0., 0.]), fallen=len(calls) == 2), None

        self.sim.step = step
        trial = carry._trial(self.sim, "candidate", carry.draw_trials(1000, 1)[0], .025)
        np.testing.assert_allclose(calls, [0, -.025 * 9.81])
        self.assertFalse(trial["passed"])
        self.assertIn("fall", trial["lost"])

    def test_matched_randomization_per_environment(self):
        seen = []

        def trial(sim, key, draw, mass):
            seen.append((key, draw["sim_seed"], mass))
            return dict(draw, load_g=mass * 1000, start_sha1="same")

        with patch.object(carry, "_sim_for", return_value=(None, "candidate")), \
             patch.object(carry, "_walker_sim", return_value=(None, "walker")), \
             patch.object(carry, "_trial", side_effect=trial), \
             patch.object(carry.marks, "acceptance", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                carry.run("training", "a", "b", [1000], 16, False)
        self.assertEqual(len(set(row[1] for row in seen)), 48)
        self.assertEqual([row[1:] for row in seen[::2]], [row[1:] for row in seen[1::2]])
        for kg in carry.LOADS_KG:
            self.assertEqual(sum(mass == kg for _, _, mass in seen), 32)
