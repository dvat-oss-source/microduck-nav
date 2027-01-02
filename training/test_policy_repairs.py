"""Focused checks for the motion rewards, per-environment resets and payload hook."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import gestures, lie_terms, tasks


class PolicyRepairs(unittest.TestCase):
    def setUp(self):
        self.command = torch.zeros(2, 3)
        self.data = SimpleNamespace(
            root_link_pos_w=torch.zeros(2, 3),
            root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
            site_pos_w=torch.zeros(2, 1, 3),
            root_link_lin_vel_b=torch.zeros(2, 3),
        )
        self.env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=self.data)},
            step_dt=0.02, device="cpu", num_envs=2,
            command_manager=SimpleNamespace(get_command=lambda name: self.command),
        )

    def test_turn_keeps_offset_until_command_or_reset(self):
        term = tasks.turn_anchor(None, self.env)
        self.command[:, 2] = 1.57
        torch.testing.assert_close(term(self.env), torch.ones(2))
        self.data.root_link_pos_w[:, 0] = 0.02
        torch.testing.assert_close(term(self.env), torch.full((2,), 0.5))
        term.reset(torch.tensor([1]))
        torch.testing.assert_close(term(self.env), torch.tensor([0.5, 1.]))
        self.command[0, 2] *= -1
        torch.testing.assert_close(term(self.env), torch.ones(2))

    def test_carry_scores_relative_excursion_and_motion(self):
        term = tasks.carry_tracking(None, self.env)
        site = SimpleNamespace(site_ids=[0])
        self.command[:, 0] = 0.15
        self.data.site_pos_w[:, 0, 0] = 0.1
        self.data.root_link_lin_vel_b[0, 0] = 0.15
        for _ in range(50):
            score = term(self.env, site)
        self.assertGreater(score[0], score[1])
        self.data.root_link_pos_w[:, 0] += 1
        self.data.site_pos_w[:, 0, 0] += 1
        self.data.root_link_quat_w[0] = torch.tensor([0., 0., 0., 1.])
        self.data.site_pos_w[0, 0, 0] = 0.9
        self.data.site_pos_w[1, 0, 0] += 0.02
        moved = term(self.env, site)
        self.assertGreaterEqual(moved[0], score[0] - 1e-5)
        self.assertLess(moved[1], score[1] - 0.5)
        term.reset(torch.tensor([1]))
        self.assertGreater(term(self.env, site)[1], moved[1] + 0.5)
        self.assertEqual(term.count[0].item(), 52)

    def test_turn_reversal_restarts_first_quarter(self):
        term = tasks.turn_anchor(None, self.env)
        self.command[:, 2] = torch.tensor([2.5, -2.5])
        term(self.env)
        self.data.root_link_pos_w[:, 0] = .02
        for _ in range(31):
            score = term(self.env)
        self.assertTrue((score < 0).all())
        self.command[0, 2] *= -1
        score = term(self.env)
        self.assertEqual(score[0], 1.)
        self.assertLess(score[1], 0.)
        term.reset(torch.tensor([1]))
        torch.testing.assert_close(term(self.env), torch.ones(2))

    def test_turn_brake_ignores_vertical_speed(self):
        self.data.root_link_lin_vel_w = torch.tensor([[0., 0., .2], [.12, .16, 0.]])
        torch.testing.assert_close(tasks.turn_brake(self.env), torch.tensor([0., -1.]))

    def test_turn_height_measures_above_local_ground(self):
        self.env.scene = type("Scene", (dict,), {})(self.env.scene)
        self.env.scene.env_origins = torch.tensor([[0., 0., 0.], [0., 0., .1]])
        self.data.root_link_pos_w[:, 2] = torch.tensor([.095, .175])
        torch.testing.assert_close(tasks.turn_height(self.env), torch.tensor([0., -1.]))

    def test_pick_voltage_practice_leaves_evaluation_unchanged(self):
        train, _ = tasks.build("pick_from_walk")
        play, _ = tasks.build("pick_from_walk", play=True)
        self.assertEqual(train.scene.entities["robot"].articulation.actuators[0].vin_range, (6.5, 7.55))
        self.assertEqual(play.scene.entities["robot"].articulation.actuators[0].vin_range, (6.5, 8.2))
        velocity = train.observations["actor"].terms["joint_vel"]
        self.assertEqual((velocity.delay_min_lag, velocity.delay_max_lag), (0, 1))
        self.assertEqual(play.observations["actor"].terms["joint_vel"].delay_min_lag, 1)

    def test_dance_corrects_drift_at_landing_without_penalizing_midbeat_sway(self):
        term = tasks.dance_still(None, self.env)
        self.data.root_link_ang_vel_w = torch.zeros(2, 3)
        self.data.root_link_pos_w[:, 0] = .05
        self.command[:, 0] = torch.tensor([-1., 1.])
        self.command[1, 1] = -.1
        mid, landing = term(self.env)
        self.assertGreater(mid - landing, 1.5)
        self.data.root_link_pos_w.zero_()
        mid, landing = term(self.env)
        torch.testing.assert_close(mid, landing)

    def test_bow_mixes_low_and_full_voltage_only_during_training(self):
        train, _ = tasks.build("bow_deep")
        play, _ = tasks.build("bow_deep", play=True)
        self.assertNotIn("low_voltage", play.events)
        self.assertEqual(train.scene.entities["robot"].articulation.actuators[0].vin_range, (6.5, 8.2))
        vin = torch.full((3,), 8.1)
        self.env.scene["robot"].actuators = [SimpleNamespace(vin_tensor=vin)]
        tasks.oversample_low_voltage(self.env, torch.tensor([0, 2]), (6.5, 7.55), 1.)
        self.assertTrue(((vin[[0, 2]] >= 6.5) & (vin[[0, 2]] <= 7.55)).all())
        self.assertAlmostEqual(float(vin[1]), 8.1, places=5)

    def test_training_commands_and_payload(self):
        for play in (False, True):
            pick, _ = tasks.build("pick_from_walk", play=play)
            self.assertNotEqual(pick.rewards["mouth_payload_force"].weight, 0)
            self.assertIn("sample_mouth_payload", pick.events)
            self.assertGreater(pick.rewards["mouth_ground_proximity"].params["target_height"], 0)
        carry, _ = tasks.build("carry_walk")
        cmd = carry.commands["twist"]
        self.assertEqual(cmd.rel_forward_envs, 0)
        lo, hi = cmd.ranges.lin_vel_x
        self.assertLessEqual(lo, 0.15)
        self.assertGreaterEqual(hi, 0.15)
        self.assertNotIn("standing_envs", carry.curriculum)


    def test_lie_seed_keeps_output_layer_features_small(self):
        from . import lie_seed

        torch.manual_seed(0)
        actor = {"obs_normalizer._mean": torch.full((1, 65), .09),
                 "obs_normalizer._std": torch.full((1, 65), .72),
                 "distribution.std_param": torch.ones(15)}
        for i, rows, cols in [(0, 512, 65), (2, 256, 512), (4, 128, 256), (6, 15, 128)]:
            actor[f"mlp.{i}.weight"] = torch.randn(rows, cols) * .1
            actor[f"mlp.{i}.bias"] = torch.zeros(rows)
        lie_seed.initialize(actor)
        phase = torch.linspace(0, 1, 601)
        x = torch.zeros(601, 65)
        x[:, 51] = (phase * 2 * torch.pi).cos()
        x = (x - .09) / .73
        for i in (0, 2, 4):
            x = torch.nn.functional.elu(
                x @ actor[f"mlp.{i}.weight"].T + actor[f"mlp.{i}.bias"])
        # An Adam step moves the output by about lr times these features.
        # Full-size features reach 11 and drifted a joint 0.17 rad in 20 updates.
        self.assertLess(float(x.abs().max()), 3.)

    def test_lie_down_ppo_changes_the_residual_only(self):
        from .fast_ppo import LieDownPPO
        from .test_fast_ppo import make, train

        alg = make(LieDownPPO)  # two hidden layers of 32 units
        n = gestures.LIE_SEED_UNITS
        layers = alg.actor.mlp[0], alg.actor.mlp[2], alg.actor.mlp[4]
        before = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in layers]
        for seed in (1, 2):
            train(alg, seed)
        (w0, b0), (w1, b1), (w2, b2) = before
        a, b, out = layers
        for old, new in ((w0[:n], a.weight[:n]), (b0[:n], a.bias[:n]),
                         (w1[:n], b.weight[:n]), (b1[:n], b.bias[:n]),
                         (w1[:, :n], b.weight[:, :n]), (w2[:, :n], out.weight[:, :n]),
                         (b2, out.bias)):
            torch.testing.assert_close(new, old, rtol=0, atol=0)
        for old, new in ((w0[n:], a.weight[n:]), (w1[n:, n:], b.weight[n:, n:]),
                         (w2[:, n:], out.weight[:, n:])):
            self.assertFalse(torch.equal(old, new))


class LieTerms(unittest.TestCase):
    def setUp(self):
        self.command = torch.zeros(2, 3)
        self.data = SimpleNamespace(
            root_link_pos_w=torch.zeros(2, 3),
            projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(2, 1),
            root_link_ang_vel_w=torch.zeros(2, 3),
            default_joint_pos=torch.zeros(2, 15), joint_pos=torch.zeros(2, 15),
        )
        self.robot = SimpleNamespace(data=self.data)
        found = SimpleNamespace(data=SimpleNamespace(found=torch.zeros(2, 1), force=torch.zeros(2, 1, 3)))
        scene = {"robot": self.robot, "belly": found, "head_impact_contact": found}
        self.env = SimpleNamespace(
            scene=SceneDict(scene), step_dt=0.02, device="cpu", num_envs=2,
            command_manager=SimpleNamespace(get_command=lambda name: self.command),
        )
        self.env._servo_joint_ids_cache = {id(self.robot): list(range(15))}

    def phase(self, value):
        angle = torch.tensor(2 * torch.pi * value)
        self.command[:, 0], self.command[:, 1] = angle.cos(), angle.sin()

    def test_descent_speed_matches_the_test_window_and_resets(self):
        term = lie_terms.descent_speed_cost(None, self.env)
        self.phase(0.2)
        z = self.data.root_link_pos_w[:, 2]
        for step in range(10):
            z[0], z[1] = 0.1 - 0.004 * step, 0.1 - 0.001 * step  # 0.2 and 0.05 m/s
            cost = term(self.env, limit=0.07)
            if step < 5:
                torch.testing.assert_close(cost, torch.zeros(2))
        torch.testing.assert_close(cost, torch.tensor([1.69, 0.]), atol=1e-3, rtol=0)
        self.phase(0.85)
        scaled = term(self.env, limit=0.07, rise_scale=0.2)
        self.phase(0.2)
        z[0], z[1] = z[0] - 0.004, z[1] - 0.001
        self.assertLess(float(scaled[0]), 0.5 * 1.69)
        term.reset(torch.tensor([0]))
        z[0] = 0.02
        self.assertEqual(float(term(self.env, limit=0.07)[0]), 0.)

    def test_rise_progress_counts_after_the_rise_starts(self):
        self.data.root_link_pos_w[:, 2] = 0.115
        self.data.root_link_pos_w[1, 2] = lie_terms.LIE_HEIGHT
        self.data.projected_gravity_b[1] = torch.tensor([1., 0., 0.])
        self.phase(0.5)
        torch.testing.assert_close(lie_terms.rise_progress(self.env), torch.zeros(2))
        self.phase(0.85)
        up, prone = lie_terms.rise_progress(self.env)
        self.assertAlmostEqual(float(up), 1., places=4)
        self.assertLess(float(prone), 0.2)

    def test_rise_centers_before_side_termination(self):
        self.data.projected_gravity_b[:, 1] = torch.tensor([-.67, .20])
        self.phase(.75)
        torch.testing.assert_close(lie_terms.rise_roll_cost(self.env), torch.zeros(2))
        self.phase(.85)
        cost = lie_terms.rise_roll_cost(self.env)
        self.assertGreater(float(cost[0]), 1.)
        self.assertEqual(float(cost[1]), 0.)
        self.assertFalse(tasks.bad_lie(self.env).any())
        self.data.projected_gravity_b[:, 1].neg_()
        torch.testing.assert_close(lie_terms.rise_roll_cost(self.env), cost)

    def test_cycle_end_stand(self):
        self.data.root_link_pos_w[:, 2] = 0.115
        self.data.projected_gravity_b[1] = torch.tensor([1., 0., 0.])
        self.phase(0.95)
        up, prone = lie_terms.cycle_end_stand(self.env)
        self.assertAlmostEqual(float(up), 1., places=4)
        self.assertLess(float(prone), 1e-6)
        self.phase(0.5)
        torch.testing.assert_close(lie_terms.cycle_end_stand(self.env), torch.zeros(2))

    def test_free_rise_drops_the_support_demand_after_the_hold_only(self):
        belly = SimpleNamespace(data=SimpleNamespace(found=torch.zeros(2, 1)))
        self.env.scene["belly"] = belly
        self.data.root_link_pos_w[:, 2] = 0.05
        # A supported rest has the trunk pitched forward, not vertical.
        from .test_gestures import REST_QUAT
        from mjlab.utils.lab_api.math import quat_apply_inverse
        self.data.projected_gravity_b = quat_apply_inverse(
            torch.tensor([REST_QUAT] * 2), self.data.projected_gravity_b)
        gain = []
        for value in (0.5, 0.81):
            self.phase(value)
            belly.data.found[:] = 0
            without = tasks.gesture(self.env, "lie_down", None, free_rise=True)
            belly.data.found[:] = 1
            gain.append(tasks.gesture(self.env, "lie_down", None, free_rise=True) - without)
        self.assertTrue((gain[0] > 1).all())  # the hold pays for belly support
        self.assertTrue((gain[1] <= 0).all())  # the rise does not

    def test_training_rise_is_later_than_the_reference(self):
        phase = torch.tensor([0., 0.2, 0.5, 0.78, 0.85, 0.9, 0.999])
        late = gestures.lie_training_blend(phase)
        torch.testing.assert_close(late[:3], gestures.lie_blend(phase[:3]))
        torch.testing.assert_close(late[3:], torch.tensor([1., .5, 0., 0.]), atol=1e-5, rtol=0)

    def test_head_contact_counts_only_in_the_scored_window(self):
        force = self.env.scene["head_impact_contact"].data.force
        force[0, 0, 2] = 3.
        for value, expected in ((0.5, 1.), (0.85, 0.)):
            self.phase(value)
            torch.testing.assert_close(lie_terms.prone_head_contact(self.env),
                                       torch.tensor([expected, 0.]))

    def test_rise_assist_pushes_in_the_rise_and_fades_after_a_stand(self):
        wrench = {}
        self.robot.find_bodies = lambda name: ([0], [name])
        self.robot.write_external_wrench_to_sim = (
            lambda f, t, body_ids: wrench.update(force=f, torque=t))
        self.env.sim = SimpleNamespace(mj_model=SimpleNamespace(body_mass=np.array([0.5, 0.5])))
        self.data.root_link_quat_w = torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1)
        self.data.root_link_pos_w[0, 2] = 0.115  # env 0 stands, env 1 does not
        term = lie_terms.rise_assist(None, self.env)
        self.phase(0.5)
        term(self.env, force=0.5, torque=0.3)
        self.assertEqual(float(wrench["force"].abs().max()), 0.)
        self.phase(0.85)
        term(self.env, force=0.5, torque=0.3)
        torch.testing.assert_close(wrench["force"][:, 0, 2], torch.full((2,), 4.905))
        self.phase(.87)
        term(self.env, force=.5, torque=.3)
        torch.testing.assert_close(wrench["force"][:, 0, 2], torch.full((2,), 2.4525))
        self.phase(.90)
        term(self.env, force=.5, torque=.3)
        self.assertEqual(float(wrench["force"].abs().max()), 0.)
        self.assertEqual(float(wrench["torque"].abs().max()), 0.)
        term.level[:] = 0.5
        self.phase(0.985)
        term(self.env, force=0.5, torque=0.3)
        torch.testing.assert_close(term.level, torch.tensor([0.4, 0.52]))

    def test_prone_start_restores_state_actions_and_phase(self):
        bank = {k: np.full((3, w), .1, np.float32) for k, w in
                zip(lie_terms.FIELDS, (7, 6, 15, 15, 15, 15))}
        written = {}
        self.robot.write_root_link_pose_to_sim = lambda x, ids: written.update(root=x, ids=ids)
        self.robot.write_root_link_velocity_to_sim = lambda x, ids: None
        self.robot.write_joint_state_to_sim = lambda q, dq, env_ids: written.update(q=q)
        twist = SimpleNamespace(_gp_phase=torch.zeros(2), vel_command_b=torch.zeros(2, 3))
        self.env.scene.env_origins = torch.tensor([[1., 0., 0.], [2., 0., 0.]])
        self.env.command_manager = SimpleNamespace(get_term=lambda name: twist)
        self.env.action_manager = SimpleNamespace(action=torch.zeros(2, 15), prev_action=torch.zeros(2, 15))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rest.npz"
            np.savez(path, **bank)
            term = lie_terms.ProneStart(SimpleNamespace(params={"bank": path}), self.env)
            term(self.env, torch.arange(2), fraction=1.0, phases=(0.62, 0.70), bank=path)
            term.reset(torch.arange(2))
            np.savez(path, **{k: v[:0] for k, v in bank.items()})
            with self.assertRaises(ValueError):
                lie_terms.load(path, "cpu")
        torch.testing.assert_close(written["root"][:, 0], torch.tensor([1.1, 2.1]))
        torch.testing.assert_close(self.env.action_manager.action, torch.full((2, 15), .1))
        self.assertTrue(((twist._gp_phase >= 0.62) & (twist._gp_phase <= 0.70)).all())
        torch.testing.assert_close(twist.vel_command_b[:, 0], (2 * torch.pi * twist._gp_phase).cos())

    def test_rise_practice_is_training_only(self):
        added = {"descent_speed", "rise_roll", "rise_progress", "cycle_end_stand",
                 "prone_head_contact", "rise_assist"}
        train, _ = tasks.build("lie_down")
        play, _ = tasks.build("lie_down", play=True)
        self.assertLessEqual(added, set(train.rewards))
        self.assertIn("prone_start", train.events)
        self.assertTrue(train.rewards["gesture"].params["free_rise"])
        self.assertFalse(added & set(play.rewards))
        self.assertNotIn("prone_start", play.events)
        self.assertNotIn("free_rise", play.rewards["gesture"].params)


class SceneDict(dict):
    env_origins = torch.zeros(2, 3)

if __name__ == "__main__":
    unittest.main()
