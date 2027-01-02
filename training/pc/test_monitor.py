"""Focused tests for PC training log parsing and milestone indices."""

import unittest

from training.pc.monitor import milestones, parse_log, summarize


class MilestonesTest(unittest.TestCase):
    def test_ppo_milestones_round_up_and_use_inclusive_start(self):
        # For 10 iterations, the quarter points ceil to 3, 5, 8, and 10.
        # PPO logs its first completed iteration at the start index itself.
        self.assertEqual(milestones(3620, 10), [3622, 3624, 3627, 3629])

    def test_student_milestones_start_after_baseline(self):
        self.assertEqual(milestones(207, 10, student=True), [210, 212, 215, 217])

    def test_milestones_keep_four_boundaries_for_small_totals(self):
        self.assertEqual(milestones(40, 1), [40, 40, 40, 40])


    def test_quarters_track_nan_and_partial_progress(self):
        rows = {i: {"Mean reward": i} for i in range(10, 15)}
        rows[13]["Episode_Termination/nan_state"] = 1
        quarters = summarize(rows, 10, 8, False)
        self.assertEqual(set(quarters), {"25", "50"})
        self.assertEqual(quarters["25"]["mean"]["Mean reward"], 10.5)
        self.assertTrue(quarters["50"]["alerts"])


class ParseLogTest(unittest.TestCase):
    def test_ppo_reward_and_iteration_with_ansi_and_startup_noise(self):
        text = (
            "Starting trainer...\n"
            "\x1b[1m Learning iteration 3620/3996 \x1b[0m\n"
            "\x1b[36mMean reward:\x1b[0m 226.07\n"
            "unrelated status line\n"
        )
        self.assertEqual(parse_log(text), {3620: {"Mean reward": 226.07}})

    def test_ppo_ignores_incomplete_iteration_or_metric_lines(self):
        text = (
            "Learning iteration 3620/3996\n"
            "Mean reward: 226.07\n"
            "Learning iteration 3621/3996\n"
            "Mean reward: 19.5"
        )
        self.assertEqual(parse_log(text), {3620: {"Mean reward": 226.07}})

    def test_student_line_maps_loss_and_each_skill_by_student_iteration(self):
        text = (
            "student warmup output\n"
            "208 0.001 {'walk': 0.2, 'kick_from_walk': 0.3, 'deep_squat': 0.1}\n"
            "209 0.002 {'walk': 0.4, 'kick_from_walk': 0.5, 'deep_squat': 0.6}\n"
        )
        self.assertEqual(
            parse_log(text, student=True),
            {
                208: {"loss": 0.001, "walk": 0.2, "kick_from_walk": 0.3, "deep_squat": 0.1},
                209: {"loss": 0.002, "walk": 0.4, "kick_from_walk": 0.5, "deep_squat": 0.6},
            },
        )

    def test_student_ignores_malformed_and_partial_lines(self):
        text = (
            "student initialized\n"
            "207 0.001 {'walk': 0.2}\n"
            "208 0.001 {'walk': 0.2, 'kick_from_walk': 0.3"
        )
        self.assertEqual(parse_log(text, student=True), {207: {"loss": 0.001, "walk": 0.2}})


if __name__ == "__main__":
    unittest.main()
