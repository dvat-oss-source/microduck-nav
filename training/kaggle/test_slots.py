"""Offline checks for the paired Kaggle training slots."""

import unittest
from unittest.mock import Mock, patch

from . import job


class SlotTests(unittest.TestCase):
    def test_smoke_controls_training(self):
        for error in ("nonfinite reward", None):
            with self.subTest(error=error):
                train = Mock(return_value=None)
                steps = [{"kind": kind, "task": "dance_steps"} for kind in ("smoke", "train")]
                with (
                    patch.dict(job.HANDLERS, smoke=Mock(return_value=error), train=train),
                    patch.object(job, "set_slot") as status,
                    patch.object(job, "remaining", return_value=8000),
                    patch.object(job, "steps_recorded", return_value=0),
                ):
                    job.run_slot(1, {"gpu": 1, "steps": steps}, {"preflight": False})
                self.assertEqual(train.call_count, int(error is None))
                self.assertEqual(status.call_args.kwargs["status"], "stopped" if error else "done")

    def test_two_slots_share_a_gpu(self):
        slot = {"gpu": 1, "steps": [{"kind": "train", "task": "turn_fast", "num_envs": 64,
                                     "max_iterations": 1, "save_interval": 1}]}
        spec = {"label": "x", "deadline_s": 1000, "slots": [slot, dict(slot, after=0, delay_s=180)]}
        job.validate_spec(spec)
        self.assertEqual([job.dir_suffix(spec["slots"], i) for i in (0, 1)], ["_s0", "_s1"])
        with self.assertRaises(job.JobError):
            job.validate_spec(dict(spec, slots=[dict(slot, after=1), slot]))


if __name__ == "__main__":
    unittest.main()
