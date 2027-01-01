"""Exercise development, final and interrupted evaluation paths without a GPU."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .pilot_gate import ready, needs_retry


class PilotGate(unittest.TestCase):
    def test_matching_reports_for_each_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bow_deep.onnx").write_bytes(b"fixture")
            digest = hashlib.sha256(b"fixture").hexdigest()
            (root / "bow_deep.verify.json").write_text(json.dumps(
                {"pass": True, "onnx_sha256": digest}))
            for directory, first in ((root, 1000), (root / "final", 2000)):
                (directory / "nav").mkdir(parents=True)
                report = dict(task="bow_deep", onnx_sha256=digest, acceptance={"pass": True},
                              seeds=list(range(first, first + 10)))
                (directory / "mjlab.json").write_text(json.dumps(report))
                for mode in ("training", "infer"):
                    path = directory / "nav" / f"bow_deep_run_{mode}.json"
                    path.write_text(json.dumps(dict(report, kind="policy", dynamics=mode)))
            self.assertTrue(ready(root, "bow_deep"))
            self.assertTrue(ready(root, "bow_deep", final=True))
            for key, invalid in (("acceptance", {"pass": False}), ("onnx_sha256", "wrong"),
                                 ("seeds", list(range(1000, 1010)))):
                (root / "final/mjlab.json").write_text(json.dumps({**report, key: invalid}))
                self.assertFalse(ready(root, "bow_deep", final=True))
                self.assertTrue(ready(root, "bow_deep"))

    def test_screen_can_only_reject_impossible_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "screen.json"
            for passes, lost, expected in [(24, 1, False), (23, 0, True), (30, 2, True)]:
                path.write_text(json.dumps(dict(acceptance=dict(
                    passes=passes, trials=32, lost=lost, max_lost=1,
                    trials_required=160, min_passes=152))))
                self.assertEqual(needs_retry(path), expected)
