"""Exercise both private demonstration upload paths without contacting Kaggle."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.kaggle import ops


class DemoUploadTests(unittest.TestCase):
    def test_split_directories_in_create_and_version(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demos = root / "demos"
            for split in ("train", "heldout"):
                (demos / split).mkdir(parents=True)
                (demos / split / "walk.npz").write_bytes(split.encode())
            (demos / "dataset-metadata.json").write_text("{}")
            index = demos / "demos.json"
            with (
                patch.dict(ops.DATASETS["demos"], dir=demos),
                patch.object(ops, "MANIFEST_PATH", root / "manifest.json"),
                patch.object(ops, "LOCK_PATH", root / "lock"),
                patch.object(ops, "kaggle") as cli,
                patch.object(ops, "dataset_version", return_value=1),
            ):
                cli.return_value = subprocess.CompletedProcess([], 1, "", "")
                for operation in ("create", "version"):
                    index.write_text(json.dumps({"order": ["walk"], "files": {}, "revision": operation}))
                    ops.cmd_upload("demos", None)
                    command = cli.call_args.args
                    self.assertEqual(command[:2], ("datasets", operation))
                    self.assertEqual(command[-2:], ("--dir-mode", "zip"))
                    self.assertEqual(command[3], str(demos))


if __name__ == "__main__":
    unittest.main()
