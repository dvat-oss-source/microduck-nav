import json
import tarfile
from pathlib import Path

import pytest

from training.colab import relay


def test_pack_holds_what_job_reads(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = {"label": "t", "deadline_s": 1200, "slots": [{"gpu": 0, "steps": [
        {"kind": "smoke", "task": "lie_down"}]}]}
    relay.pack(root, spec, tmp_path / "b.tar")
    with tarfile.open(tmp_path / "b.tar") as bundle:
        bundle.extractall(tmp_path, filter="data")
    assert json.loads((tmp_path / "spec.json").read_text()) == spec
    with tarfile.open(tmp_path / "input/nav_training.tar.gz") as nav:
        assert "training/banks/rest.npz" in nav.getnames()
    with pytest.raises(ValueError):
        relay.check_spec(dict(spec, slots=[{"gpu": 1, "steps": []}]))
