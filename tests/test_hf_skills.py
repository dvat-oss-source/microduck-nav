"""Use cached policies only. Tests never download weights."""
from io import BytesIO

import pytest

from nav import hf_skills as hf


def test_bad_download_never_published(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "urlopen", lambda *a, **k: BytesIO(b"invalid"))
    with pytest.raises(hf.policies.PolicyLockError, match="download SHA256"):
        hf.actor("flamingo", download=True, cache=tmp_path)
    assert not list(tmp_path.iterdir())


def test_missing_and_corrupt_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        hf.actor("standup", cache=tmp_path)
    path = tmp_path / f"standup-{hf.SKILLS['standup'].revision}.onnx"
    path.write_bytes(b"invalid")
    with pytest.raises(hf.policies.PolicyLockError, match="cached SHA256"):
        hf.actor("standup", cache=tmp_path)


@pytest.mark.parametrize("key,support,dynamics", [
    ("flamingo", "right", "infer"), ("flamingo", "left", "training"),
    ("standup", "right", "infer"),
])
def test_cached_rollout(key, support, dynamics):
    try:
        hf.actor(key)
    except FileNotFoundError:
        pytest.skip(f"optional {key} actor missing")
    sim = hf.simulator(key, dynamics=dynamics)
    result = hf.evaluate(sim, seed=0, support=support)
    assert result["success"], result
    assert result["final_stand_s"] >= 0.5
    if key == "flamingo":
        assert result["single_support_s"] >= 0.5 and not result["fell"]


@pytest.mark.parametrize("key", ["flamingo", "standup"])
def test_return_to_walking(key):
    from nav.sim import Sim
    try:
        hf.actor(key)
        hf.policies.verified_entry("walk")
    except (FileNotFoundError, hf.policies.PolicyLockError) as e:
        pytest.skip(str(e))
    sim = Sim("flat", "walk", dynamics="infer")
    sim.reset(0, start_pose=(0., 0., 0.), extra={"init": "sit" if key == "standup" else "stand"})
    if key == "flamingo":
        for _ in range(50):
            sim.step([0, 0, 0])
    assert hf.perform(sim, key)["success"]
    assert sim.policy_key == "walk"
    for _ in range(50):
        gt, _ = sim.step([0, 0, 0])
    assert not gt.fallen and gt.tilt_rad < .175 and gt.height >= .09
