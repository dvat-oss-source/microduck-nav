"""Optional, isolated Hugging Face policies for flat-ground simulation."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from . import policies


@dataclass(frozen=True)
class Skill:
    repo: str
    revision: str
    sha256: str
    mode: str


SKILLS = {
    "flamingo": Skill("RemiFabre/microduck-flamingo-cycle",
                      "a69e4f6103a70e355983eb5d4e919da76778a40f",
                      "df77929c39d7695092bdaf810c2075e20a9ba91abd8192b4073d3de593d56904", "twist"),
    "standup": Skill("witcheer/microduck-standup",
                     "3132d647121421adcd6d1cb9228ded4d210ae483",
                     "e560aced86c2ba451d6ccaca8756d003b33992a05825a8717a66449e67cfb49f", "zero"),
}
CACHE = policies.NAV_ROOT / "data" / "hf_skills"


def actor(key, download=False, cache=CACHE):
    skill = SKILLS[key]
    path = Path(cache) / f"{key}-{skill.revision}.onnx"
    if not path.exists() and download:
        url = f"https://huggingface.co/{skill.repo}/resolve/{skill.revision}/policy.onnx"
        with urlopen(url, timeout=60) as response:
            payload = response.read(1_000_000)
        if hashlib.sha256(payload).hexdigest() != skill.sha256:
            raise policies.PolicyLockError(f"{key}: download SHA256 mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as d:
            tmp = Path(d) / "actor"
            tmp.write_bytes(payload)
            path.hardlink_to(tmp)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Use --download once.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != skill.sha256:
        raise policies.PolicyLockError(f"{key}: cached SHA256 mismatch")
    return path.resolve()


def entry(key, download=False):
    path = actor(key, download)
    info = policies._onnx_info(path)
    lock = policies.load_lock()
    for name in ("obs_dim", "action_dim", "observation_names", "joint_names", "action_scale"):
        if info[name] != lock["walk"][name]:
            raise policies.PolicyLockError(f"{key}: incompatible {name}")
    return dict(info, path=str(path), md5=policies.md5_file(path), kind=key,
                source=SKILLS[key].repo, command_mode=SKILLS[key].mode,
                obs_slots=policies.OBS_SLOTS, sha256=SKILLS[key].sha256)


def simulator(key, download=False, dynamics="infer"):
    from .sim import Sim

    lock = policies.load_lock()
    lock[key] = entry(key, download)
    # Sim reads the complete lock at construction. Never edit the nav lock.
    with TemporaryDirectory() as d:
        temp = Path(d) / "policies.lock.json"
        temp.write_text(json.dumps(lock))
        return Sim("flat", key, lock_path=temp, dynamics=dynamics, record=False)


def perform(sim, key, support="right", download=False):
    """Run from the current pose at a stationary navigation boundary, without resetting."""
    if support not in ("left", "right") or key not in SKILLS:
        raise ValueError("unknown skill or support foot")
    if sim.gripper is not None or sim.policy_entry["kind"] != "walk":
        raise ValueError("requires stock walking morphology and active walker")
    if key == "standup" and sim.dynamics != "infer":
        raise ValueError("seated recovery failed validation in training dynamics")
    previous = sim.policy_key
    policy = entry(key, download)
    if key in sim._lock and sim._lock[key] != policy:
        raise policies.PolicyLockError(f"refusing to replace {key}")
    sim._lock[key] = policy
    if key == "flamingo":
        if not sim.switch_policy(key):
            raise RuntimeError("walker did not settle")
    else:
        # Caller must explicitly request this from a seated pose.
        sim.force_switch(key)
    try:
        return _cycle(sim, key, support)
    finally:
        sim.force_switch(previous)


def evaluate(sim, seed=0, support="right"):
    """Score a six-second cycle, including a final half-second standing hold."""
    key = sim.initial_policy_key
    if key not in SKILLS or support not in ("left", "right"):
        raise ValueError("unknown skill or support foot")
    balance = key == "flamingo"
    sim.reset(seed, extra={"init": "stand" if balance else "sit"})
    return dict(_cycle(sim, key, support), seed=seed)


def _cycle(sim, key, support):
    balance = key == "flamingo"
    side = 1 if support == "right" else -1
    lifted = "left" if side == 1 else "right"
    held = longest = settled = 0
    peak = 0.0
    fell = False
    for tick in range(300):
        raising = balance and 50 <= tick < 175
        command = [int(raising), side, 0] if balance else [0, 0, 0]
        gt, _ = sim.step(command)
        fell |= bool(gt.fallen)
        if raising:
            z = sim.data.geom_xpos[:, 2]
            delta = float(z[sim.foot_geoms[lifted]] - z[sim.foot_geoms[support]])
            peak = max(peak, delta)
            single = gt.foot_contacts[support] and not gt.foot_contacts[lifted]
            held = held + 1 if single and delta >= 0.04 else 0
            longest = max(longest, held)
        upright = gt.height >= 0.09 and gt.tilt_rad < 0.175 and all(gt.foot_contacts.values())
        settled = settled + 1 if upright else 0
    result = dict(skill=key, dynamics=sim.dynamics, final_stand_s=settled / 50,
                  fell=fell, success=settled >= 25, sha256=SKILLS[key].sha256)
    if balance:
        result.update(support=support, peak_foot_delta_m=peak, single_support_s=longest / 50,
                      success=settled >= 25 and longest >= 25 and not fell)
    return result
