"""The unified 13D command block, split into channels that actions can own independently.

Every 61D-obs microduck policy reads command = [twist(3) | head_pose(4) | body_pose(6)]:

    twist      [0:3]   vx, vy (m/s, body frame), wz (rad/s)   - or posture flag / phase for scripted policies
    head_pose  [3:7]   neck_pitch, head_pitch, head_yaw, head_roll   (deltas from HOME, rad)
    body_pose  [7:13]  x, y, z, roll, pitch, yaw                    (trunk offset from HOME; m, rad)

Ranges below are the *trained* ranges of the velstand / velocity family
(upstream microduck_velocity_env_cfg.py:662-664, microduck_velstand_env_cfg.py:323-325), shrunk by a
safety margin. body_pose is standing-gated in training: it is only tracked at zero twist.

Channel ownership lets behaviours run in parallel without fighting: a locomotion behaviour owns
"twist", a gaze behaviour owns "head", a posture behaviour owns "body".
"""
from __future__ import annotations

import numpy as np

CHANNELS = {"twist": slice(0, 3), "head": slice(3, 7), "body": slice(7, 13)}

# (lo, hi) per component, trained range x ~0.85 safety margin.
HEAD_LIMITS = np.array([[-0.95, 0.95],     # neck_pitch (trained +-1.10)
                        [-0.95, 0.95],     # head_pitch (trained +-1.10)
                        [-1.20, 1.20],     # head_yaw   (trained +-1.40)
                        [-0.26, 0.26]])    # head_roll  (trained +-0.31)
BODY_LIMITS = np.array([[-0.002, 0.002],   # x   (untracked "alive" range)
                        [-0.002, 0.002],   # y
                        [-0.022, 0.008],   # z   (trained -0.025..0.010)
                        [-0.18, 0.18],     # roll  (trained +-12 deg = 0.209)
                        [-0.18, 0.18],     # pitch
                        [-0.002, 0.002]])  # yaw
# Policies whose ONNX metadata lists head_pose / body_pose in command_names (policies.lock.json).
HEAD_POLICIES = {"walk", "velstand", "stand", "sitstand", "atlantis_walk", "atlantis_sitstand_flat",
                 "atlantis_sitstand_rough", "velstand_flat", "velstand_rough", "velocity_hard"}
BODY_POLICIES = {"velstand", "stand", "velstand_flat", "velstand_rough"}


def empty() -> np.ndarray:
    return np.zeros(13, dtype=np.float32)


def clamp_head(h) -> np.ndarray:
    h = np.asarray(h, dtype=np.float32).reshape(4)
    return np.clip(h, HEAD_LIMITS[:, 0], HEAD_LIMITS[:, 1]).astype(np.float32)


def clamp_body(b) -> np.ndarray:
    b = np.asarray(b, dtype=np.float32).reshape(6)
    return np.clip(b, BODY_LIMITS[:, 0], BODY_LIMITS[:, 1]).astype(np.float32)


def head(neck_pitch=0.0, head_pitch=0.0, head_yaw=0.0, head_roll=0.0) -> np.ndarray:
    return clamp_head([neck_pitch, head_pitch, head_yaw, head_roll])


def body(z=0.0, roll=0.0, pitch=0.0) -> np.ndarray:
    return clamp_body([0.0, 0.0, z, roll, pitch, 0.0])


class Partial:
    """A command that sets only some channels. Missing channels are left to other behaviours."""

    __slots__ = ("parts",)

    def __init__(self, **parts):
        for k in parts:
            if k not in CHANNELS:
                raise KeyError(f"unknown command channel {k!r}")
        self.parts = {k: np.asarray(v, dtype=np.float32) for k, v in parts.items() if v is not None}

    def channels(self) -> set:
        return set(self.parts)

    def merged_into(self, base: np.ndarray) -> np.ndarray:
        out = np.array(base, dtype=np.float32, copy=True)
        for k, v in self.parts.items():
            out[CHANNELS[k]] = v
        return out

    def to_array(self) -> np.ndarray:
        return self.merged_into(empty())

    def __repr__(self):
        return "Partial(" + ", ".join(f"{k}={np.round(v, 3).tolist()}" for k, v in self.parts.items()) + ")"


def merge(*partials: Partial) -> np.ndarray:
    """Merge partial commands; raises if two partials claim the same channel."""
    seen: set = set()
    out = empty()
    for p in partials:
        if p is None:
            continue
        clash = seen & p.channels()
        if clash:
            raise ValueError(f"command channel conflict on {sorted(clash)}")
        seen |= p.channels()
        out = p.merged_into(out)
    return out


def supports(policy_key: str, channel: str) -> bool:
    if channel == "twist":
        return True
    if channel == "head":
        return policy_key in HEAD_POLICIES
    if channel == "body":
        return policy_key in BODY_POLICIES
    raise KeyError(channel)
