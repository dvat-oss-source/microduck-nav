"""CPU checks for the contact-count fix in gesture() (found is a match count, 0 to 4).

Run from the nav root with the simulator venv active:
    python -m training.test_contact_rewards
"""

import contextlib
import math
import os
import types
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks import mdp as M

from . import tasks as T
from .test_gestures import REST_QUAT

os.environ.setdefault(
    "DUCK_BANK", str(Path(__file__).resolve().parent / "banks" / "walk.npz")
)
NUM = 4
FOOT_LIFT = 0.024  # m, dance_steps lift target
PITCH_QUAT = lambda deg: [math.cos(math.radians(deg) / 2), 0.0, math.sin(math.radians(deg) / 2), 0.0]


def make_env(skill):
    cfg, _ = T.build(skill)
    cfg.scene.num_envs = NUM
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    return env


def set_root(env, quat, z):
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs)
    pose = torch.zeros(env.num_envs, 7)
    pose[:, :3] = env.scene.env_origins
    pose[:, 2] += z
    pose[:, 3:] = torch.tensor(quat, dtype=torch.float32)
    robot.write_root_link_pose_to_sim(pose, ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(env.num_envs, 6), ids)
    q = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
    env.sim.forward()


@contextlib.contextmanager
def phase(value):
    orig = M._gp_phase
    M._gp_phase = lambda e, n: torch.full((e.num_envs,), float(value))
    try:
        yield
    finally:
        M._gp_phase = orig


@contextlib.contextmanager
def fake_found(env, name, found):
    """Replace the sensor's found field; gesture() reads nothing else from the sensor."""
    sensors = env.scene._sensors
    orig = sensors[name]
    sensors[name] = types.SimpleNamespace(data=types.SimpleNamespace(found=found))
    try:
        yield
    finally:
        sensors[name] = orig


class _DataView:
    def __init__(self, data, site_pos_w):
        self._data = data
        self.site_pos_w = site_pos_w

    def __getattr__(self, name):
        return getattr(self._data, name)


class _RobotView:
    def __init__(self, robot, data):
        self._robot = robot
        self.data = data

    def __getattr__(self, name):
        return getattr(self._robot, name)


@contextlib.contextmanager
def feet_heights(env, site_ids, heights):
    """Override the foot site heights (m above the env origin), leaving every other field real."""
    robot = env.scene._entities["robot"]
    pos = robot.data.site_pos_w.clone()
    pos[:, site_ids, 2] = env.scene.env_origins[:, 2:3] + heights
    orig = env.scene._entities["robot"]
    env.scene._entities["robot"] = _RobotView(robot, _DataView(robot.data, pos))
    try:
        yield
    finally:
        env.scene._entities["robot"] = orig


def feet_found(*counts):
    return torch.tensor([list(counts)] * NUM, dtype=torch.int32)


def gesture_term(env):
    return env.reward_manager.get_term_cfg("gesture")


def reward_with(env, term, found_name, found, heights=None, site_ids=None):
    with fake_found(env, found_name, found):
        if heights is None:
            return term.func(env, **term.params)
        with feet_heights(env, site_ids, heights):
            return term.func(env, **term.params)


def check_dance_count_invariant():
    env = make_env("dance_steps")
    try:
        term = gesture_term(env)
        set_root(env, [1.0, 0.0, 0.0, 0.0], 0.115)
        with phase(0.25):  # left lifts, right foot is the support
            r1 = reward_with(env, term, "feet_ground_contact", feet_found(0, 1))
            r4 = reward_with(env, term, "feet_ground_contact", feet_found(0, 4))
        torch.testing.assert_close(r1, r4, atol=1e-6, rtol=1e-6)
        print(f"PASS dance_steps: support-foot found 1 and 4 give equal reward {float(r1.mean()):.4f}", flush=True)
    finally:
        env.close()


def check_belly_count_invariant():
    env = make_env("lie_down")
    try:
        term = gesture_term(env)
        set_root(env, REST_QUAT, 0.044)
        with phase(0.5):
            sensors = env.scene._sensors
            original = sensors["head_impact_contact"]
            try:
                force = torch.zeros_like(original.data.force)
                sensors["head_impact_contact"] = types.SimpleNamespace(data=types.SimpleNamespace(force=force))
                def score(count):
                    return reward_with(env, term, "belly", torch.full((NUM, 1), count, dtype=torch.int32))
                r1, r4, hovering = score(1), score(4), score(0)
                assert (r1 > hovering + 5).all(), "belly support must beat hovering"
                force.fill_(2.0)
                torch.testing.assert_close(score(1), hovering)
            finally:
                sensors["head_impact_contact"] = original
        torch.testing.assert_close(r1, r4, atol=1e-6, rtol=1e-6)
        print(f"PASS lie_down: belly found 1 and 4 give equal reward {float(r1.mean()):.4f}", flush=True)
    finally:
        env.close()


def check_dance_foot_order():
    env = make_env("dance_steps")
    try:
        term = gesture_term(env)
        site_ids = list(term.params["asset_cfg"].site_ids)
        set_root(env, [1.0, 0.0, 0.0, 0.0], 0.115)
        n = NUM

        def scenarios(lift_side):
            # lift_side 0: left swings (phase 0.25); 1: right swings (phase 0.75).
            # Returns (swing 24 mm no contact, swing 5 mm with contact, both flat).
            def heights(swing_h, support_h):
                h = torch.zeros(n, 2)
                h[:, lift_side] = swing_h
                h[:, 1 - lift_side] = support_h
                return h

            def found(swing, support):
                f = torch.zeros(n, 2, dtype=torch.int32)
                f[:, lift_side] = swing
                f[:, 1 - lift_side] = support
                return f

            return {
                "lift22_nocontact": (heights(.022, 0.), found(0, 1)),
                "lift24_nocontact": (heights(FOOT_LIFT, 0.0), found(0, 1)),
                "lift5_contact": (heights(0.005, 0.0), found(1, 1)),
                "both_flat": (heights(0.0, 0.0), found(1, 1)),
                "airborne": (heights(FOOT_LIFT, FOOT_LIFT), found(0, 0)),
            }

        values = {}
        for name, (phs, side) in {"left_lift": (0.25, 0), "right_lift": (0.75, 1)}.items():
            with phase(phs):
                for case, (h, f) in scenarios(side).items():
                    values[(name, case)] = float(
                        reward_with(env, term, "feet_ground_contact", f, h, site_ids).mean()
                    )
        for side in ("left_lift", "right_lift"):
            a = values[(side, "lift24_nocontact")]
            b = values[(side, "lift5_contact")]
            c = values[(side, "both_flat")]
            assert a > b > c, (side, a, b, c)
            assert a - values[(side, "airborne")] > 10, "swing needs opposite support"
        # Subtract each side's pose score. The right foot has a lower
        # target because its swing overshoots more often after pushes.
        for side, target in (("left_lift", .024), ("right_lift", .022)):
            peak = values[(side, f"lift{round(target * 1000)}_nocontact")]
            for mm in (22, 24):
                delta = peak - values[(side, f"lift{mm}_nocontact")]
                expected = 10 * (1 - math.exp(-((mm / 1000 - target) / .010) ** 2))
                assert abs(delta - expected) < 1e-4, (side, mm, delta, expected)
        a, b, c = (values[("left_lift", k)] for k in ("lift24_nocontact", "lift5_contact", "both_flat"))
        print(
            f"PASS dance_steps order: 24mm no contact {a:.4f} > 5mm contact {b:.4f} > both flat {c:.4f}; "
            f"left/right peaks at 24/22 mm",
            flush=True,
        )
    finally:
        env.close()


def check_bow_sharpness():
    env = make_env("bow_deep")
    try:
        term = gesture_term(env)
        with phase(0.5):
            set_root(env, PITCH_QUAT(25), 0.115)
            r25 = float(term.func(env, **term.params).mean())
            set_root(env, PITCH_QUAT(19), 0.115)
            r19 = float(term.func(env, **term.params).mean())
        assert r25 - r19 >= 1.0, (r25, r19)
        print(f"PASS bow_deep: reward at 25 deg {r25:.4f} minus at 19 deg {r19:.4f} = {r25 - r19:.4f} >= 1.0", flush=True)
    finally:
        env.close()


def main():
    failures = []
    for check in (
        check_dance_count_invariant,
        check_belly_count_invariant,
        check_dance_foot_order,
        check_bow_sharpness,
    ):
        try:
            check()
        except AssertionError as exc:
            failures.append(check.__name__)
            print(f"FAIL {check.__name__}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"CONTACT REWARD CHECKS FAILED: {failures}")
    print("ALL CONTACT REWARD CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
