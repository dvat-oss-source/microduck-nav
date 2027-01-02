"""CPU checks for audit findings F1, F2, F4 and F7 (training/reports/env_audit.md).

Run from the nav root with the simulator venv active:
    python -m training.test_audit_fixes
"""

import math
import os
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp as M

from . import tasks as T
from .test_gestures import REST_QUAT
from .handoff import Handoff
from .objects import GRASP_REACH, grasp_gap

os.environ.setdefault(
    "DUCK_BANK", str(Path(__file__).resolve().parent / "banks" / "walk.npz")
)
NUM = 4
S = math.sqrt(0.5)


def make_env(skill):
    cfg, _ = T.build(skill)
    cfg.scene.num_envs = NUM
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    return env


def set_roots(env, quats, z):
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs)
    pose = torch.zeros(env.num_envs, 7)
    pose[:, :3] = env.scene.env_origins
    pose[:, 2] += z
    pose[:, 3:] = torch.tensor(quats, dtype=torch.float32)
    robot.write_root_link_pose_to_sim(pose, ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(env.num_envs, 6), ids)
    q = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
    env.sim.forward()


def check_bad_lie():
    env = make_env("lie_down")
    try:
        term = env.termination_manager.get_term_cfg("bad_lie")
        assert term.time_out is False
        poses = [
            [S, 0.0, -S, 0.0],  # supine, pitch -90 deg
            [S, S, 0.0, 0.0],  # side, roll +90 deg
            [math.cos(math.radians(40)), 0.0, math.sin(math.radians(40)), 0.0],  # prone, pitch +80 deg
            [1.0, 0.0, 0.0, 0.0],  # upright
        ]
        set_roots(env, poses, 0.1)
        fired = term.func(env, **term.params).tolist()
        g = env.scene["robot"].data.projected_gravity_b.tolist()
        assert fired == [True, True, False, False], (fired, g)
        print("PASS F1 bad_lie: supine and side fire, prone and upright do not", flush=True)
    finally:
        env.close()


def check_side_roll_gesture():
    orig = M._gp_phase
    try:
        for skill in ("deep_squat", "bow_deep", "dance_steps", "lie_down"):
            env = make_env(skill)
            try:
                M._gp_phase = lambda e, n: torch.full((e.num_envs,), 0.5)
                term = env.reward_manager.get_term_cfg("gesture")
                if skill == "lie_down":
                    # bad_lie ends side lies, so compare against the prone target instead.
                    ref_name = "supported prone target"
                    set_roots(env, REST_QUAT, 0.044)
                elif skill == "bow_deep":
                    # Mid-cycle the goal is the 25 deg bow; standing there is off target.
                    ref_name = "bow target (pitch +25 deg)"
                    set_roots(env, [math.cos(math.radians(12.5)), 0.0, math.sin(math.radians(12.5)), 0.0], 0.115)
                else:
                    ref_name = "standing"
                    set_roots(env, [1.0, 0.0, 0.0, 0.0], 0.115)
                standing = term.func(env, **term.params).mean().item()
                set_roots(env, [S, S, 0.0, 0.0], 0.05)
                side = term.func(env, **term.params).mean().item()
                assert side < 0.25 * standing, (skill, side, standing, ref_name)
                print(f"PASS F2 {skill}: side roll {side:.3f} < 25% of {ref_name} {standing:.3f}", flush=True)
            finally:
                M._gp_phase = orig
                env.close()
    finally:
        M._gp_phase = orig


def check_handoff_caches():
    torch.manual_seed(0)
    env = make_env("kick_from_walk")
    try:
        h = Handoff(None, env)
        ids = torch.arange(NUM)
        for _ in range(20):
            h(env, ids)
            if len(h.pending[0]):
                break
        sel, b = h.pending
        assert len(sel) > 0, "no envs handed off"
        leg, neck = list(layout.LEGS), list(layout.NECK)
        assert not torch.equal(b["previous"][:, leg], b["last"][:, leg]), (
            "bank previous equals last, so the test cannot tell the caches apart"
        )
        h.reset()
        torch.testing.assert_close(env.action_manager.action[sel], b["last"])
        torch.testing.assert_close(env._prev_leg_actions[sel], b["previous"][:, leg])
        torch.testing.assert_close(env._prev_neck_actions[sel], b["previous"][:, neck])
        print(f"PASS F7 kick_from_walk: {len(sel)} handed-off envs, leg and neck caches equal bank previous", flush=True)
    finally:
        env.close()


def check_lift_reward_gate():
    env = make_env("grasp_v2")
    orig = M._sensor_any_contact
    try:
        M._sensor_any_contact = lambda e, name: torch.ones(e.num_envs, dtype=torch.bool, device=e.device)
        term = env.reward_manager.get_term_cfg("grasp")
        site = term.params["asset_cfg"].site_ids[0]
        robot = env.scene["robot"]
        obj = env.scene["obj0"]
        ids = torch.arange(NUM)
        origin = env.scene.env_origins

        def place(pos):
            pose = torch.zeros(NUM, 7)
            pose[:, :3] = pos
            pose[:, 3] = 1.0
            obj.write_root_link_pose_to_sim(pose, ids)
            obj.write_root_link_velocity_to_sim(torch.zeros(NUM, 6), ids)
            env.sim.forward()

        def without_lift(pos):
            # Both sensors fire, but only near-mouth contact counts as a pinch.
            mouth = robot.data.site_pos_w[:, site]
            dist = (mouth - pos).norm(dim=1)
            lifted = ((pos[:, 2] - origin[:, 2] - 0.016) / 0.07).clamp(0, 1)
            near = torch.exp(-((dist / 0.055) ** 2))
            jaw = M._servo_joint_pos(env, robot)[:, layout.MOUTH]
            pinch = dist <= GRASP_REACH
            target = torch.where((M._gp_phase(env, "twist") < .35) & ~pinch, .445, -.087)
            base = 5 * near + torch.exp(-((jaw - target) / 0.18).square()) + 6 * pinch - 2 * lifted * (1 - near)
            head = term.params["asset_cfg"].body_ids[0]
            gap = grasp_gap(robot.data, site, head, pos, torch.full_like(dist, .011))
            return base + 5 * torch.exp(-(gap / .014).square()), lifted, dist

        mouth = robot.data.site_pos_w[:, site].clone()
        far = mouth.clone()
        far[:, 0] += 0.1
        place(far)
        base_far, lifted_far, dist_far = without_lift(far)
        assert (dist_far > GRASP_REACH).all() and (lifted_far > 0.5).all(), (dist_far, lifted_far)
        v_far = term.func(env, **term.params)
        torch.testing.assert_close(v_far, base_far, atol=1e-5, rtol=1e-5)

        place(mouth)
        base_near, lifted_near, dist_near = without_lift(mouth)
        assert (lifted_near > 0.5).all(), lifted_near
        v_near = term.func(env, **term.params)
        torch.testing.assert_close(v_near - base_near, 15 * lifted_near, atol=1e-4, rtol=1e-4)
        print(
            f"PASS F4 grasp_v2: object 0.1 m from mouth_tip at lift height gets zero lifted reward "
            f"(dist {float(dist_far.min()):.3f} m, reach {GRASP_REACH:.3f} m); in-mouth lift still pays 15",
            flush=True,
        )
    finally:
        M._sensor_any_contact = orig
        env.close()


def main():
    failures = []
    for check in (check_bad_lie, check_side_roll_gesture, check_handoff_caches, check_lift_reward_gate):
        try:
            check()
        except AssertionError as exc:
            failures.append(check.__name__)
            print(f"FAIL {check.__name__}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"AUDIT FIX CHECKS FAILED: {failures}")
    print("ALL AUDIT FIX CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
