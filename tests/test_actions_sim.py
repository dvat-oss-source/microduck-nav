"""End-to-end action tests on nav.sim (training dynamics, skill morphology). ~10 s total on an M3 Pro.

Needs $MICRODUCK_ROOT with the upstream scenes and the locked ONNX policies.
"""
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from nav.actions import behaviors as B  # noqa: E402
from nav.actions import chain as CH  # noqa: E402
from nav.actions import skills as S  # noqa: E402


@pytest.fixture(scope="module")
def ex():
    from nav.actions.executor import Executor
    try:
        return Executor.for_scene("flat", ball=(1.0, 0.5))
    except Exception as e:  # missing policies / scenes on this machine
        pytest.skip(f"sim unavailable: {e}")


def _ok(ex, skill, t=40):
    r = ex.run(skill, max_time=t)
    assert r.ok, (skill.name, r.status, r.reason)
    assert not ex.ctx.gt.fallen
    return r


@pytest.mark.parametrize("make", [lambda: B.Nod(times=2), lambda: B.ShakeHead(times=2),
                                  lambda: B.HeadScan(cycles=1), lambda: B.Bow(), lambda: B.Wiggle(),
                                  lambda: B.Celebrate(), lambda: B.Greet(), lambda: B.Dance(bars=1),
                                  lambda: B.LookAt("ball", duration=1.0)])
def test_expressive_and_gaze(ex, make):
    _ok(ex, S.BehaviorSkill(make()))


def test_head_tracks_commands(ex):
    _ok(ex, S.BehaviorSkill(B.HeadPose(head_yaw=1.0, duration=1.5)))
    q = ex.sim.data.qpos[ex.sim.joint_qpos_indices] - ex.sim.default_pose
    assert q[7] > 0.7                      # head_yaw tracked to within ~0.3 rad


def test_turn_and_walk(ex):
    y0 = ex.ctx.gt.pose2[2]
    _ok(ex, S.BehaviorSkill(B.TurnInPlace(angle=math.pi / 2)))
    assert abs(((ex.ctx.gt.pose2[2] - y0 - math.pi / 2) + math.pi) % (2 * math.pi) - math.pi) < math.radians(12)
    p0 = ex.ctx.gt.pose2[:2].copy()
    _ok(ex, S.BehaviorSkill(B.WalkDistance(0.3)))
    assert np.linalg.norm(ex.ctx.gt.pose2[:2] - p0) > 0.22
    _ok(ex, S.BehaviorSkill(B.BackUp(0.15)))


def test_parallel_walk_and_look(ex):
    _ok(ex, CH.Parallel(S.BehaviorSkill(B.WalkDistance(0.2)), S.BehaviorSkill(B.LookAt("ball", duration=None))))


def test_sit_stand_chain(ex):
    _ok(ex, CH.Sequence(S.PostureSkill("sit"), S.BehaviorSkill(B.Nod(times=1), policy="sitstand"),
                        S.PostureSkill("stand")))
    assert ex.sim.policy_key == "velstand"


@pytest.mark.parametrize("side", ["right", "left"])
def test_kick_in_place(ex, side):
    from nav.mirror import kick_ball_target
    from nav.actions.base import trunk_to_world
    _ok(ex, S.BehaviorSkill(B.Stop(1.0)))
    ex.sim.place_ball(*trunk_to_world(ex.ctx.gt.pose2, kick_ball_target(side)))   # ball at the kicking foot
    _ok(ex, S.kick_in_place(side))


def test_push_ball_to_goal(ex):
    ex.sim.place_ball(ex.ctx.gt.pose2[0] + 0.5, ex.ctx.gt.pose2[1])
    goal = ex.sim.ball_pos()[:2] + np.array([0.8, 0.4])
    _ok(ex, S.BehaviorSkill(B.PushBallTo("ball", goal=goal, max_time=90)), t=100)
    assert np.linalg.norm(ex.sim.ball_pos()[:2] - goal) <= 0.16


def test_roulade(ex):
    _ok(ex, S.roulade())


@pytest.mark.parametrize("orient", ["front", "back"])
def test_recover_from_fall(ex, orient):
    from nav.skills import make_fallen
    make_fallen(ex.sim, orient, 1, stand_policy="velstand")
    ex.ctx.gt = ex.sim.ground_truth()
    assert ex.ctx.gt.fallen or ex.ctx.gt.tilt_rad > math.radians(45)
    _ok(ex, S.RecoverSkill(), t=15)


def test_mission_replans_after_fall(ex):
    from nav.skills import make_fallen
    make_fallen(ex.sim, "back", 2, stand_policy="velstand")
    ex.ctx.gt = ex.sim.ground_truth()
    r = ex.run_mission("nod 2; sit; bow")
    assert r.ok, r.reason
    assert r.executed[0] == "recover" and "stand" in r.executed


# ---------------------------------------------------------------- approved limits (training/reports/pass_marks.md)
# One closed-loop test per heuristic on seeds 0-9. Scenes, measurements and limits: tools/measure_actions.py.
# A failed limit fails the test. Skip the long ones with -m "not slow".

from tools import measure_actions as M  # noqa: E402


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n in M.SLOW else n
                                  for n in M.HEURISTICS])
def test_heuristic_limits(name):
    result = M.measure(name, seeds=range(10))
    assert result["result"] == "pass", M.describe(result)


# ---------------------------------------------------------------- mouth-v1 skills by name, on the one jaw sim
@pytest.mark.parametrize("name", ["bow_deep", "deep_squat", "dance_steps", "carry_walk"])
def test_skill_by_name_then_velstand_and_walk(ex, name):
    _ok(ex, S.BehaviorSkill(B.Stop(0.5)))
    r = ex.run_action(name)
    assert r.ok, (name, r.status, r.reason)
    assert ex.sim.policy_key == "velstand" and not ex.ctx.gt.fallen
    _ok(ex, S.BehaviorSkill(B.WalkDistance(0.2, speed=0.25)))


def test_kick_from_walk_by_name():
    from nav.actions import worlds
    out = worlds.run("kick_from_walk", seed=0)
    assert out["success"] and not out["fell"] and out["walk_after"], out


def test_grasp_sim_swaps_the_mouth_shapes():
    import numpy as np
    from nav.sim import Sim
    s = Sim("flat", "velstand", dynamics="training", grasp_object=True, record=False)
    s.reset(0, start_pose=(0.0, 0.0, 0.0))
    assert len(s._grip_shapes) == 19 and len(s._grip_hull) == 3
    assert not s.grip_on and not s.model.geom_contype[s._grip_shapes].any()
    s.force_switch("grasp_v2")
    assert s.grip_on and s._owner(s.policy_entry) == "policy"
    assert np.all(s.model.geom_contype[s._grip_hull] == 0)
    s.force_switch("velstand")
    assert not s.grip_on
