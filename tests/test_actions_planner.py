"""Pure-python tests for the action layer (no MuJoCo): commands, catalog, planner, mission parsing."""
import math

import numpy as np
import pytest

from nav.actions import catalog as K
from nav.actions import commands as C
from nav.actions import task_planner as TP


def test_command_channels_merge_and_conflict():
    a = C.Partial(twist=[0.2, 0, 0])
    b = C.Partial(head=C.head(head_yaw=0.5))
    cmd = C.merge(a, b)
    assert cmd.shape == (13,) and cmd[0] == pytest.approx(0.2) and cmd[5] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        C.merge(a, C.Partial(twist=[0, 0, 1]))


def test_command_clamps_to_trained_ranges():
    h = C.head(neck_pitch=5, head_pitch=-5, head_yaw=9, head_roll=1)
    assert np.all(h <= C.HEAD_LIMITS[:, 1] + 1e-6) and np.all(h >= C.HEAD_LIMITS[:, 0] - 1e-6)
    b = C.body(z=-1, roll=1, pitch=-1)
    assert np.all(b <= C.BODY_LIMITS[:, 1] + 1e-6) and np.all(b >= C.BODY_LIMITS[:, 0] - 1e-6)


def test_catalog_is_consistent():
    names = [a.name for a in K.CATALOG]
    assert len(names) == len(set(names))
    for a in K.CATALOG:
        assert a.impl in {"learned", "heuristic", "nav", "composite", "new_policy", "hardware", "infeasible"}
        assert a.status in {"verified", "implemented", "experimental", "spec"}
        for t in a.params:
            assert t in ("place", "object")
        if a.impl == "new_policy":
            assert a.training_task, a.name
        if a.status == "verified":
            assert a.factory is not None or a.name == "approach", a.name
    assert {"jump", "run"} <= {a.name for a in K.by_impl("infeasible")}
    assert K.get("grasp").impl == "new_policy"          # the mouth-v1 models have a jaw motor


def test_every_trained_action_can_be_called_and_planned():
    from nav import policies as pol
    lock = pol.load_lock()
    for a in K.CATALOG:
        if a.impl in ("hardware", "infeasible") or a.name == "head_push":    # no policy
            assert a.refusal(lock, True)
            continue
        assert a.refusal(lock, True) is None, a.name
        assert a.factory is not None and a.pre is not None and a.eff, a.name


def test_experimental_actions_need_the_flag():
    from nav import policies as pol
    lock = pol.load_lock()
    assert K.get("lie_down").status_in(lock) == "experimental"
    assert K.get("bow_deep").status_in(lock) == "verified"
    assert K.get("lie_down").refusal(lock, False) and not K.get("bow_deep").refusal(lock, False)
    # the lock entry alone changes the status
    lock["dance_steps"]["status"] = "verified"
    assert K.get("dance_steps").status_in(lock) == "verified"
    # a plan that the planner makes alone uses none
    assert TP.make_plan(TP.State(), TP.Goal(facts={"rested"}), lock=lock) is None
    plan = TP.make_plan(TP.State(), TP.Goal(facts={"rested"}), lock=lock, allow_experimental=True)
    assert [g.spec_name for g in plan] == ["lie_down"]
    plan = TP.make_plan(TP.State(), TP.Goal(facts={"squatted"}), lock=lock)
    assert [g.spec_name for g in plan] == ["deep_squat"]


def test_planner_inserts_stand_before_goto():
    plan = TP.make_plan(TP.State(posture="sitting"), TP.Goal(at="kitchen"), places=["kitchen", "hall"])
    assert [g.label() for g in plan] == ["stand", "goto(kitchen)"]


def test_planner_recovers_then_continues():
    plan = TP.make_plan(TP.State(posture="fallen"), TP.Goal(facts={"bowed"}), places=["hall"])
    assert [g.spec_name for g in plan] == ["recover", "bow"]


def test_planner_full_chain_kick_then_sit():
    plan = TP.make_plan(TP.State(posture="sitting"), TP.Goal(facts={"kicked:ball"}, posture="sitting"),
                        objects=["ball"], places=["hall"])
    labels = [g.label() for g in plan]
    assert labels[0] == "stand" and labels[-1] == "sit"
    assert any(l.startswith("kick") for l in labels)


def test_planner_respects_lock_for_new_policies():
    # carry_walk is a new policy with no ONNX yet: it must not appear even when it would help
    acts = {a.name for a in TP.domain(lock={"velstand": {}, "sitstand": {}, "kick_right": {}, "stand": {}})}
    assert "carry_walk" not in acts and "lie_down" not in acts
    assert "sit" in acts and "recover" in acts


def test_parse_mission():
    steps = TP.parse_mission("goto kitchen; kick ball 90; nod 3; wait 2; turn_in_place -45")
    assert [s.action for s in steps] == ["goto", "kick", "nod", "wait", "turn_in_place"]
    assert steps[0].args == ("kitchen",)
    assert steps[1].kwargs["direction"] == pytest.approx(math.pi / 2)
    assert steps[2].kwargs == {"times": 3}
    assert steps[4].kwargs["angle"] == pytest.approx(-math.pi / 4)
    with pytest.raises(ValueError):
        TP.parse_mission("goto")


def test_step_prerequisites():
    step = TP.parse_mission("goto kitchen")[0]
    pre = TP.step_prerequisites(step, TP.State(posture="sitting"), [], ["kitchen"])
    assert [g.label() for g in pre] == ["stand"]
    assert TP.step_prerequisites(step, TP.State(), [], ["kitchen"]) == []


def test_crouch_holds_a_partial_squat_phase_and_restores_velstand():
    from types import SimpleNamespace

    from nav.actions import behaviors as B
    from nav.actions.base import SUCCESS

    switched = []
    sim = SimpleNamespace(t=0.0, policy_steps=0, policy_entry={"period_s": 4.0}, force_switch=switched.append)
    ctx = SimpleNamespace(sim=sim, t=0.0)
    crouch = B.Crouch(depth=0.02, duration=2.0)
    crouch.start(ctx)
    ctx.t = 1.0
    crouch.tick(ctx)
    assert 0.115 < sim.policy_steps * 0.02 / 4.0 < 0.145          # the phase that lowers the trunk 19-27 mm
    ctx.t = 2.0
    _, st = crouch.tick(ctx)
    crouch.stop(ctx)
    assert st == SUCCESS and sim.policy_steps == 0 and switched == ["velstand"]


def test_range_bias_correction_moves_a_marker_farther():
    from types import SimpleNamespace

    import numpy as np

    pytest = __import__("pytest")
    pytest.importorskip("mujoco")
    from nav.localization import Detection, Localizer, LocalizerParams

    det = Detection(**{f: 0 for f in Detection.__dataclass_fields__})
    det.u, det.v, det.h_px = 160.0, 120.0, 16.0
    level = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])          # camera looks along +x
    loc = SimpleNamespace(kin=SimpleNamespace(camera_in_trunk=lambda q: (np.zeros(3), level)), _R_tr=np.eye(3),
                          camera=SimpleNamespace(f=290.0, W=320, H=240, rot_theta=0.0))
    far = {}
    for bias in (0.0, 0.7):
        loc.p = LocalizerParams(range_bias_px=bias)
        far[bias] = Localizer._apply_camera_model(loc, [det], SimpleNamespace(q=None))[0].range_h
    assert far[0.7] / far[0.0] == pytest.approx(16.0 / 15.3, rel=0.01)


def test_localize_gives_the_filter_its_measured_sensor_errors():
    import math
    from types import SimpleNamespace

    from nav.actions import skills as S

    seen = {}

    def make_fsm(ctx, **kw):
        seen.update(kw)
        raise StopIteration

    nav = SimpleNamespace(policy="walker", make_fsm=make_fsm)
    ctx = SimpleNamespace(nav=nav, sim=SimpleNamespace(policy_key="walker"), t=0.0)
    try:
        S.LocalizeSkill().start(ctx)
    except StopIteration:
        pass
    assert seen["sigma_bearing"] == math.radians(1.0) and seen["range_bias_px"] == 0.7
