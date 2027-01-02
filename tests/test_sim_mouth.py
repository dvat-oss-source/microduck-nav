"""65 -> 15 "mouth-v1" policies in nav.sim: layout refusal, model and observation parity with mjlab,
one cycle of each exported skill, walk -> skill -> walk in both switch modes, determinism.

Run: cd ~/projects/microduck-nav && python -m pytest tests/test_sim_mouth.py -q -s
(the microduck_rl .venv has no pytest: put one on PYTHONPATH; set MICRODUCK_ROOT as for test_sim.py)
A fall is a result, not a failure: the rollouts print it and do not assert on it.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV))
os.environ.setdefault("DUCK_BANK", str(NAV / "training/banks/walk.npz"))

from nav import policies as pol  # noqa: E402
from nav import sim as simmod  # noqa: E402
from nav import skill_policies as sp  # noqa: E402
from nav.sim import Sim  # noqa: E402

OBS_TOL = 1e-4
M = simmod.MOUTH_INDEX
LEG = simmod.NON_MOUTH


def _latest_exports() -> dict:
    out = {}
    for p in glob.glob(str(NAV / "training/runs/exports/*/*/*.onnx")):
        task = Path(p).parts[-3]
        if task not in out or os.path.getmtime(p) > os.path.getmtime(out[task]):
            out[task] = p
    return dict(sorted(out.items()))


EXPORTS = _latest_exports()


def _export(task: str) -> str:
    if task not in EXPORTS:
        pytest.skip(f"no export of {task}")
    return EXPORTS[task]


def _sim(task_or_key, robot=None, **kw) -> Sim:
    key = EXPORTS.get(task_or_key, task_or_key)
    return Sim("flat", key, robot=robot, record=False, **kw)


# ---------------------------------------------------------------------------
# Constants mirror microduck_rl and training/tasks.py
# ---------------------------------------------------------------------------
def _layout():
    spec = importlib.util.spec_from_file_location("mouth_layout_ref",
                                                  simmod.rl_root() / "src/mjlab_microduck/layout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constants_mirror_layout():
    lay = _layout()
    assert pol.MOUTH_LAYOUT == lay.LAYOUT_NAME
    assert pol.MOUTH_JOINT_NAMES == lay.JOINT_NAMES
    assert M == lay.MOUTH and LEG == list(lay.NON_MOUTH)
    assert (simmod.MOUTH_CLOSED, simmod.MOUTH_OPEN) == (lay.MOUTH_CLOSED, lay.MOUTH_OPEN)
    names = dict(base_ang_vel="ang_vel", projected_gravity="gravity", actions="last_action")
    for k, v in pol.OBS_SLOTS_MOUTH.items():
        assert tuple(v) == lay.OBS[names.get(k, k)], k


def test_constants_mirror_training():
    from mjlab_microduck.robot import microduck_constants as mc
    from training import tasks

    act = mc._BAM_ACTUATOR_KWARGS
    assert (act["delay_min_lag"], act["delay_max_lag"]) == (simmod.BAM_DELAY_MIN_LAG, simmod.BAM_DELAY_MAX_LAG)
    assert act["per_joint_motors"] == simmod.BAM_PER_JOINT_MOTORS
    assert (act["motor_name"], act["model"], act["kp_fw"]) == (simmod.BAM_MOTOR_NAME, simmod.BAM_MODEL,
                                                             simmod.BAM_KP_FW)
    assert (act["vin_range"], act["vin_drop_gain_range"], act["vin_min"]) == (
        simmod.BAM_VIN_RANGE, simmod.BAM_VIN_DROP_GAIN_RANGE, simmod.BAM_VIN_MIN)
    assert set(sp.SKILL_SPECS) == set(tasks.SKILLS) | {"walk"}
    for task, period in tasks.PERIOD.items():
        assert sp.SKILL_SPECS[task]["period_s"] == period, task


def test_jaw_actuator_is_the_training_one():
    from bam.model import load_model

    s = _sim("walk", robot="groundcontact")
    plastic, metal = (load_model(motor_name=n, model="m6") for n in ("xl330", "xl330m288t-MG"))
    params, metal_joints = s.bam_model.get_parameters(), {"left_hip_pitch", "left_knee", "neck_pitch",
                                                          "right_hip_pitch", "right_knee"}
    for i, name in enumerate(pol.MOUTH_JOINT_NAMES):
        ref = metal if name in metal_joints else plastic
        for key in ("kt", "R", "armature", "friction_base"):
            assert params[key].value[i] == ref.get_parameters()[key].value, (name, key)
    assert s.bam_model.actuator.kp == 200.0
    assert s.model.joint("mouth").id >= 0 and s.model.actuator("mouth").id >= 0
    assert [s.model.actuator(i).name for i in range(s.model.nu)] == list(pol.MOUTH_JOINT_NAMES)


def test_command_delay_is_3_to_6_physics_steps():
    """The target the servo law sees at each physics step is one of those sent 3 to 6 steps earlier."""
    s = _sim("walk", robot="groundcontact")
    s.reset(0, (0, 0, 0))
    applied = []
    update = s.bam_ctrl.update

    def spy():
        applied.append(s.bam_ctrl.q_target.copy())
        update()

    s.bam_ctrl.update = spy
    sent = []                                   # one target per physics step
    for k in range(120):
        s.step([0.3, 0, 0.5 * math.sin(k / 5)])
        sent += [np.array(s.bam_ctrl.q_target, dtype=float)] * simmod.DECIMATION       # a copy
    window, only = {3, 4, 5, 6}, set()
    for i in range(8, len(sent)):
        lags = {lag for lag in range(8) if np.array_equal(applied[i], sent[i - lag])} & window
        assert lags, i                          # never fresher than 3 steps or older than 6
        if len(lags) == 1:                      # a target lasts 4 steps, so only the ends are unique
            only |= lags
    assert only >= {3, 6}, only


# ---------------------------------------------------------------------------
# Layout refusal
# ---------------------------------------------------------------------------
def _onnx(path: Path, n_in: int, n_out: int, meta: dict) -> str:
    from onnx import TensorProto, helper, numpy_helper, save

    w = numpy_helper.from_array(np.zeros((n_in, n_out), np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "w"], ["actions"])], "g",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_out])], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    for k, v in meta.items():
        model.metadata_props.add(key=k, value=v)
    save(model, str(path))
    return str(path)


GOOD = {"layout": "mouth-v1", "task_id": "deep_squat"}


@pytest.mark.parametrize("n_in, n_out, meta, message", [
    (65, 15, {"task_id": "deep_squat"}, "layout None"),
    (65, 15, {"layout": "mouth-v2", "task_id": "deep_squat"}, "layout 'mouth-v2'"),
    (65, 14, GOOD, "obs_dim 65 / action_dim 14"),
    (61, 15, GOOD, "obs_dim 61 / action_dim 15"),
    (64, 15, GOOD, "obs_dim 64 / action_dim 15"),
    (61, 14, GOOD, "tagged with layout 'mouth-v1'"),
    (65, 15, dict(GOOD, mouth="daemon"), "metadata mouth='daemon'"),
    (65, 15, dict(GOOD, joint_names=",".join(reversed(pol.MOUTH_JOINT_NAMES))), "joint order"),
    (65, 15, {"layout": "mouth-v1", "task_id": "somersault"}, "unknown task 'somersault'"),
])
def test_layout_refused(tmp_path, n_in, n_out, meta, message):
    path = _onnx(tmp_path / "p.onnx", n_in, n_out, meta)
    with pytest.raises(pol.PolicyLockError, match=message):
        Sim("flat", path, record=False)
    s = _sim("walk", robot="groundcontact")             # and by hand-over, before the robot moves
    s.reset(0)
    with pytest.raises(pol.PolicyLockError, match=message):
        s.switch_policy(path)
    assert s.policy_key == "walk" and s.t == 0.0


def test_lock_entry_layout_is_checked(tmp_path):
    """A 65/15 entry added to the lock after acceptance loads; a wrong layout name in one does not."""
    for name, meta, ok in (("good", GOOD, True), ("bad", dict(GOOD, layout="other"), False)):
        path = _onnx(tmp_path / f"{name}.onnx", 65, 15, meta)
        lock = pol.load_lock()
        lock[name] = dict(pol._onnx_info(Path(path)), path=path, md5=pol.md5_file(path), kind="deep_squat",
                          command_mode="phase")
        lock_path = tmp_path / f"{name}.json"
        lock_path.write_text(json.dumps(lock))
        if ok:
            s = Sim("flat", name, lock_path=lock_path, record=False)
            assert s.robot == "groundcontact" and s.policy_entry["period_s"] == 4.0
            s.reset(0)
            assert s.step([0, 0, 0])[1].shape == (65,)
        else:
            with pytest.raises(pol.PolicyLockError, match="layout 'other'"):
                Sim("flat", name, lock_path=lock_path, record=False)


def test_model_requirements():
    s = Sim("flat", "walk", record=False)               # present 14-joint model
    s.reset(0)
    with pytest.raises(pol.PolicyLockError, match="mouth joint"):
        s.switch_policy(_export("deep_squat"))
    with pytest.raises(pol.PolicyLockError, match="full-collision"):
        _sim("walk", robot="groundcontact").force_switch(_export("lie_down"))
    lie = _sim(_export("lie_down"))
    assert lie.robot == "allcollisions"
    assert lie.provenance()["robot_xml"].endswith("robot_allcollisions.xml")
    assert lie.provenance()["dynamics_version"] == "mouth_infer_v1"
    with pytest.raises(pol.PolicyLockError, match="changed|md5|missing"):
        Sim("flat", "/nonexistent/policy.onnx", record=False)


def test_load_by_path_records_provenance():
    s = _sim("walk", robot="groundcontact")
    key = s.load_policy(_export("deep_squat"), name="squat", period_s=2.0)
    s.reset(0)
    assert s.switch_policy(key, mode="midstride")
    s.step([0, 0, 0])
    used = s.provenance()["policies"]["squat"]
    assert used["layout"] == "mouth-v1" and used["locked"] is False and used["mouth"] == "robot"
    assert used["md5"] == pol.md5_file(_export("deep_squat"))
    assert s.policy_entry["period_s"] == 2.0


# ---------------------------------------------------------------------------
# mjlab parity
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mj_envs():
    """mjlab envs with play=True and every random or noisy element removed."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from training.tasks import build

    made = {}

    def get(task):
        if task not in made:
            cfg, _ = build(task, play=True)
            cfg.scene.num_envs = 1
            cfg.auto_reset = False
            group = cfg.observations["actor"]
            group.enable_corruption = False
            for term in group.terms.values():
                term.delay_min_lag = term.delay_max_lag = 0
            for name in ("base_ang_vel", "projected_gravity"):
                group.terms[name].params["max_angle_deg"] = 0.0
            keep = ("reset_base", "reset_robot_joints", "reset_action_history",
                    "expand_bam_friction_fields", "reset_ball", "target")
            cfg.events = {k: v for k, v in cfg.events.items() if k in keep}
            cfg.curriculum, cfg.rewards, cfg.terminations = {}, {}, {}
            env = ManagerBasedRlEnv(cfg, device="cpu")
            torch.manual_seed(0)
            env.reset(seed=0)
            made[task] = env
        return made[task]

    yield get
    for env in made.values():
        env.close()


def _mj_obs(env, qpos, qvel, last_action, command, mouth_cmd, phase=None):
    import torch

    d, cm = env.sim.data, env.command_manager
    d.qpos[0, :22] = torch.tensor(qpos[:22], dtype=torch.float32)
    d.qvel[0, :21] = torch.tensor(qvel[:21], dtype=torch.float32)
    env.action_manager.action[0] = torch.tensor(last_action)
    twist = cm.get_term("twist")
    twist.vel_command_b[0] = torch.tensor(command[:3])
    for name, part in (("head_pose", command[3:7]), ("body_pose", command[7:13]), ("mouth", [mouth_cmd])):
        if name not in cm.active_terms:
            assert name == "mouth" or not np.any(part)
            continue
        term = cm.get_term(name)
        for attr in ("_command", "_raw"):
            buf = getattr(term, attr, None)
            if isinstance(buf, torch.Tensor):
                buf[0] = torch.tensor(np.asarray(part, np.float32))
    env.sim.forward()
    env.sim.sense()
    # compute() without update_history returns the cached vector of the last step; with all lags 0,
    # pushing into the delay buffers returns the present values.
    return env.observation_manager.compute(update_history=True)["actor"][0].numpy().copy()


PARITY = ["turn_fast", "carry_walk", "kick_from_walk", "pick_from_walk", "lie_down", "deep_squat", "grasp_v2"]


@pytest.mark.parametrize("task", PARITY)
def test_obs_matches_mjlab(mj_envs, task):
    """Same state in both -> same 65 observation (play=True, no noise / delay / DR)."""
    sim = _sim(_export(task))
    sim.reset(seed=1, start_pose=(0.0, 0.0, 0.6))
    env = mj_envs(task)
    assert tuple(env.scene["robot"].joint_names) == pol.MOUTH_JOINT_NAMES
    n = 320 if task == "lie_down" else 90
    worst, checked, tilt = 0.0, 0, 0.0
    for k in range(n):
        sim.set_mouth(0.25 + 0.2 * math.sin(k / 9))
        state = sim.data.qpos.copy(), sim.data.qvel.copy(), sim.last_action.copy(), sim.mouth_cmd
        gt, obs = sim.step([0.1, -0.05, 1.2] if task in ("turn_fast", "carry_walk") else [0, 0, 0])
        if k % 7 == 0 or k < 3:
            ref = _mj_obs(env, state[0], state[1], state[2], sim.command, state[3])
            diff = np.abs(obs - ref)
            assert diff.max() <= OBS_TOL, f"step {k}: obs[{int(diff.argmax())}] differs by {diff.max()}"
            worst, checked = max(worst, float(diff.max())), checked + 1
            tilt = max(tilt, gt.tilt_rad)
    print(f"  obs parity {task}: {checked} states, max |d| {worst:.2e}, max tilt {math.degrees(tilt):.0f} deg")


def test_training_mode_first_obs_matches_mjlab(mj_envs):
    """dynamics="training" adds observation lags; with no history yet it equals the instantaneous obs."""
    sim = _sim(_export("pick_from_walk"), dynamics="training")
    sim.reset(seed=2, start_pose=(0.0, 0.0, 0.0))
    state = sim.data.qpos.copy(), sim.data.qvel.copy(), sim.last_action.copy(), sim.mouth_cmd
    _, obs = sim.step([0, 0, 0])
    ref = _mj_obs(mj_envs("pick_from_walk"), state[0], state[1], state[2], sim.command, state[3])
    assert np.abs(obs - ref).max() <= OBS_TOL


def _geoms(model, strip=""):
    out = []
    for g in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[g])).name
        if body.startswith(strip) and body not in ("world", "terrain") and (
                model.geom_contype[g] or model.geom_conaffinity[g]):
            out.append((body[len(strip):], int(model.geom_contype[g]), int(model.geom_conaffinity[g]),
                        int(model.geom_condim[g]), int(model.geom_priority[g]),
                        round(float(model.geom_friction[g][0]), 5), tuple(model.geom_pos[g].round(5))))
    return sorted(out)


@pytest.mark.parametrize("task", ["turn_fast", "pick_from_walk", "lie_down"])
def test_model_matches_mjlab(mj_envs, task):
    ref = mj_envs(task).sim.mj_model
    m = _sim(_export(task), dynamics="training").model
    assert _geoms(m) == _geoms(ref, "robot/")
    for j in pol.MOUTH_JOINT_NAMES:
        a, b = m.joint(j), ref.joint("robot/" + j)
        np.testing.assert_allclose(a.range, b.range, atol=1e-9)
        np.testing.assert_allclose(m.dof_armature[a.dofadr[0]], ref.dof_armature[b.dofadr[0]], atol=1e-9)
    np.testing.assert_allclose(sum(m.body_mass), sum(ref.body_mass), atol=1e-6)
    np.testing.assert_allclose(m.actuator_forcerange, ref.actuator_forcerange, atol=1e-6)
    for f in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "ccd_iterations"):
        assert getattr(m.opt, f) == getattr(ref.opt, f), f


def test_ball_mass_is_at_its_centre_on_the_jaw_model():
    s = _sim("walk", robot="groundcontact", ball=True)
    s.reset(0, (0, 0, 0), extra={"ball_xy": (2.0, 0.0)})
    assert np.array_equal(s.model.body("ball").ipos, np.zeros(3))
    for _ in range(100):
        s.step([0, 0, 0])
    assert np.linalg.norm(s.ball_pos()[:2] - [2.0, 0.0]) < 1e-3      # an untouched ball stays put


# ---------------------------------------------------------------------------
# One cycle of each exported skill
# ---------------------------------------------------------------------------
CYCLE_S = dict(turn_fast=8.0, carry_walk=10.0, kick_from_walk=3.0)  # others: one phase period


def _command(task, k):
    if task == "turn_fast":
        return [0, 0, 1.57 if k < 200 else -1.57]
    return [0.15, 0, 0] if task == "carry_walk" else [0, 0, 0]


@pytest.mark.parametrize("dynamics", ["infer", "training"])
@pytest.mark.parametrize("task", sorted(EXPORTS))
def test_rollout_one_cycle(task, dynamics):
    kick = task == "kick_from_walk"
    s = _sim(EXPORTS[task], dynamics=dynamics, ball=kick)
    s.reset(seed=0, start_pose=(0, 0, 0))
    if kick:
        s.place_ball(0, 0, for_kick="kick_from_walk")
        ball0 = s.ball_pos()[:2]
    phase_task = s.command_mode == "phase"
    n = int(round((s.policy_entry["period_s"] if phase_task else CYCLE_S[task]) / simmod.CONTROL_DT))
    fell, z_min, tilt_max = None, 9.0, 0.0
    for k in range(n):
        assert not (phase_task or kick) or not s.skill_done, k
        gt, obs = s.step(_command(task, k))
        assert obs.shape == (65,) and obs.dtype == np.float32 and np.isfinite(obs).all()
        assert s.last_action.shape == (15,) and obs[64] == np.float32(s.mouth_cmd)
        if phase_task:
            angle = 2 * math.pi * k * simmod.CONTROL_DT / s.policy_entry["period_s"]
            np.testing.assert_allclose(obs[51:54], [math.cos(angle), math.sin(angle), 0], atol=1e-6)
        if task == "carry_walk":
            np.testing.assert_allclose(obs[54:58], [0, -0.2, 0, 0], atol=1e-7)
        if gt.fallen and fell is None:
            fell = round(k * simmod.CONTROL_DT, 2)
        z_min, tilt_max = min(z_min, gt.pos3[2]), max(tilt_max, gt.tilt_rad)
    assert s.skill_done == (phase_task or kick)
    line = (f"  rollout {task:15s} {dynamics:8s} {n * simmod.CONTROL_DT:5.1f} s first_fall={fell} "
            f"z_min={z_min:.3f} z_end={gt.pos3[2]:.3f} tilt_max={math.degrees(tilt_max):.0f} "
            f"tilt_end={math.degrees(gt.tilt_rad):.0f} xy=({gt.pos3[0]:+.2f},{gt.pos3[1]:+.2f})")
    if kick:
        line += f" ball_moved={np.linalg.norm(s.ball_pos()[:2] - ball0):.2f} m"
    print(line)


# ---------------------------------------------------------------------------
# Walk -> skill -> walk
# ---------------------------------------------------------------------------
def _walk(s, n, v=0.3):
    for _ in range(n):
        gt, obs = s.step([v, 0, 0])
    return gt, obs


def _expected_from_targets(s):
    return (np.asarray(s.bam_ctrl.q_target, np.float32) - simmod.DEFAULT_POSE_MOUTH).astype(np.float32)


@pytest.mark.parametrize("dynamics", ["infer", "training"])
@pytest.mark.parametrize("mode", ["settle", "midstride"])
@pytest.mark.parametrize("task", ["pick_from_walk", "kick_from_walk", "deep_squat"])
def test_walk_skill_walk(task, mode, dynamics):
    s = _sim("walk", robot="groundcontact", dynamics=dynamics)
    skill = _export(task)
    s.reset(seed=3, start_pose=(0, 0, 0))
    _, obs_walk = _walk(s, 73)
    assert obs_walk.shape == (61,)
    action_walk = s.last_action.copy()
    assert action_walk.shape == (14,)
    np.testing.assert_array_equal(action_walk,
                                  s._sess.run(None, {"obs": obs_walk[None]})[0][0])   # raw network output
    jaw = s.data.joint("mouth").qpos[0]
    assert abs(jaw - simmod.MOUTH_CLOSED) < 0.05, jaw      # the jaw holds its idle target

    assert s.switch_policy(skill, mode=mode)
    before = s.last_action.copy()
    assert before.shape == (15,) and before[M] == np.float32(simmod.MOUTH_CLOSED)
    if mode == "midstride":
        np.testing.assert_array_equal(before[LEG], action_walk)
    else:
        np.testing.assert_array_equal(before, _expected_from_targets(s))
    _, obs = s.step([0, 0, 0])
    assert obs.shape == (65,)
    np.testing.assert_array_equal(obs[36:51], before)

    fell = False
    while not s.skill_done:
        fell |= s.step([0, 0, 0])[0].fallen
    action_skill = s.last_action.copy()
    assert action_skill[M] == np.float32(simmod.MOUTH_CLOSED)       # robot-owned jaw

    ok = s.switch_policy("walk", mode=mode)
    if not ok:      # settle timed out (a result): the sim stays on the skill; then force the switch
        assert mode == "settle" and s.policy_key != "walk"
        action_skill = s.last_action.copy()
        s.force_switch("walk")
    back = s.last_action.copy()
    assert back.shape == (14,)
    if mode == "midstride":
        np.testing.assert_array_equal(back, action_skill[LEG])
    else:
        np.testing.assert_array_equal(back, _expected_from_targets(s)[LEG])
    _, obs = s.step([0.3, 0, 0])
    assert obs.shape == (61,)
    np.testing.assert_array_equal(obs[34:48], back)
    gt, _ = _walk(s, 150)
    print(f"  walk->{task}->walk {mode:9s} {dynamics:8s} fell_in_skill={fell} settled_back={ok} "
          f"fallen_at_end={gt.fallen} x_end={gt.pos3[0]:+.2f}")


def test_midstride_between_two_skills_keeps_all_15():
    s = _sim(_export("deep_squat"))
    s.reset(0)
    for _ in range(40):
        s.step([0, 0, 0])
    last = s.last_action.copy()
    assert s.switch_policy(_export("bow_deep"), mode="midstride")
    np.testing.assert_array_equal(s.last_action, last)
    assert s.phase == 0.0 and s.policy_steps == 0
    with pytest.raises(ValueError, match="mode"):
        s.switch_policy("walk", mode="now")


def test_settle_holds_the_standing_phase_and_restarts_cleanly():
    s = _sim("walk", robot="groundcontact")
    squat = _export("deep_squat")
    s.reset(0, (0, 0, 0))
    s.force_switch(squat)
    for _ in range(100):                       # half a cycle: crouched
        gt, _ = s.step([0, 0, 0])
    low = gt.pos3[2]
    assert s.switch_policy("walk")             # phase held at 0, so the skill stands up first
    np.testing.assert_allclose(s.command[:3], [1, 0, 0])
    assert s.ground_truth().pos3[2] > low + 0.02
    s.force_switch(squat)
    s.step([0, 0, 0])
    np.testing.assert_allclose(s.command[:3], [1, 0, 0])
    assert not s.skill_done


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def _episode(s, seed):
    out = []
    s.reset(seed, start_pose=(0, 0, 0))
    for _ in range(40):
        out.append(s.step([0.3, 0, 0])[0].qpos)
    s.switch_policy(_export("pick_from_walk"), mode="midstride")
    for _ in range(60):
        gt, obs = s.step([0, 0, 0])
        out.append(np.concatenate([gt.qpos, obs]))
    s.switch_policy("walk")
    for _ in range(20):
        out.append(s.step([0.2, 0, 0])[0].qpos)
    return out, s.t


@pytest.mark.parametrize("dynamics", ["infer", "training"])
def test_two_equal_runs_are_bitwise_equal(dynamics):
    a = _sim("walk", robot="groundcontact", dynamics=dynamics)
    q1, t1 = _episode(a, 5)
    _episode(a, 6)                              # another episode in between
    q2, t2 = _episode(a, 5)
    q3, t3 = _episode(_sim("walk", robot="groundcontact", dynamics=dynamics), 5)
    assert t1 == t2 == t3 and len(q1) == len(q2) == len(q3)
    for x, y, z in zip(q1, q2, q3):
        assert x.tobytes() == y.tobytes() == z.tobytes()
