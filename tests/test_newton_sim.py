"""Newton port of the walk. Run twice: the model tests need the Newton venv, the scoring test needs
the training venv (docs/NEWTON.md). Each venv skips the other's tests."""

import numpy as np
import pytest

from nav import sim as simmod


@pytest.fixture(scope="module")
def ns():
    pytest.importorskip("newton")
    from nav import newton_sim
    return newton_sim


@pytest.fixture(scope="module")
def navsim():
    return simmod.Sim("flat", "walk", record=False)


@pytest.fixture(scope="module")
def robot(ns):
    return ns.NewtonSim(2)                          # the default solver


def test_model_matches_mujoco(robot, navsim):
    m, mj = robot.model, navsim.model
    assert robot.joint_names == [mj.joint(j).name for j in range(1, mj.njnt)]
    lower, upper = m.joint_limit_lower.numpy()[6:20], m.joint_limit_upper.numpy()[6:20]
    np.testing.assert_allclose(np.stack([lower, upper], 1), mj.jnt_range[1:], atol=1e-6)
    ids = [mj.body(n).id for n in robot.body_names]
    np.testing.assert_allclose(m.body_mass.numpy()[:15], mj.body_mass[ids], rtol=1e-5)
    np.testing.assert_allclose(robot.com, mj.body_ipos[ids], atol=1e-6)
    trace = [np.trace(i) for i in m.body_inertia.numpy()[:15]]
    np.testing.assert_allclose(trace, mj.body_inertia[ids].sum(1), rtol=1e-4)


def test_first_observation_and_action_match_navsim(robot, navsim):
    navsim.reset(3, start_pose=(0.0, 0.0, 0.7), extra=dict(vin=7.4, vin_drop_gain=0.1))
    robot.reset(7.4, 0.1, 0.7)
    command = np.array([0.35, 0.0, 0.0])
    navsim._fill_command(command)
    obs, mine = navsim.observe(), robot.observe(command)[0]
    np.testing.assert_allclose(mine, obs, atol=1e-6)
    action = navsim._sess.run([navsim._out_name], {navsim._in_name: obs[None]})[0][0]
    np.testing.assert_allclose(robot.act(mine[None])[0], action, atol=1e-5)


def test_actuator_matches_bam_controller(robot, navsim):
    navsim.reset(3, extra=dict(vin=7.0, vin_drop_gain=0.1))
    robot.reset(7.0, 0.1)
    target = simmod.DEFAULT_POSE + np.linspace(-0.4, 0.4, 14)
    navsim.bam_ctrl.q_target[:] = robot.target[:] = target
    navsim.bam_ctrl.update()
    q, qd = robot.joints()
    _, applied, friction = robot.bam_torque(q[:, 7:], qd[:, 6:])
    dofs = navsim.bam_ctrl.dof_indexes
    np.testing.assert_allclose(applied[0], navsim.data.ctrl, atol=1e-5)
    np.testing.assert_allclose(friction[0], navsim.model.dof_frictionloss[dofs], atol=1e-5)


def test_stands_and_motors_balance_the_external_torque(robot):
    robot.reset(7.4, 0.1)
    for _ in range(50):
        robot.step(np.zeros(3))
    trunk = robot.trunk()
    assert not trunk["fallen"].any()
    np.testing.assert_allclose(trunk["pos"][:, 2], 0.117, atol=0.004)
    # At rest -bias + J^T f_contact (what BAM's load friction reads) is held by motor + friction.
    q, qd = robot.joints()
    _, _, friction = robot.bam_torque(q[:, 7:], qd[:, 6:])
    assert (np.abs(robot._external + robot.applied) <= friction + 0.01).all()


def test_solver_applies_the_dry_friction(robot):
    """BAM's friction reaches the joints only through the solver's friction rows."""
    robot.reset()
    q, qd = robot.joints()
    q[:, 2] = 1.0                                           # no contact
    robot.set_joints(q, qd)
    friction = robot.model.joint_friction.numpy().reshape(2, -1)
    friction[0, 6:], friction[1, 6:] = 0.5, 0.0             # world 0 holds, world 1 is free
    torque = np.zeros((2, 20), np.float32)
    torque[:, 9] = 0.1                                      # left knee, below world 0's friction
    robot.model.joint_friction.assign(friction.ravel())
    if robot.solver_name != "steel":
        import newton
        robot.solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    robot.control.joint_f.assign(torque.ravel())
    a, b = robot.states
    a.clear_forces()
    robot.pipeline.collide(a, robot.contacts)
    robot.solver.step(a, b, robot.control, robot.contacts, robot.dt)
    knee = b.joint_qd.numpy().reshape(2, -1)[:, 9]
    assert abs(knee[0]) < 0.02 < 0.1 < abs(knee[1])


def test_newton_score_uses_the_walk_rule():
    pytest.importorskip("torch")
    from tools import distill_accept as da
    from tools import newton_walk as nw

    trial = dict(seed=1000, env=0, command=list(da.WALK_COMMANDS[0]))
    ref = [nw.record(trial, None, [0.10], [0.20])]
    inside = [nw.record(trial, None, [0.14], [0.36])]
    outside = [nw.record(trial, None, [0.16], [0.20])]
    fell = [nw.record(trial, "fall at 2.00 s", [0.10], [0.20])]
    assert [nw.summarize(ref, t)[1]["passes"] for t in (inside, outside, fell)] == [1, 0, 0]
    with pytest.raises(ValueError):
        nw.parse_seeds("4000-4009")
