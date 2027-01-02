"""nav.sim's walking robot in the Newton physics engine, for many parallel worlds.

Same scene file, BAM XL330 actuator model, 61D observation, 50 Hz loop (4 x 5 ms) and fall
criteria as nav/sim.py (dynamics="infer"). Run with the Newton venv; see docs/NEWTON.md.

BAM, scipy and trimesh are loaded from the training venv, so the actuator code is the one nav.sim
runs (the Newton venv has another BAM version, and no scipy or trimesh).
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np

TRAINING_SITE = (Path(os.environ.get("DUCK", "/root/microduck"))
                 / "microduck_rl/.venv/lib/python3.12/site-packages")


def _borrow(name: str) -> None:
    path = TRAINING_SITE / name
    if name in sys.modules or not path.is_dir():
        return
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py",
                                                  submodule_search_locations=[str(path)])
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_borrow("bam")
_borrow("scipy")                                    # trimesh needs it for convex hulls
_borrow("trimesh")

import newton  # noqa: E402
import warp as wp  # noqa: E402

from . import policies as pol  # noqa: E402
from . import sim as simmod  # noqa: E402

# Solvers whose dry joint friction and joint damping we set on the model. The others get both as
# an explicit torque (see _passive_torque).
NATIVE_FRICTION = ("steel", "kamino", "mujoco")
MAXIMAL = ("xpbd", "semi_implicit", "kamino")      # state is body_q; joint_q comes from eval_ik
SOLVERS = ("kamino", "steel", "featherstone", "xpbd", "semi_implicit", "mujoco")


def make_solver(name: str, model, **options):
    s = newton.solvers
    if name == "steel":
        return s.SolverSteel(model, enable_joint_limits=True, enable_joint_friction=True, **options)
    if name == "featherstone":
        return s.SolverFeatherstone(model, angular_damping=0.0, **options)
    if name == "xpbd":
        return s.SolverXPBD(model, **options)
    if name == "semi_implicit":
        return s.SolverSemiImplicit(model, angular_damping=0.0, **options)
    if name == "kamino":
        config = s.SolverKamino.Config()
        for key, value in options.items():
            setattr(config, key, value)
        return s.SolverKamino(model, config=config)
    if name == "mujoco":
        return s.SolverMuJoCo(model, use_mujoco_contacts=False, **options)
    raise ValueError(f"solver must be one of {SOLVERS}")


def rotation(q_xyzw: np.ndarray) -> np.ndarray:
    """(n, 4) xyzw quaternions -> (n, 3, 3) body-to-world matrices."""
    q = q_xyzw / np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                    axis=-1).reshape(-1, 3, 3)


def to_body(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("nij,ni->nj", R, v)


def build_robot(contact_ke: float | None = None, contact_kd: float | None = None) -> newton.ModelBuilder:
    """One robot and its floor from nav.sim's "flat" scene, with the BAM joint settings."""
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(simmod.scene_path("flat")), enable_self_collisions=True)
    builder.approximate_meshes("convex_hull")          # MuJoCo collides mesh geoms as convex hulls
    bam = simmod._load_bam_model(7.4)
    armature = float(np.ravel(bam.actuator.get_extra_inertia())[0])
    for dof in range(6, builder.joint_dof_count):
        builder.joint_armature[dof] = armature
        builder.joint_damping[dof] = float(bam.friction_viscous.value)
        builder.joint_friction[dof] = float(bam.friction_base.value)
        builder.joint_target_ke[dof] = 0.0             # the motor torque comes from BAM
        builder.joint_target_kd[dof] = 0.0
        builder.joint_target_mode[dof] = newton.JointTargetMode.EFFORT
    for i in range(builder.shape_count):
        if contact_ke is not None:
            builder.shape_material_ke[i] = contact_ke
        if contact_kd is not None:
            builder.shape_material_kd[i] = contact_kd
    return builder


class NewtonSim:
    """`nworld` independent copies of the walking robot, stepped together."""

    def __init__(self, nworld: int = 1, solver: str = "kamino", dt: float = simmod.TIMESTEP,
                 policy_key: str = "walk", device: str | None = None, options: dict | None = None,
                 contact_ke: float | None = None, contact_kd: float | None = None):
        self.n, self.solver_name, self.dt = nworld, solver, float(dt)
        self.decimation = round(simmod.CONTROL_DT / self.dt)
        if not math.isclose(self.decimation * self.dt, simmod.CONTROL_DT):
            raise ValueError("dt must divide the 20 ms control period")
        robot = build_robot(contact_ke, contact_kd)
        world = newton.ModelBuilder()
        world.replicate(robot, nworld)
        self.model = m = world.finalize(device=device)
        self.solver = make_solver(solver, m, **(options or {}))
        self.nq, self.nv = m.joint_coord_count // nworld, m.joint_dof_count // nworld
        self.nbody = m.body_count // nworld
        names = [label.split("/")[-1] for label in robot.joint_label]
        self.joint_names = names[1:]
        self.body_names = [label.split("/")[-1] for label in robot.body_label]
        self.com = m.body_com.numpy()[: self.nbody].copy()

        self.states = [m.state(), m.state()]
        self.control = m.control()
        self.pipeline = newton.CollisionPipeline(m)
        self.contacts = self.pipeline.contacts()
        kinds = ["contact_f"] if "contact_f" in self.solver.supported_observables else []
        self.observables = self.solver.observables(kinds, contacts=self.contacts) if kinds else None
        self._J = None
        self._gravity = wp.zeros(m.joint_dof_count, dtype=float, device=m.device)
        self._coriolis = wp.zeros(m.joint_dof_count, dtype=float, device=m.device)
        self._friction = m.joint_friction.numpy().copy()
        self._joint_f = np.zeros(m.joint_dof_count, np.float32)

        entry = pol.verified_entry(policy_key)
        import onnxruntime as ort
        options_ = ort.SessionOptions()
        options_.intra_op_num_threads = options_.inter_op_num_threads = 1
        self.policy_path = pol.resolve(entry)
        self.session = ort.InferenceSession(str(self.policy_path), sess_options=options_,
                                            providers=["CPUExecutionProvider"])
        self.in_name, self.out_name = entry["input_name"], entry["output_name"]
        self.batched = self.session.get_inputs()[0].shape[0] != 1
        self.action_scale = np.float32(entry.get("action_scale", 1.0))
        self.head_pose = np.float32(entry.get("head_pose", (0.0, 0.0, 0.0, 0.0)))
        self.bam = simmod._load_bam_model(7.4)
        self.kt, self.R = self.bam.kt.value, self.bam.R.value
        self.armature = float(np.ravel(self.bam.actuator.get_extra_inertia())[0])
        # Reference point of each foot: the MuJoCo geom centre, which nav.sim's height uses.
        mj = simmod.build_model(simmod.scene_path("flat"), 7.4)[0]
        self.feet = []
        for side in ("left", "right"):
            g = mj.geom(f"{side}_foot_collision")
            self.feet.append((self.body_names.index(mj.body(int(g.bodyid[0])).name), g.pos.copy()))
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def state(self):
        return self.states[0]

    def joints(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.state
        return (s.joint_q.numpy().reshape(self.n, self.nq).copy(),
                s.joint_qd.numpy().reshape(self.n, self.nv).copy())

    def set_joints(self, q: np.ndarray, qd: np.ndarray) -> None:
        """Set the state of all worlds (Newton coordinates: xyzw quaternion, world twist at the COM)."""
        s = self.state
        s.joint_q.assign(np.asarray(q, np.float32).ravel())
        s.joint_qd.assign(np.asarray(qd, np.float32).ravel())
        newton.eval_fk(self.model, s.joint_q, s.joint_qd, s)
        self._refresh_imu(s.joint_q.numpy(), s.joint_qd.numpy())
        self._external = -self._bias(s)

    def reset(self, vin=7.4, vin_drop_gain=0.0, yaw=0.0) -> None:
        """Standing start at the origin, as nav.sim: DEFAULT_POSE, trunk at SPAWN_Z."""
        self.vin = np.broadcast_to(np.float64(vin), (self.n,)).copy()
        self.gain = np.broadcast_to(np.float64(vin_drop_gain), (self.n,)).copy()
        yaw = np.broadcast_to(np.float64(yaw), (self.n,))
        q = np.zeros((self.n, self.nq))
        q[:, 2] = simmod.SPAWN_Z
        q[:, 5], q[:, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
        q[:, 7:] = simmod.DEFAULT_POSE
        self.target = np.tile(np.float64(simmod.DEFAULT_POSE), (self.n, 1))
        self.last_action = np.zeros((self.n, self.nv - 6), np.float32)
        self.prev_torque = np.zeros((self.n, self.nv - 6))      # motor, before the force limit
        self.applied = np.zeros((self.n, self.nv - 6))          # motor, after it
        self.set_joints(q, np.zeros((self.n, self.nv)))

    def _refresh_imu(self, q: np.ndarray, qd: np.ndarray) -> None:
        """Gyro and projected gravity of the trunk. Like MuJoCo's sensor data they are taken
        before an integration step, so after step() they are one substep behind the joints."""
        q, qd = q.reshape(self.n, self.nq), qd.reshape(self.n, self.nv)
        R = rotation(q[:, 3:7])
        self.gyro = to_body(R, qd[:, 3:6]).astype(np.float32)
        self.gravity_b = (-R[:, 2, :]).astype(np.float32)

    def trunk(self) -> dict:
        """The ground truth nav.sim reports, for every world."""
        q, qd = self.joints()
        R = rotation(q[:, 3:7])
        w = qd[:, 3:6]
        v_origin = qd[:, 0:3] - np.cross(w, np.einsum("nij,j->ni", R, self.com[0]))
        body_q = self.state.body_q.numpy().reshape(self.n, self.nbody, 7)
        foot_z = np.min([body_q[:, b, 2] + np.einsum("nj,j->n", rotation(body_q[:, b, 3:7])[:, 2, :], p)
                         for b, p in self.feet], axis=0)
        tilt = np.arccos(np.clip(R[:, 2, 2], -1.0, 1.0))
        height = q[:, 2] - foot_z
        finite = np.isfinite(q).all(1) & np.isfinite(qd).all(1)
        return dict(pos=q[:, :3], lin_vel_body=to_body(R, v_origin), ang_vel_body=to_body(R, w),
                    tilt=tilt, height=height, finite=finite,
                    fallen=(tilt > simmod.FALL_TILT_RAD) | (height < simmod.FALL_HEIGHT_M))

    # ------------------------------------------------------------------ policy
    def observe(self, command) -> np.ndarray:
        """(n, 61) observation, the layout of nav.policies.OBS_SLOTS."""
        q, qd = self.joints()
        c = np.zeros((self.n, 13), np.float32)
        c[:, 0:3] = command
        c[:, 3:7] = self.head_pose
        return np.concatenate([self.gyro, self.gravity_b,
                               q[:, 7:].astype(np.float32) - simmod.DEFAULT_POSE,
                               qd[:, 6:].astype(np.float32), self.last_action, c], axis=1).astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        rows = [obs] if self.batched else [obs[i : i + 1] for i in range(len(obs))]
        return np.concatenate([self.session.run([self.out_name], {self.in_name: r})[0] for r in rows])

    def step(self, command) -> np.ndarray:
        """One 50 Hz policy step in every world. Returns the observation fed to the policy."""
        obs = self.observe(command)
        self.last_action = self.act(obs).astype(np.float32)
        self.target = np.float64(simmod.DEFAULT_POSE + self.last_action * self.action_scale)
        for _ in range(self.decimation):
            self.substep()
        return obs

    # ------------------------------------------------------------------ physics
    def bam_torque(self, q: np.ndarray, dq: np.ndarray):
        """(motor torque, torque after the force limit, dry friction) as
        bam.mujoco.MujocoController.update computes them from the previous step."""
        act = self.bam.actuator
        drop = self.gain * np.abs(self.prev_torque).sum(1)
        act.vin = np.where(self.gain > 0, np.maximum(self.vin - drop, simmod.BAM_VIN_MIN),
                           self.vin)[:, None]
        torque = act.compute_torque(act.compute_control(self.target, q, dq, self.dt), True, q, dq)
        limit = (self.vin * self.kt / self.R)[:, None]
        friction, _ = self.bam.compute_frictions(self.applied, self._external, dq)
        return torque, np.clip(torque, -limit, limit), friction

    def _passive_torque(self, dq: np.ndarray, friction: np.ndarray) -> np.ndarray:
        """Dry and viscous friction for a solver that has no joint friction: oppose the velocity,
        with no more torque than stops the rotor (armature) in one step."""
        stop = np.abs(dq) * self.armature / self.dt
        return -np.sign(dq) * np.minimum(stop, friction) - self.bam.friction_viscous.value * dq

    def _bias(self, state) -> np.ndarray:
        """Gravity + Coriolis joint forces (MuJoCo's qfrc_bias), servo joints only."""
        newton.eval_inverse_dynamics_passive(self.model, state, gravity_force=self._gravity,
                                             coriolis_force=self._coriolis)
        return (self._gravity.numpy() + self._coriolis.numpy()).reshape(self.n, self.nv)[:, 6:]

    def _jacobian(self, state) -> np.ndarray:
        self._J = newton.eval_jacobian(self.model, state, J=self._J)
        return self._J.numpy()

    def contact_joint_force(self, J: np.ndarray, body_q: np.ndarray) -> np.ndarray:
        """J^T f of the contact forces of the last step, servo joints only (MuJoCo's contact part of
        qfrc_constraint). Zero for a solver that does not report contact forces."""
        tau = np.zeros((self.n, self.nv))
        if self.observables is None:
            return tau[:, 6:]
        c = self.contacts
        count = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
        force = self.observables.contact_f.numpy()[:count, :3]
        shape_body = self.model.shape_body.numpy()
        bodies = [shape_body[c.rigid_contact_shape0.numpy()[:count]],
                  shape_body[c.rigid_contact_shape1.numpy()[:count]]]
        points = [c.rigid_contact_point0.numpy()[:count], c.rigid_contact_point1.numpy()[:count]]
        for body, point, sign in zip(bodies, points, (1.0, -1.0)):
            keep = (body >= 0) & np.isfinite(force).all(1)
            b, f = body[keep], sign * force[keep]
            if not len(b):
                continue
            R = rotation(body_q[b, 3:7])
            arm = np.einsum("nij,nj->ni", R, point[keep] - self.com[b % self.nbody])
            wrench = np.concatenate([f, np.cross(arm, f)], axis=1)
            world, link = b // self.nbody, b % self.nbody
            rows = J[world[:, None], (link * 6)[:, None] + np.arange(6)]
            np.add.at(tau, world, np.einsum("ni,nij->nj", wrench, rows[:, :, : self.nv]))
        return tau[:, 6:]

    def substep(self) -> None:
        m = self.model
        s0, s1 = self.states
        q, qd = self.joints()
        torque, applied, friction = self.bam_torque(q[:, 7:], qd[:, 6:])
        joint_f = applied
        if self.solver_name in NATIVE_FRICTION:
            self._friction.reshape(self.n, self.nv)[:, 6:] = friction
            m.joint_friction.assign(self._friction)
            if self.solver_name != "steel":        # Steel reads the array each step
                self.solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        else:
            joint_f = applied + self._passive_torque(qd[:, 6:], friction)
        self._joint_f.reshape(self.n, self.nv)[:, 6:] = joint_f
        self.control.joint_f.assign(self._joint_f)
        bias = self._bias(s0)                       # at the state this step starts from
        J = self._jacobian(s0) if self.observables is not None else None
        body_q = s0.body_q.numpy().copy()
        self._refresh_imu(q, qd)

        s0.clear_forces()
        self.pipeline.collide(s0, self.contacts)
        extra = {"observables": self.observables} if self.observables is not None else {}
        self.solver.step(s0, s1, self.control, self.contacts, self.dt, **extra)
        if self.solver_name in MAXIMAL:
            newton.eval_ik(m, s1, s1.joint_q, s1.joint_qd)
        self.states = [s1, s0]

        self._external = -bias + self.contact_joint_force(J, body_q)
        self.prev_torque, self.applied = torque, applied
