# The walk in Newton

`nav/newton_sim.py` runs the `walk` policy (`alpha_walking.onnx`) in Newton 1.9.0, one world per
trial. It keeps nav.sim's scene file, BAM XL330 actuator, 61D observation, 50 Hz loop (4 x 5 ms)
and fall criteria. The default solver is `SolverKamino`, which does not use MuJoCo.

## Run (GPU PC)

    source training/pc/env.sh
    export PYTHONPATH=$NAV:$DUCK/tools/pytest MICRODUCK_ROOT=$DUCK/root \
           MICRODUCK_RL_ROOT=$DUCK/microduck_rl OMP_NUM_THREADS=2
    $PY -m tools.newton_walk --video reports/newton/walk.mp4        # 160 trials
    $PY -m pytest tests/test_newton_sim.py -q -p no:cacheprovider   # scoring test
    $DUCK/newton/.venv/bin/python -m pytest tests/test_newton_sim.py -q -p no:cacheprovider

The command writes `reports/newton/walk_<solver>.json`. `--reference FILE` with `--reference-only`
runs the nav.sim trials alone (CPU); a later run with the same FILE reuses them.

## Results (2027-01-01, RTX 3070 Ti, seeds 1000-1009, 160 trials, 8 s each)

A trial passes with no fall and velocity and yaw errors not above those of the nav.sim trial with
the same seed and number by more than 0.05 m/s and 0.17 rad/s. Required: 152.

| solver | dt (ms) | passes | falls | vel. error (m/s) | yaw error (rad/s) | wall (s) |
|---|---|---|---|---|---|---|
| nav.sim (reference) | 5 | - | 0 | 0.222 | 0.688 | - |
| **kamino** | 5 | **160** | 0 | 0.217 | 0.603 | 177 |
| mujoco (MuJoCo Warp, reference only) | 5 | 160 | 0 | 0.216 | 0.592 | 55 |
| steel | 5 | 122 | 0 | 0.206 | 0.552 | 66 |
| featherstone (`--contact-kd 10`) | 0.5 | 60 | 37 | 0.216 | 1.002 | 709 |
| xpbd, semi_implicit | 0.1 to 5 | 0 | all | - | - | - |

- First observation and action are equal to nav.sim's. Mass, joint order, limits, centres of mass
  and inertia match the MuJoCo model. BAM torque and friction match `MujocoController`.
- steel fails 38 trials, all of them turns in place (yaw error 1.02-1.04 against 0.77-0.83
  rad/s). The cause is not known.
- xpbd: non-finite at the first policy step. Measured cause: it has no joint armature. With the
  armature added to each link's inertia it stands for 2 s.
- semi_implicit: diverges in 3 substeps at 0.1 ms, also with no motor torque. Cause not isolated.
- featherstone: penalty contacts, no contact forces (so BAM's load friction gets no contact
  term) and no joint friction (applied as a torque). Which of these matters is not measured.

## Limits

- Kamino is beta in Newton 1.9.0; its authors advise against depending on it. A change of the
  Newton version needs a new run.
- Only the flat floor and the 14-joint model with `dynamics="infer"`. No jaw model, training
  dynamics, ball or apartment.
- The torque that BAM's load friction reads is -(gravity + Coriolis) + contact forces. It leaves
  out joint-limit forces.
- The margins compare with nav.sim, not with the command. nav.sim itself has 0.22 m/s mean
  velocity error at these commands.
- BAM and the policy run in NumPy on the CPU. This is an evaluator, not a training backend.
- The Newton venv has another BAM version and no scipy, trimesh or imageio-ffmpeg. These are
  loaded from the training venv, so the actuator code is nav.sim's.
- SensorCamera renders the MP4 without a display. `*.mp4` is not in git.
