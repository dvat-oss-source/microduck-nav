# MicroDuck training handoff

See [PROGRESS.md](PROGRESS.md) for current private Kaggle runs and evaluation results. The command below downloads and evaluates both completed PPO slots. Use the simulator environment from the next section.

```sh
python -m training.kaggle.finish c09-bow-r1-dance-fix --offline
```

Omit `--offline` for new completed chunks. This checks both T4 devices, checkpoint hashes, normalized ONNX parity and held-out rollouts. Promotion is separate.

## Reproduce the CPU checks

Work from microduck-nav or the unpacked bundle root. Use Python 3.12 and the locked upstream environment. On this Mac the sibling checkout and virtual environment already exist. For a clean setup use the following commands.

```sh
git clone https://github.com/pollen-robotics/microduck_rl.git ../microduck_rl
git -C ../microduck_rl checkout 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
(cd ../microduck_rl && uv sync --frozen)
source ../microduck_rl/.venv/bin/activate
export DUCK_BANK="$PWD/training/banks/walk.npz"
python -m training.check
```

The checks reset three parallel worlds per task and step zero actions 20 times. They verify actor and action dimensions, finite observations and rewards, restored action history, payload bounds and a temporary student ONNX export against PyTorch. A passing check says nothing about learned performance, convergence or hardware safety.

The bank contains 20,000 stable forward-moving frames from atlantis_walk (MD5 5e13c5035d1cca4d8cf694c998c86532). It stores origin-relative root pose, world velocity, servo positions and velocities, two actions and right foot XY. It excludes actuator lag buffers and contact solver history. The bank is ignored by git and included in the handoff ZIP. Regenerate with the following command using the original project on the SSD.

```sh
export MICRODUCK_ROOT="/Volumes/TB SSD/mac-projects-2026-12-15/microduck"
python -m training.handoff "$MICRODUCK_ROOT/runs/finished_atlantis/walking/policy.onnx" "$DUCK_BANK"
```

## Tasks in queue order

| Task ID | Behavior and design assumptions |
|---|---|
| turn_fast | Zero translation, yaw commands up to ±2.5 rad/s, net-yaw tracking (0.5 s filter, prevents twist-and-snap-back) with drift penalty |
| kick_from_walk | Right-foot kick, ball positioned from the saved foot, standing reward delayed 0.3 s |
| carry_walk | Constant mouth-tip force and torque for a sampled 10–40 g load, head pitch command −0.2 rad |
| pick_from_walk | Ground-pick phase starts at zero, simulated payload on the rise |
| lie_down | Twelve-second down and up cycle from c12, trunk contact and stillness, all-collision model |
| deep_squat | Four-second cycle targeting 6.5 cm trunk height |
| bow_deep | Four-second cycle targeting 25° trunk pitch |
| dance_steps | 1.2-second beat cycle, alternating 24 mm foot lift and support contacts |
| grasp_v2 | Actuated jaw, free 20 g sphere, two-sided contact and lift rewards |
| grasp_v3 | Six discrete sphere, box and cylinder variants spanning 10–40 g, randomized placement, three cycles to retry |
| multi_skill_distilled | One-hot student with walking plus the eight non-grasp tasks |

Both walking handoffs ramp from 70% to 90% bank resets over 100,000 control steps. The remaining resets use each base task's normal initialization. Gesture targets and grasp geometry still require tuning. The grasp actor is blind to object location and relies on approach alignment. Carry approximates gravity and torque, without a free object. No end-to-end pick, carry and release result has been established.

## For Claude when training is authorized

Check CUDA, Warp and MuJoCo compatibility in the target environment first. Use a small run to verify optimization and persistence before scaling. Each task has its own experiment name and saves every 100 iterations. Copy checkpoints to durable storage. The example below would start training.

```sh
python -m training.launch turn_fast --env.scene.num-envs 64 --agent.max-iterations 5
python -m training.launch turn_fast --agent.resume True --agent.load-run RUN_DIR --agent.load-checkpoint model_100.pt
python -m training.export turn_fast --checkpoint-file /path/to/model_100.pt
```

Use the upstream normalized export with --mouth policy for the grasp tasks after verifying jaw control. New policies use the 65-observation, 15-action mouth-v1 layout. The current navigation simulator expects 61 and 14. The teacher adapter maps legacy observations and inserts a neutral jaw action. Deployment of new exports requires a mouth-aware runtime. Keep these exports out of the legacy lock pending evaluation.

## Train on a PC (WSL, one RTX 3070 Ti)

`training/pc/env.sh` has the paths. `queue.sh` runs the lines of a queue file one after the other and holds a GPU lock.

```sh
bash training/pc/train.sh turn_fast RUN_NAME 1000 [CHECKPOINT] [ENVS] [SEED]
bash training/pc/distill.sh RUN_NAME --skills walk,kick_from_walk,deep_squat --epochs 200 --fused --hidden 512,512,256 --batch 512 --lr 1e-3 --final-lr 1e-5
```

The setup is 4096 environments with FP16, 1 model at a time ([FINAL_REPORT.md](FINAL_REPORT.md)).

## Test a policy

```sh
python -m training.evaluate TASK POLICY.onnx --out REPORT.json      # mjlab, limits of reports/pass_marks.md
python -m tools.nav_accept TASK POLICY.onnx                        # nav.sim with the changes from and to walking
python -m tools.distill_accept STUDENT.pt --skills walk,kick_from_walk,deep_squat
```

## Distillation after teacher validation

Collect demonstrations for each name in training.distill.ORDER using a matching teacher. Each NPZ must be named after its skill. The student takes obs [B,65] and skill [B,9] and returns action [B,15]. The ONNX skills metadata defines the order. Intermediate commands use interpolated action targets. This regularizer still needs closed-loop transition testing. The fit command saves each epoch and accepts --resume with a higher total epoch count.

```sh
mkdir -p demos/train demos/heldout
python -m training.distill collect walk /path/to/walk.onnx demos/train/walk.npz --seed 12
python -m training.distill collect walk /path/to/walk.onnx demos/heldout/walk.npz --seed 1012
# Repeat with each validated non-grasp teacher, then stage the two splits.
python -m training.kaggle.ops stage-demos demos/train demos/heldout
# Optional: label skill states with the walker, so that the skill code decides (see relabel in distill.py).
python -m training.distill relabel kick_from_walk /path/to/walk.onnx demos/train
# After the private Kaggle fit, export the downloaded student.
python -m training.distill export model_distilled.pt student.onnx
```

## Existing model checks

Run python -m training.benchmark --out reports/new_baselines.json from the full nav checkout with MICRODUCK_ROOT set. The saved report includes elapsed times. Roulade succeeded in 10/10 flat trials with inversion and upright recovery. Pickup reached and returned in all 30 trials across unloaded, simulated payload and ball conditions. It sustained a 5 mm ball lift for 0.2 s in 0/10 ball trials. The rollers replay had zero terminations but 0/10 trials reached 0.3 m integrated forward travel in 3 s at 0.2 m/s. The current roller simulator has an extra jaw joint. Replay skips the upstream pose reward because its standard deviation vector lacks one element. Verify legacy model and morphology compatibility before drawing conclusions about the weights.
