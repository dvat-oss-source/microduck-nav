# MicroDuck training assignment

Start training MicroDuck on Kaggle GPUs via the Kaggle CLI. Execute the work and verify results. Start with turn_fast. Use only my available Kaggle quota, private datasets and private notebooks. No paid resources, public uploads, hardware deployment, credential sharing or local training. Local simulation, inference, packaging and evaluation are fine. Do not retrain existing models. Preserve working policies, prior runs and unrelated edits.

## Locate the project

- Work in .
- Read training/README.md, training/tasks.py, training/handoff.py, training/objects.py, training/distill.py, training/check.py, training/launch.py, training/export.py and reports/policy_baselines.json. Inspect current git status and any project instructions first.
- The portable source and bank are in ../microduck-training-handoff.zip. The ZIP excludes the upstream simulator, existing weights and full navigation checkout. Use live source if newer.
- Simulator checkout is ../microduck_rl, upstream https://github.com/pollen-robotics/microduck_rl at 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf. Use Python 3.12 and its frozen uv lock. Keep upstream modifications isolated.
- Original assets are under /Volumes/TB SSD/mac-projects-2026-12-15/microduck. Set MICRODUCK_ROOT accordingly. The existing walk teacher is runs/finished_atlantis/walking/policy.onnx under that root.
- Set DUCK_BANK to the absolute path to training/banks/walk.npz in each environment. This git-ignored file has 20,000 walking frames. Its SHA-256 is 07c2adf0a6c884ad2618c460b7cea37c5e62545341b551d2a7c505be623e7153. Validate shape, order, finite values and sampled resets. Do not substitute synthetic states.

## Start now

1. Check Kaggle CLI authentication, account quota, existing kernels, versions and running jobs. Reuse any matching valid run. Never print or upload credentials. Verify the live account's accelerator options and limits. Build missing submission, monitoring and artifact retrieval scripts in the project. Keep an explicit upload allowlist. Exclude secrets, .git, local environments, unrelated files and all unnecessary weights.
2. Run the local CPU checks from the nav root using the sibling simulator environment. They previously passed for ten tasks and a temporary student ONNX export. No optimization, CUDA, checkpoint-resume or real trained export was verified. Inspect reward signs, reset order, terminal masks, command sampling and action ranges. Fix concrete defects and rerun the affected checks.
   
   source ../microduck_rl/.venv/bin/activate
   export DUCK_BANK="$PWD/training/banks/walk.npz"
   python -m training.check

3. Stage a reproducible private Kaggle package using the pinned source and Linux-compatible dependencies. Never copy the Mac virtualenv. Verify accelerator, torch CUDA, Warp, MuJoCo, mjlab and rsl_rl versions, free VRAM, headless physics, finite observations and actual GPU simulation inside a private Kaggle preflight before full training. Configure writable caches and persistent output under /kaggle/working. Confirm the training process uses CUDA and avoid CPU fallback. Keep only one job active initially.
4. On Kaggle run this first small PPO test after checking the installed CLI flags. Use a single GPU. Verify that the optimizer updates, losses are finite, command ranges are correct, artifacts are written and at least one checkpoint can be reloaded.

   python -m training.launch turn_fast --env.scene.num-envs 64 --agent.max-iterations 5 --agent.save-interval 2 --agent.logger tensorboard

5. Test resume in a fresh process with the actual saved run and checkpoint. Verify restored iteration, optimizer, normalization and curriculum state. Confirm whether max-iterations is additional or total on resume. Test normalized ONNX export and compare outputs to checkpoint inference. Then start full turn_fast training. Do not wait for the other nine environments to finish GPU validation before starting the first full run. Report the private kernel reference, version, GPU, throughput, checkpoint location and current status once verified.

## Run control and recovery

Use the task's existing PPO settings as a starting point. Scale parallel environments based on measured throughput and memory. Run a small GPU smoke test per task before scaling. Estimate wall time from measured steps. Choose bounded chunks with time for final save and upload. Save at least every 100 iterations and more frequently if necessary. Kaggle working storage alone is temporary. Verify a completed private output version is retrievable before relying on it. Download each finished chunk, verify checksums and loadability, and attach the latest verified checkpoint to the next private run. Keep last-good and best-evaluated copies separately.

Use the installed Kaggle CLI help for kernels push, status, logs and output. Record run and dataset versions, code revision or hash, seed, hyperparameters, GPU, step, throughput, metrics, wall time, artifact paths and errors in a durable local manifest. Avoid duplicate submissions. On OOM reduce parallelism. On NaNs, reward exploitation, broken resets or persistent collapse, pause that task, diagnose and fix the cause, then resume from a clean checkpoint. Advance independent tasks where possible. Respect quota and rate limits. If interrupted, read the manifest and remote state first. Do not claim monitoring continues beyond the active session unless you have actually set up a working monitor.

## Training queue and evaluation

Run in the following order as dependencies and quota permit. Use held-out seeds, varied initial conditions and the relevant baseline. Track success counts and denominators, falls, completion time, joint limits, action smoothness and failure modes. Save representative simulation traces. Define any missing acceptance criteria before full runs and label them as proposed. High training reward alone is insufficient.

1. turn_fast — Track signed yaw commands up to ±2.5 rad/s, including reversals. Measure yaw error, 90-degree turn time, falls and drift. Aim for under 2 cm drift per 90 degrees.
2. kick_from_walk — Use actual mid-stride resets and the sampled right-foot ball position. Compare against stop-and-settle kicks. Report strike rate, ball direction and speed, recovery and handoff delay.
3. carry_walk — Evaluate the full 10–40 g range. Measure velocity tracking, stability and mouth motion. This task uses force and torque at the mouth. Physical retention requires a separate free-object test.
4. pick_from_walk — Verify phase-zero starts, restored action history, approach accuracy, floor contact, return to standing and time saved. Score actual pickup separately from reaching down.
5. lie_down — Verify controlled descent, belly contact, stable prone hold and standing recovery. Reject head-supported solutions.
6. deep_squat — Measure approximately 5 cm trunk lowering, balance, hold and recovery against the heuristic.
7. bow_deep — Target approximately 25 degrees of whole-body pitch, with stable feet and smooth recovery.
8. dance_steps — Evaluate alternating foot clearance, rhythm tracking, support contact and balance.
9. grasp_v2 — Verify jaw actuation and both contact sensors. Measure actual lift, retention and release of a free 20 g sphere. Check for contact or reward exploits.
10. grasp_v3 — Test six configured object variants spanning 10–40 g, varied placement and retries. Evaluate on held-out variations. The actor currently depends on external object alignment. Document this constraint.
11. multi_skill_distilled — Wait for validated teachers. Use training.distill.ORDER, which includes walking and the ten new skills. Collect demonstrations with training.distill collect, one matching NPZ per skill. Validate action scaling and command semantics. Use separate training and held-out trajectories. Fit on Kaggle, resume with --resume and export with training.distill export. Test the two-input ONNX contract, every individual skill and actual closed-loop switches. Target at least 95% of each expert's success rate and report regressions. Interpolated targets alone do not establish seamless transitions.

## Export, integration and reporting

Use python -m training.export TASK --checkpoint-file /actual/path/model_N.pt for individual trained models. Add --mouth policy for grasp only after verifying jaw control. Check observation normalization, joint order, metadata, numerical parity and finite outputs. Individual policies use 65 observations and 15 actions. The student takes obs [B,65] plus skill [B,11] and returns [B,15]. The old nav runtime accepts 61 observations and 14 actions. Keep new models separately versioned until a compatible runtime and simulation benchmarks pass. Never silently drop the mouth action or replace rollback models.

Existing baselines are excluded from training. roulade_user passed 10/10. pick_user_20k completed the motion but achieved 0/10 sustained lifts. velocity_rollers had no terminations but 0/10 forward-distance passes in the newer simulator. Check morphology and interface differences before recommending retraining. Do not retrain these three without a separate request.

After each chunk give me a short update with the job reference, evidence of progress, best checkpoint, benchmark results, quota remaining if visible, and next action. Keep running the queue while authorized resources are available. If blocked, state the exact issue, what is safely saved, and the command to resume. Finish with a per-policy results table and links to local artifacts. Clearly distinguish submitted, running, trained, exported, evaluated and accepted.
