# MicroDuck policy training progress

Date: 2026-12-27
Purpose: track the training of the 11 MicroDuck workloads, from submission through export and acceptance.
Machine record: training/kaggle/manifest.json (every dataset upload, kernel push, status and downloaded checkpoint). Pipeline: training/kaggle/{SPEC.md,ops.py,job.py}. Downloads: training/runs/<label>/v<N>/ (git-ignored).

## Lie-down retry, December 27 at 18:37 ET

The third pilot (model 3294) lost all 32 trials on seeds 1000–1001 between
10.18 and 10.24 seconds. The three saved failure traces show lateral projected
gravity crossing the 0.70 side-roll threshold during the rise. Median supported
hold was 6.51 seconds, descent speed 0.178 m/s and prone head contact 2.22%.
No trial ended standing.

The 200-update retry adds a training penalty for sideways tilt during recovery.
It uses the existing roll termination and keeps all evaluation rules intact.
The PC job shares the GPU lock. See `runs/repair_1227_merged_lie_retry/train.log`
and `repair_1227_merged/rise_training.log`. The queued evaluation reuses the
trained checkpoint. A successful training exit still requires a new screen.

## Recovery checks, December 27 at 18:30 ET

Bow model 4943 and the third lie-down pilot finished training. Pickup pilot B was
running. The student scored 153/160 with two losses on the reserved mjlab kick
test. Its teacher scored 157/160 with no losses. That meets the student's
relative criteria for this component. The complete student report is still pending.

For the merged checkout, check each result directory's `outcome` and the reports
behind it. The serial queue records commands in `jobs.done` even after an error.
An interrupted development evaluation is preserved before a retry. Exit 137 can
trigger one retry with one CPU thread after memory recovers. An existing final
directory prevents another reserved run. A CUDA allocation failure before the first
update can trigger one retry at half the environment count. The prior log remains
in the run directory with the `.oom` suffix. A failure after updates needs inspection.

The grasp report counts trials with a continuous two-second pinch above 5 mm
and no subsequent trial loss. It also records results per object. The outcome
`diagnostic_only` does not grant acceptance.

## PC pilots submitted December 27 at 18:10 ET

[Measurements before the pilots](reports/pc_1227_before_pilots.json) include the checkpoint
hashes, seeds and acceptance results. Only carry_walk has a verified final pass from this repair effort.
The three-skill student passed development. Its reserved evaluation began at 18:02 ET.

| Policy | Evidence | Current experiment |
|---|---|---|
| turn_fast | 63/160 in mjlab. Drift failed in 96 trials. | Evaluate model 5199 from the braking pilot with a 90 mm height floor. |
| bow_deep | Model 4744 passed 153/160 in development and 147/160 on reserved seeds. | Mix low voltage with the full range during training. Test the new 200-update pilot. |
| dance_steps | Model 4600 scored 145/160. Averaging nearby models scored 144/160. | Resume 4600 for 100 updates with a drift penalty near each landing. |
| pick_from_walk | 136/160. Drift failed in 22 trials. Pilot A regressed to 121/160. | Pilot B samples more fast walking starts to practice braking. |
| lie_down | Pilot 2 lost 32/32 trials. The fall check resumes after 10.8 seconds. | Screen pilot 3. If it already exceeds the allowed failures or losses, run 200 more updates with the lift aid tapered to zero by 10.68 seconds. |
| grasp_v2 and grasp_v3 | The scripted sphere probe held 894/1024 with 3 mm offsets but only 1/1024 with randomized dynamics and offsets. | Resume the c06 checkpoints for 150 updates each. Reward seating the object between the jaws and delay closure. Measure lift and continuous hold in 32 trials each. |

The PC uses WSL under `/root/microduck`. The isolated checkout is `repair_1227_merged`.
The GPU worker records its progress in `pilot_training.log` there. It shares the existing
GPU lock. The serial evaluator reads `evalq/jobs.queue` and records command exits in
`evalq/evalq.log`. A completed command can still have failing scores.

[The pilot runner](pc/pilot.sh) writes reports under `repair_1227_merged/results/<run>/`.
[The development check](pc/pilot_gate.py) requires matching ONNX hashes, verified export,
and passing mjlab and both nav reports on seeds 1000–1009 before running seeds 2000–2009
in the final subdirectory. The grasp screens measure behavior only. No pilot updates the lock.
The lie reset bank is `training/banks/rest.npz`, copied from `repair_1227g/inputs/lie_down/rest.npz`.

## PC repair run, 2026-12-27

**Accepted in simulation** — [carry_walk model 10998](reports/carry_walk_pc_10998.json)
passed seeds 2000–2009 and is in `policies.lock.json`. It scored 157/160 at 10 g,
158/160 at 25 g and 158/160 at 40 g in mjlab. Both nav modes scored 160/160
at each load. The command was 0.15 m/s with head pitch −0.2 rad. The load is
a force with the corresponding torque at the mouth. Free-object pickup remains unverified.

Seven jobs were submitted to the RTX 3070 Ti using [repair.queue](pc/repair.queue).
The table below records the previous acceptance run. The new checkpoints are candidates only.

| Task | Starting point | Change |
|---|---|---|
| bow_deep | bow_r4 | Increase the reward for keeping both feet down. |
| multi_skill_distilled | wide_r4 | Add eight seeds of student rollouts with teacher labels. Give the first second after switches five times the sampling weight. Keep walk, kick and squat. |
| turn_fast | turn_r4 | Measure displacement from the start of each turn command, including after pushes. |
| pick_from_walk | pick_r3 | Activate the payload during the rise, brake earlier and aim 22 mm above the floor. Old unloaded scores are not directly comparable. |
| dance_steps | dance_r4 | Penalize excessive clearance and stance-foot lifts. Train for five cycles with the evaluation push interval. |
| carry_walk | walker 9999 | Train around 0.15 m/s and score mouth movement relative to the trunk. |
| lie_down | c08 | Use the supported chest pose at 103 degrees pitch and about 37 degrees roll. Reset descent still counts. |

The PC checkout is `/root/microduck/repair_1227`. Windows starts WSL with the queue in the foreground.
A systemd-only launch stopped when WSL shut down. Its bow output remains in `runs/repair_1227_bow_deep_interrupted`.
Read `training/pc/repair.queue.log` for exit codes and `training/pc/repair.queue.done` for completed commands.
The run directories under `/root/microduck/runs/repair_1227_*` and `/root/microduck/distill/repair_1227_multi_skill_distilled`
hold checkpoints and evaluation reports. The queue runs development seeds 1000–1009 after training.
A successful command does not imply a passing score. The first run only tested carry in mjlab.
Keep the acceptance limits and policy lock unchanged until the candidates are verified.

### Second PC run

The first development tests used seeds 1000–1009. The new `repair_1227b` checkout
keeps the first checkpoints and reports intact. Training on the GPU and evaluation on the
CPU have separate logs. Check the individual reports for the pass flag and lost trials.

| Candidate | First development result in mjlab | Follow-up |
|---|---|---|
| bow_deep 3995 | 152/160 | Reserved trials scored 146/160 with zero losses and 160/160 in each nav mode. Train with more pushes, a roll cost and stronger foot contact. |
| dance_steps 3745 | 126/160 | Model 4494 scored 139/160 in mjlab, 157/160 and 147/160 in nav. All 13 infer losses followed the switch to walking. Try double support between beats and lower the right foot target. |
| pick_from_walk 4695 | 84/160 | Train both cycles for head contact. Brake across the initial 0.6 s and stabilize the rise. |
| turn_fast 5244 | 0/160 | Losses became non-finite at iteration 5048. Checkpoint 5000 scored 102/160 in mjlab, 143/160 and 157/160 in nav. The next run uses FP32 and rewards centered turns near walking height. |
| carry_walk 10998 | 156/160 at 10 g, 157/160 at 25 g, 156/160 at 40 g | Compare the policy and original walker under the same mouth wrench in both nav modes with `tools.carry_nav_accept`. |
| lie_down | CUDA graph capture failed at 4096 environments | The 2048-environment retry finished. Model 1998 scored 0/160 in all three runs. It never held the trunk on the ground. |
| multi_skill_distilled | Three-skill fit completed at epoch 230. Evaluation exited with code 137. | Isolate each mjlab batch in a fresh process. This candidate covers walk, kick and squat only. |

Both grasp jobs remain blocked by jaw geometry. In four trials each on seed 1138 the c06 exports
never lifted the object over 5 mm. Grasp scoring now checks for two-sided contact near the mouth
and reports the longest continuous hold separately from total time held.

The gravity-on tabletop probe in `training/pc/grip_probe.py --table` used an upright pinned
trunk, the head pitch actuator, and a free 20 g sphere. None of 480 approaches met the
two-second retention, lift, proximity and penetration checks. This is a diagnostic across
four contact models. It does not measure a walking robot picking up objects.

The `repair_1227c` checkout runs the turn retry. The `repair_1227d` checkout runs dance
and lie-down. Its `inputs/lie_down/model_1998.pt` is a simulation-only initialization built
with `python -m training.lie_seed` from the original model 1998. In a timing screen on
seed 1051, starting descent at phase 0.15 and reaching the target at 0.29 gave belly
contact in 7/8 trials and one six-second hold. None stood back up. PPO must learn recovery.

## Resources

- Kaggle GPU: 2x Tesla T4 (15360 MiB each) per kernel, `--accelerator NvidiaTeslaT4`.
- Weekly GPU quota: 30 h, refresh 2026-12-26.
- Session limit: 12 h.
- Each kernel trains two tasks at the same time, one task per GPU.
- Status labels in order: queued, submitted, running, trained, exported, evaluated, accepted. Also: blocked, paused.

## Previous status

Updated 2026-12-26. Simulation results only. Final test: seeds 2000-2009, 160 trials in each simulator, limits in
[reports/pass_marks.md](reports/pass_marks.md). A policy must pass in mjlab and in nav.sim (both dynamics modes).
Wilson intervals, commands, SHA-256, speed and causes: [FINAL_REPORT.md](FINAL_REPORT.md).

| # | task | status | best version | mjlab | nav.sim (training / infer) | remaining problem |
|---|---|---|---|---|---|---|
| 1 | turn_fast | failed, 2 corrections used | pc_r4 model_4495 | 43/160, 2 lost | 160 / 160 | drift per 90 deg is 1.7-3.2 cm (limit 2.0) under the evaluator's frequent pushes |
| 2 | kick_from_walk | **accepted**, in policies.lock.json | c03 model_1998 | 157/160, 0 lost | 160 / 160 | none |
| 3 | carry_walk | failed, not retrained: use the original walker | c10 model_10998 | 0/480, 74 lost (original walker 0/480, 24 lost) | not run | neither walker meets the speed and mouth limits |
| 4 | pick_from_walk | failed, 2 corrections used | pc_r3 model_3696 | 83/160, 1 lost | 66 / 25 | trunk drift while it stops from a walk; the head touches the floor in 28% of trials |
| 5 | lie_down | failed, not retrained | c08 model_999 | 0/160, 19 lost | 0 / 0 | the belly never carries the robot; the prone definition needs a user decision |
| 6 | deep_squat | **accepted**, in policies.lock.json | c10 model_1998 | 158/160, 0 lost | 160 / 160 | none |
| 7 | bow_deep | failed, 2 corrections used | pc_r4 model_3496 | 137/160, 0 lost | 160 / 160 | a foot lifts for a moment after a push |
| 8 | dance_steps | failed, 2 corrections used | pc_r4 model_2996 | 74/160, 0 lost | 66 / 27 | drift, foot height and lift rate |
| 9 | grasp_v2 | paused (user decision) | none | - | - | the simulated mouth cannot hold an object |
| 10 | grasp_v3 | paused (user decision) | none | - | - | same cause |
| 11 | multi_skill_distilled | failed 1 of 21 checks, stopped | w4 (models/combined), 3 skills: walk, kick_from_walk, deep_squat | walk 144/160, kick 154/160, squat 158/160: all at least 95% of the teacher | 160 / 160 for all skills and changes | walk to kick in mjlab: 157/160, but 3 lost (limit 2) |

Training now runs on one RTX 3070 Ti: 4096 environments, FP16, 1 model at a time, 40,148 steps/s (one T4: 21,400).
See [FINAL_REPORT.md](FINAL_REPORT.md) and training/pc/.

## Acceptance criteria

The approved limits are in [reports/pass_marks.md](reports/pass_marks.md). They replace the proposal of 2026-12-22.

## Excluded baselines

Not retrained. Source: reports/policy_baselines.json.

- roulade_user: 10/10 flat trials success with inversion and upright recovery.
- pick_user_20k: pickup reached and returned in 30/30 trials (base, payload, ball); sustained 5 mm ball lift 0/10 ball trials.
- velocity_rollers: 0/10 trials reached 0.3 m forward travel in 3 s at 0.2 m/s; 0 terminations.

## Log

- 2026-12-21 14:46 — progress document created; all 11 tasks queued; no Kaggle submissions yet.
- 2026-12-21 14:43 — GPU probe kernel microduck-probe v1: --accelerator NvidiaTeslaT4 = 2x T4 15360 MiB, driver 580.178.04, 4 CPU, 31 GB RAM, internet on.
- 2026-12-21 14:54 — local CPU checks: 11/11 PASS (python -m training.check).
- 2026-12-21 14:58 — env audit (training/reports/env_audit.md): no sign violations. Fixed F1 (lie_down bad_lie termination for supine/side), F2 (gesture height/still terms gated by uprightness), F4 (grasp lift needs object within 2.8 cm of mouth_tip), F7 (handoff rate caches from bank previous). training.test_audit_fixes: all PASS; training.check 11/11 PASS after fixes.
- 2026-12-21 15:00 — private dataset dylanvatanapradit/microduck-train-src created (sim 5cb94ac git archive, allowlisted nav training files, walk.npz sha 07c2adf0...).
- 2026-12-21 15:04 — microduck-preflight v1: GPU stack verified (torch 2.9.1+cu128, warp 1.12.0, mujoco 3.10.0, mujoco_warp 3.8.1, mjlab 1.3.0, rsl_rl 5.0.1, Python 3.12.15); all 10 tasks build and step 20x on cuda with finite obs [64,65]. All train steps failed: tyro cannot parse --gpu-ids 0 (exit 2). Fixed by dropping the flag (CUDA_VISIBLE_DEVICES pins the GPU). ~8 GPU-min used.
- 2026-12-21 15:14 — microduck-preflight v2 submitted (smoke 10 tasks, resume test + bench turn_fast GPU0, bench kick_from_walk GPU1).
- 2026-12-21 15:29 — microduck-preflight v2 complete: 10/10 task smokes trained on GPU, 35/35 checkpoints load. Resume verified in a fresh process (iter 4 -> 6, Adam step 100 -> 160, normalizer count 7680 -> 12288, common_step_counter 120 -> 192); --agent.max-iterations is ADDITIONAL on resume.
- 2026-12-21 15:29 — bench (steps/s, peak VRAM): turn_fast 4096 = 20.7k, 3.8 GB; 8192 = 17.9k, 8.9 GB. kick_from_walk 4096 = 20.0k, 4.3 GB; 8192 = 17.9k, 10.0 GB. 16384 killed (exit -9) during startup on both GPUs at under 7.2 GB VRAM; host RAM exhaustion suspected, not confirmed.
- 2026-12-21 15:30 — ONNX export parity on GPU checkpoint turn_fast model_4: max_abs_diff 1.5e-7, PASS (python -m training.verify_export).
- 2026-12-21 15:30 — quota used 0.38 h of 30 h. Quota is charged per session, not per GPU.
- 2026-12-21 15:31 — microduck-c01-turn-fast-kick v1 submitted: 8192 envs per GPU (user asked for maximum VRAM; largest size that ran), 1000 iterations, save every 50, seed 1, deadline 4 h. Estimated 3.1 h of training.
- 2026-12-21 15:55 — user chose 4096 envs per GPU. This is the size for the rest of the queue.
- 2026-12-21 15:56 — microduck-c01b-turn-fast-kick-4096 v1 submitted and running: 4096 envs per GPU, 1000 iterations from scratch, save every 50, seed 1, deadline 2.5 h. It replaces microduck-c01-turn-fast-kick v1 (8192), which is SUPERSEDED but still running and using quota: the Kaggle CLI has no cancel command and Chrome was not connected. The user must cancel it on its Kaggle page.
- 2026-12-21 17:28 — microduck-c01b-turn-fast-kick-4096 v1 complete: 1000 iterations each, 42 checkpoints downloaded, no NaN, all penalty terms <= 0. ONNX parity PASS for both model_999 (max_abs_diff 8.5e-7 turn_fast, 2.1e-6 kick). Quota used 3.91 h of 30 h (includes the superseded 8192 run, still running).
- 2026-12-21 17:37 — held-out evaluation, seeds 1000-1009 x 16 envs: kick_from_walk strikes 159/160, 0 falls. turn_fast FAILED in spite of mean reward 192: it exploits the instantaneous yaw rewards (steady twist on planted feet, then a fast snap back about 2 times per second; net yaw 0.03-0.39 rad/s for 1.57-2.5 rad/s commands). Not resumed.
- 2026-12-21 17:38 — microduck-c02-carry-pick-4096 v1 submitted and running: carry_walk GPU0, pick_from_walk GPU1, 4096 envs, 1000 iterations, save every 50, seed 1.
- 2026-12-21 17:45 — turn_fast rewards changed to net yaw (0.5 s filter): net_yaw_track 2.0, net_pivot 4.0, net_yaw_progress 2.0. training.test_turn_reward: honest turn 7.8-8.0 of 8, snap-back <= 0.07 (old terms paid it 4.8 of 6). training.check and training.test_audit_fixes PASS. evaluate.py now copies all recorded buffers and reports net_yaw_ratio and snapback_exploit. Source dataset version 3; private dataset microduck-ckpts created with kick c01b model_999.
- 2026-12-21 17:47 — microduck-c03-turn-fast-net-kick-r1 READY but not submitted: Kaggle refused it (limit of 2 GPU sessions; the superseded 8192 run holds one). Push command: python -m training.kaggle.ops push training/kaggle/specs/c03-turn-fast-net-kick-r1.json
- 2026-12-21 18:54 — superseded microduck-c01-turn-fast-kick v1 (8192 envs) ended by itself (complete). microduck-c03-turn-fast-net-kick-r1 v1 submitted and running: turn_fast from scratch on source version 3 (GPU0), kick_from_walk resumed from c01b model_999 for 1000 more iterations (GPU1). Quota used 6.55 h of 30 h.
- 2026-12-21 18:58 — 8192-env kick (c01 model_999) evaluated: 158/160 strikes, 0 falls, direction error 6.7 deg, 3.2 h of training against 1.5 h at 4096. Kept as a backup (reports/eval/kick_from_walk_c01_8192.json).
- 2026-12-21 19:05 — microduck-c02-carry-pick-4096 v1 complete (1000 iterations each, no NaN). microduck-c04-lie-squat-4096 v1 submitted and running.
- 2026-12-21 19:09 — first c02 evaluations were INVALID and were redone. (1) Two parallel exports raced on the shared output.onnx, so pick_from_walk got the carry_walk network; the parity check caught it, and verify_export now takes a lock. (2) evaluate.py pinned the head level, but carry_walk only trains with head pitch -0.2, which caused 160/160 falls; evaluate.py now uses -0.2.
- 2026-12-21 19:23 — valid c02 results: carry_walk 33/160 falls, pick_from_walk 0/160 falls. Specs ready: c05 bow_deep + dance_steps, c06 grasp_v2 + grasp_v3, c07 carry_walk + pick_from_walk resume. Submit in that order as slots free up.
- 2026-12-21 20:27 — c04 ended: deep_squat 1000 iterations OK. lie_down crashed at iteration 312 (NaN critic observation) after 2202 contact-buffer overflow warnings: nconmax was 35 with the all-collision robot. Fixed in tasks.py (nconmax 200, contact_sensor_maxmatch 500, 30 solver / 50 line-search iterations). Replay of the failing checkpoint: 0 overflows, finite rewards. training.check and training.test_audit_fixes PASS. No other run logged an overflow.
- 2026-12-21 20:34 — c03 complete and evaluated: turn_fast retrain works (snapback_exploit false); kick_from_walk at 1998 iterations 159/160 strikes. c05 (bow_deep, dance_steps) and c06 (grasp_v2, grasp_v3) submitted and running on source version 3. Next: c07 carry_walk + pick_from_walk resume, c08 turn_fast resume + lie_down from scratch. Quota used 9.79 h of 30 h.
- 2026-12-21 21:47 — c05 complete (bow_deep, dance_steps). c07 (carry_walk + pick_from_walk resume) submitted and running.
- 2026-12-21 21:55 — gesture reward fixes: contact sensor `found` is a match count, now used as found > 0 (dance_steps feet, lie_down belly); dance foot-height weight 3 to 6; bow_deep alignment sharpness 10 to 60. New training.test_contact_rewards. training.test_audit_fixes now compares the bow_deep side roll with the 25 deg bow target. All four check modules PASS. Source uploaded again.
- 2026-12-21 21:55 — evaluate.py baseline fixed: standing height is the nominal 0.115 m (it was the height at frame 0, while the robot was still dropping from spawn), foot lift is measured from the floor. Earlier recovery scores of 54-72% and the 5.7 cm squat depth were wrong; the table has the rescored values.
- Next: c08 turn_fast resume + lie_down from scratch, then c09 bow_deep resume + dance_steps from scratch.
- 2026-12-21 22:45 — c06 ended: grasp_v2 1000 iterations, grasp_v3 stopped by the job deadline at 878. Neither lifts an object. c08 (turn_fast resume, lie_down from scratch) submitted and running.
- 2026-12-21 23:03 — grip feasibility test on the CPU (robot root fixed, object between the open jaws, weight cancelled while the jaw closes): 0 objects held for 2 s in more than 1100 placements (spheres 6, 8, 11 mm radius, boxes, cylinders; pitch 0 and 60 deg). Both lips touch, then the object is squeezed out. Suspected: convex-hull collision shapes fill the hollow jaw. No more GPU time on grasp tasks until this is settled.
- 2026-12-21 23:12 — c07 complete (carry_walk and pick_from_walk to 1998). c09 (bow_deep resume, dance_steps from scratch) submitted and running. Quota used 15.17 h of 30 h.
- 2026-12-21 23:25 — carry comparison, 36 episodes of 8 s per command, 10/25/40 g, head pitch -0.2: original walker 0.117 / 0.207 / 0.253 m/s at commands 0.15 / 0.30 / 0.40 with 1/36 falls each; carry_walk c07 0.058 / 0.176 / 0.228 m/s with 7, 6, 4 of 36 falls. The original walking/model_9999.pt has the legacy 61-obs, 14-action layout, which upstream Patch 6 extends to 65/15 on load.
- 2026-12-21, late evening — grip study finished (local CPU only, raw data copied to training/runs/grip_study/). Causes: (1) the jaw collision shape is the convex hull of a U-shaped part, about 14 times the real volume; (2) secondary: with the current contact settings (pyramidal cone, impratio 1) a squeezed 20 g ball creeps down between two parallel plates at about 8 mm/s; elliptic cone with impratio 10 cuts that to 0.3 mm/s. (The study first reported a 289 mm drop in 2 s; an independent check gave 17 mm, so that number is wrong.) Best candidate: 32-piece jaw, stiffer contacts, 0.002 s timestep: holds 17/80 placements with the head level and 0/80 with the head 60 deg down. Holds barely depend on friction (17 at 1.2 and at 0.6), so the ball probably rests in the lower jaw and is not gripped. No correction accepted, nothing changed in the robot model. Grasp training stays paused.
- 2026-12-21 23:55 — user decisions: (1) carry_walk may start from a private copy of the original walking checkpoint; the original file stays unchanged. (2) Build multi_skill_distilled without grasp_v2 and grasp_v3. Checkpoint copy uploaded to the private dataset microduck-ckpts. Next submission: c10 (carry_walk from the walker copy + deep_squat resume).
- 2026-12-22 00:37 — user left for the night and asked for autonomous work. Queue state: c09 (bow_deep resume, dance_steps) and c10 (carry_walk from the walker copy, deep_squat resume) running. c08 finished: turn_fast 1998, lie_down 999.
- 2026-12-22 01:06 ET — c08 and c09 checked against the remote SHA-256 records and local export reports. All four exports pass parity. See reports/eval/*_c08.json and *_c09.json. Replaying all 700 c08 lie poses in scene_allcollisions.xml confirmed no torso support and at least 28.4 mm clearance. The revised reward requires belly contact without head support for full credit. The evaluation counts continuous five-second holds. CPU checks passed for all tasks, contact rewards, audit and turn tests.
- c11 uses source v7 and checkpoint dataset v6. The dance slot starts with a 64-world, five-iteration GPU smoke check. A failed smoke stops that slot. c12-bow-r2-lie-support is the next pair after c11, with the new lie reward and a bow resume. Check the source and checkpoint versions before submitting.
- For finished chunks run `python -m training.kaggle.finish LABEL` in the simulator venv. This fetches, checks both T4 slots and output hashes, verifies normalized exports and evaluates each task. Review the results before promotion. The existing legacy policy set stays separate.

- 2026-12-22 01:13 ET — Qwen runner stopped locally. Kaggle acknowledged cancellation and c11 v1 was submitted immediately. c10 and c11 both running. Kaggle reported 11.63 GPU hours remaining. No rollout or acceptance claims for running jobs.

## Colab continuation, 2026-12-22

- Overnight scheduling paused after the first check lacked access to the Mac. Kaggle c10 and c11 finished on dual T4s. All 91 checkpoint files loaded and all four final exports passed parity. In 160 simulations each, deep squat had zero falls with 4.87 cm lowering, dance had one fall and 25 mm lifts, turn had five falls with 2.0–2.7 cm drift per quarter turn, and carry had 19 falls. Use per-seed payload groups for carry because aggregate indexing crosses seed boundaries.
- 12:20 ET — submitted the authorized private input package to Colab session microduck-c12. SHA-256 c6ac6d892d1f60931ffc6ad07951123f135e8069eceb8cc0619ca60e35a66089. The single 15 GiB T4 runs training/colab/c12.json in order, using source v8 and the verified c09 bow model_1998. This replaces the pending Kaggle c12 plan. Do not launch a duplicate.
- 12:26 ET — both tasks passed GPU preflight. Bow passed the five-iteration smoke test and reached iteration 2000 of 2998. Lie-down waits behind bow and has its own smoke test. The Mac collector writes training/runs/colab-c12/ from /content/microduck-c12/out, checking SHA-256 on each transfer. See collector.log and job_report.json for current status. Use training.verify_export and training.evaluate on the final checkpoints. The two-GPU Kaggle finish command is not applicable to this single-GPU run.

## PC training, 2026-12-26

- Speed tests on the RTX 3070 Ti (FINAL_REPORT.md). Chosen: 4096 environments, FP16, 1 model at a time.
- Pass marks approved by the user before new scores were calculated. The evaluator now applies them for each trial (training/marks.py).
- nav.sim runs the 65/15 mouth-v1 policies with the jaw joint (nav/skill_policies.py, tools/nav_accept.py). The 61/14 path is unchanged.
- Corrections trained on the PC, scores on seeds 1000-1009 in mjlab: turn_fast 52 -> 27 -> 39; bow_deep 135 -> 110 -> 133; dance_steps 44 -> 46 -> 84; pick_from_walk 15 -> 12 -> 82 of 160. All four stopped after 2 corrections.
- The evaluator pushes turn_fast every 0.5-1.0 s; training pushes every 3-6 s. With the training interval pc_r4 passes 149/160. The limits do not say which schedule applies.
- pick_from_walk: `mouth_payload_force` has weight 0, and mjlab does not call such a term. The pick was trained and tested with an empty mouth. carry_walk uses its own load and is not affected.
- Combined policy (walk, kick_from_walk, deep_squat; the user lifted the approval steps; the agent chose to use only the teachers that passed). Versions:
  - r1, 256 x 256 network: walk too weak in mjlab.
  - w1 to w3, 512 x 512 x 256 network, 1 to 3 rounds of corrections: walk and squat good, but 7, 2 and 3 of 16 trials fell after the kick in nav.sim infer.
  - Cause: the student read the skill from its last action, not from the skill code. After a kick (right hip target near 7.2) it went on with the kick output. The error against the walker was 0.67 in that phase.
  - w4: 230,000 kick and squat states labelled with the walker (`training.distill relabel`). The error is 0.00 and there are no falls after the kick.
- The walk test of tools/distill_accept.py is a proposal, not an approved limit. Its commands are ones that the original walker follows (it stands still below about 0.22 m/s). The margins come from the walker against itself with 0.001 rad of noise (reports/eval/distill/walk_control.json).
