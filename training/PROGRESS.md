# MicroDuck policy training progress

Date: 2026-12-26
Purpose: track the training of the 11 MicroDuck workloads, from submission through export and acceptance.
Machine record: training/kaggle/manifest.json (every dataset upload, kernel push, status and downloaded checkpoint). Pipeline: training/kaggle/{SPEC.md,ops.py,job.py}. Downloads: training/runs/<label>/v<N>/ (git-ignored).

## Resources

- Kaggle GPU: 2x Tesla T4 (15360 MiB each) per kernel, `--accelerator NvidiaTeslaT4`.
- Weekly GPU quota: 30 h, refresh 2026-12-26.
- Session limit: 12 h.
- Each kernel trains two tasks at the same time, one task per GPU.
- Status labels in order: queued, submitted, running, trained, exported, evaluated, accepted. Also: blocked, paused.

## Status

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
