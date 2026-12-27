# Final report

Two policies passed: kick_from_walk and deep_squat. They are in policies.lock.json. Eight of eleven heuristic rows passed (recover included). The combined policy passed 20 of 21 checks and failed 1, so it is not accepted. The other six policies failed.

Seeds 2000-2009. Policies: 16 trials for each seed. Limits: [reports/pass_marks.md](reports/pass_marks.md). The range is the Wilson 95% interval.
These are simulation results. They say nothing about the real robot.

## Policies

| policy | version | mjlab | nav.sim training | nav.sim infer | baseline in mjlab | result | remaining problem |
|---|---|---|---|---|---|---|---|
| turn_fast | pc_r4 | 43/160 (20.6-34.2%), 2 lost | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | none | fail | drift per 90 deg over 2.0 cm in 116 trials, under pushes every 0.5-1.0 s |
| kick_from_walk | c03 | 157/160 (94.6-99.4%), 0 lost | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | stop, then kick: 153/160 (91.2-97.9%), 1 lost | **pass** | none |
| carry_walk | c10 | 0/480 (0.0-0.8%), 74 lost | not run | not run | original walker: 0/480 (0.0-0.8%), 24 lost | fail | more losses than the original walker; use the original walker |
| pick_from_walk | pc_r3 | 83/160 (44.2-59.5%), 1 lost | 66/160 (33.9-49.0%), 0 lost | 25/160 (10.8-22.0%), 7 lost | stop, then pick: 134/160 (77.3-88.7%), 4 lost | fail | trunk drift over 2 cm in 77 trials; head contact in 28% of trials (limit 5%) |
| lie_down | c08 | 0/160 (0.0-2.3%), 19 lost | 0/160 (0.0-2.3%), 0 lost | 0/160 (0.0-2.3%), 0 lost | none | fail | no trial has a supported prone hold of 5 s |
| deep_squat | c10 | 158/160 (95.6-99.7%), 0 lost | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | crouch heuristic: 0/160 (0.0-2.3%), 3 lost | **pass** | none |
| bow_deep | pc_r4 | 137/160 (79.4-90.2%), 0 lost | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | none | fail | a foot loses contact for more than 2% of the time in 21 trials |
| dance_steps | pc_r4 | 74/160 (38.7-54.0%), 0 lost | 66/160 (33.9-49.0%), 2 lost | 27/160 (11.9-23.4%), 0 lost | none | fail | drift over 5 cm (56 trials), lift rate (29), foot height (28) |

carry_walk has 160 trials for each load of 10, 25 and 40 g. nav.sim does not support its load.
turn_fast and dance_steps hand back to the walker in mid-stride. They do not become still enough for the settled change.
nav.sim has no pushes and mjlab pushes the robot. That is the likely reason why turn_fast and bow_deep pass only in nav.sim.

## Heuristics (nav.sim, 10 seeds for each variant)

| heuristic | successes | falls | result |
|---|---|---|---|
| approach | ball 10/10 | 0 | **pass** |
| follow | static 10/10, moving 10/10 | 0 | **pass** |
| unstick | open 9/10, wall 10/10 | 0 | fail |
| crouch | stand 0/10 | 0 | fail |
| localize | apartment 0/10 | 0 | fail |
| lean | pitch 10/10, roll 10/10 | 0 | **pass** |
| tilt_head | stand 10/10 | 0 | **pass** |
| patrol | apartment 10/10 | 0 | **pass** |
| explore | apartment 10/10 | 0 | **pass** |
| kick | ball 10/10, refusal 10/10 | 0 | **pass** |
| recover (velstand) | back 10/10, front 10/10, side_left 10/10, side_right 10/10 | 0 | **pass** |

- unstick: 1 open-floor trial turned 50.8 deg (limit 52-68). A later correction got 39/40 on development seeds. It is not applied, because the limit of 2 corrections was reached.
- localize: the mean position error at convergence is 6.6 cm (limit 5).
- crouch: velstand does not follow the height command (0.06 mm). It needs a trained policy. deep_squat goes down 5 cm.

## Combined policy (multi_skill_distilled)

Result: fail, by one trial: walk to kick in mjlab lost 3 trials and the limit is 2. It was not trained again, because the reserved seeds are now used. Skills: walk, kick_from_walk, deep_squat (the teachers that passed, and the walker).
Rule: at least 95% of the successes of the teacher on the same seeds, and at most 2 more losses. A change: at least 152/160 and at most 2 lost.
The walk test is a proposal of the agent. It is not one of the approved limits.

| part | simulator | student | teacher | result |
|---|---|---|---|---|
| walk | mjlab | 144/160 (84.4-93.8%), 11 lost | 144/160 (84.4-93.8%), 16 lost | **pass** |
| walk | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| walk | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk | mjlab | 154/160 (92.1-98.3%), 1 lost | 157/160 (94.6-99.4%), 0 lost | **pass** |
| kick_from_walk | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat | mjlab | 158/160 (95.6-99.7%), 0 lost | 158/160 (95.6-99.7%), 0 lost | **pass** |
| deep_squat | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk: walk_to_skill | mjlab | 157/160 (94.6-99.4%), 3 lost | 159/160 (96.5-99.9%), 1 lost | fail |
| kick_from_walk: skill_to_walk | mjlab | 157/160 (94.6-99.4%), 0 lost | 159/160 (96.5-99.9%), 0 lost | **pass** |
| kick_from_walk: walk_to_skill | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk: skill_to_walk | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk: walk_to_skill | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| kick_from_walk: skill_to_walk | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat: walk_to_skill | mjlab | 159/160 (96.5-99.9%), 1 lost | 158/160 (95.6-99.7%), 2 lost | **pass** |
| deep_squat: skill_to_walk | mjlab | 159/160 (96.5-99.9%), 0 lost | 158/160 (95.6-99.7%), 0 lost | **pass** |
| deep_squat: walk_to_skill | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat: skill_to_walk | navsim_training | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat: walk_to_skill | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |
| deep_squat: skill_to_walk | navsim_infer | 160/160 (97.7-100.0%), 0 lost | 160/160 (97.7-100.0%), 0 lost | **pass** |

```sh
python -m tools.distill_accept models/combined/student.pt --skills walk,kick_from_walk,deep_squat \
    --seeds 2000-2009 --final --out-dir reports/eval/distill/final
```

## Training speed

| setup | steps/s | against one T4 |
|---|---|---|
| Kaggle T4, 4096 environments | 21,400 | 1.00 |
| RTX 3070 Ti, 1 model, 4096, original | 39,247 | 1.83 |
| **RTX 3070 Ti, 1 model, 4096, FP16 (used)** | **40,148** | **1.88** |
| RTX 3070 Ti, 1 model, 7296, FP16 | 45,448 | 2.12, rejected: learns worse for the same number of steps |
| RTX 3070 Ti, 2 models x 2048 | 24,457 in total | 1.14, rejected |
| RTX 3070 Ti, 2 models x 3072 | 29,959 in total | 1.40, rejected |

- Kept: FP16 (+2.2% at 4096, the learning result is the same for 2 seeds). For the distillation: fused AdamW (about 6% faster).
- Rejected: fused Adam for PPO (-0.3%), torch.compile (+0.7%), more environments, parallel models, FP16 for the distillation (46% slower).

## Causes of the failures

| policy | mjlab passes on seeds 1000-1009, before and after each correction | cause |
|---|---|---|
| turn_fast | 52, 27, 39 | The evaluator pushes every 0.5-1.0 s, training pushes every 3-6 s. The turn itself is correct. With the training push interval pc_r4 gets 149/160, with no pushes 158/160. |
| bow_deep | 135, 110, 133 | A foot lifts for a moment after a push. |
| dance_steps | 44, 46, 84 | The steps slide the robot sideways. The spin is corrected, the slide is only halved. |
| pick_from_walk | 15, 12, 82 | The mouth height is corrected. The robot still slides while it stops from a walk. The walker alone stops within 2 cm in only 51% of the trials. |
| lie_down | 0, no training | The reward and the pass mark accept different poses. More training would teach a rest that is twisted on one side of the chest. |
| carry_walk | 0 of 480, no training | The original walker is better: 24 lost against 74. |

## Decisions for the user

1. turn_fast: which push schedule applies? pass_marks.md does not say. The evaluator was not changed.
2. lie_down: may the neck base touch the floor? Must the drop at the reset count as descent speed? About 21% of the trials fail from that drop alone.
3. unstick: apply the later correction (39/40 on development seeds)?
4. pick_from_walk: is 2 cm of drift the correct limit for a pick out of a walk?

## Notes

- Agent choices: the walk test and its limits; a combined policy from only the teachers that passed; mid-stride change back for turn_fast and dance_steps; the IMU delay is at most 1 step in the mjlab change test.
- The combined policy moves the jaw itself. The separate policies leave the jaw to the robot program. Check this before a robot test.
- pick_from_walk was trained and tested with an empty mouth: its payload term has weight 0 in the task.
- 36 tests of the repository fail or cannot start. They also fail without these changes: they need files from an old folder or reports that are not in the repository. No test became worse.
- data/skill_contracts.json has a new entry `recover_velstand`. The benchmark compares the hash of this file, so it refuses the old frozen seed files. The file before the change is data/skill_contracts_before_20261226.json. Both are outside git.

## Repeat a result

Use the Python of microduck_rl/.venv at commit 5cb94ac. Set DUCK_BANK=training/banks/walk.npz. Set MICRODUCK_ROOT.
models/skills/TASK/VERSION.onnx has the same bytes as the export that was tested.

```sh
python -m training.evaluate turn_fast models/skills/turn_fast/pc_r4.onnx --seeds 2000-2009 --out reports/eval/final/turn_fast_pc_r4.json --overwrite
python -m tools.nav_accept turn_fast models/skills/turn_fast/pc_r4.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.baselines kick_from_walk --seeds 2000-2009 --out reports/eval/final/base_kick_from_walk.json --overwrite
python -m training.evaluate kick_from_walk models/skills/kick_from_walk/c03_model_1998.onnx --seeds 2000-2009 --baseline reports/eval/final/base_kick_from_walk.json --out reports/eval/final/kick_from_walk_c03.json --overwrite
python -m tools.nav_accept kick_from_walk models/skills/kick_from_walk/c03_model_1998.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.baselines carry_walk --seeds 2000-2009 --out reports/eval/final/base_carry_walk.json --overwrite
python -m training.evaluate carry_walk models/skills/carry_walk/c10_model_10998.onnx --seeds 2000-2009 --baseline reports/eval/final/base_carry_walk.json --out reports/eval/final/carry_walk_c10.json --overwrite
python -m training.baselines pick_from_walk --seeds 2000-2009 --out reports/eval/final/base_pick_from_walk.json --overwrite
python -m training.evaluate pick_from_walk models/skills/pick_from_walk/pc_r3.onnx --seeds 2000-2009 --baseline reports/eval/final/base_pick_from_walk.json --out reports/eval/final/pick_from_walk_pc_r3.json --overwrite
python -m tools.nav_accept pick_from_walk models/skills/pick_from_walk/pc_r3.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.evaluate lie_down models/skills/lie_down/c08_model_999.onnx --seeds 2000-2009 --out reports/eval/final/lie_down_c08.json --overwrite
python -m tools.nav_accept lie_down models/skills/lie_down/c08_model_999.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.evaluate deep_squat models/skills/deep_squat/c10_model_1998.onnx --seeds 2000-2009 --out reports/eval/final/deep_squat_c10.json --overwrite
python -m tools.nav_accept deep_squat models/skills/deep_squat/c10_model_1998.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.evaluate bow_deep models/skills/bow_deep/pc_r4.onnx --seeds 2000-2009 --out reports/eval/final/bow_deep_pc_r4.json --overwrite
python -m tools.nav_accept bow_deep models/skills/bow_deep/pc_r4.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python -m training.evaluate dance_steps models/skills/dance_steps/pc_r4.onnx --seeds 2000-2009 --out reports/eval/final/dance_steps_pc_r4.json --overwrite
python -m tools.nav_accept dance_steps models/skills/dance_steps/pc_r4.onnx --seeds 2000-2009 --final --out-dir reports/eval/final/nav --overwrite
python tools/measure_actions.py --seeds 2000-2009 --out-dir reports/eval/final/heuristics
```

| policy | version | ONNX SHA-256 |
|---|---|---|
| turn_fast | pc_r4 | `cbab1e608fa10f500d45c81d64a3289002ab4f8bd4c0995b1fdf6a7f7343d0a5` |
| kick_from_walk | c03 | `b94517e800858d750d13673e29feaa1e733716187d3ac294856dd9cd6ee7e712` |
| carry_walk | c10 | `1312eb2f70822fb906882ca21a8d980f8b123a9729bea770ec6924ba93a5e735` |
| pick_from_walk | pc_r3 | `688d45f62e3fa09c375832d9e8c0a7ea177eadcc6b6a7a105ab1e59ae9901e78` |
| lie_down | c08 | `0627bf6cb320690eb8a2de1cf9a5b196f209ec4cad73c1ecdd5043cbf73fc010` |
| deep_squat | c10 | `e6b20c16d67794da714fc039ad9b6d90f2aef061e859935f9191fde9670257d6` |
| bow_deep | pc_r4 | `0d1b4a7e7e49de370ba680f4b127d4bf56e0854ecda30c5f066cc9b7c64d5997` |
| dance_steps | pc_r4 | `951c736c8d24dad3b998e21f38e84fa08301f846df338eb2fc6a06596f95011a` |
| original walker (carry_walk baseline) | walkinit | `f129c6ea0b9566102162fa40198e6e25e9495860a49ed5d21f5472ae411d7c29` |
| combined | deep_squat.onnx | `fa60b5506733f0380dc19cb5e4c20b70fe2a188fb134f9be0d207952edf85539` |
| combined | kick_from_walk.onnx | `6d37959adc7ed66192e55484e654417e5ee31b624a6d733dd89215e412da3458` |
| combined | student.pt | `c18b652c27d49b695044e99b6219b128300b6761f7f786a713ba475390e3736d` |
| combined | walk.onnx | `c29456c0e94fb2bc85265cdcc497547779e71b901a5163caf469406156d97914` |
