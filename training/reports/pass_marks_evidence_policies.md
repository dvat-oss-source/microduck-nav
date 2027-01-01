# MicroDuck policy pass marks: evidence and proposal

Status: PROPOSAL, not approved. No policy, simulation or evaluation was run to make this file. All values were read from files or are simple arithmetic on them. All paths are under . unless stated.

## 0. Rules that apply to every row

- Test set: seeds 2000-2009 x 16 = 160 trials per policy, per simulator. mjlab and nav.sim must each pass on their own. Do not pool them.
- A lost trial (fall, other termination, non-finite state) is a failed trial. It stays in every denominator.
- Every trial gate is checked on each trial. The aggregate means in the table are extra conditions, not a substitute.
- "mjlab now": A = training.evaluate reports it today. S = a small code change can measure it. No row is impossible to simulate; section 2 lists the old physical claims that are.
- Per-trial values are not saved today. evaluate.py needs one common change: write per-env arrays and a success count with its Wilson interval.

### What a fall count excludes (n = 160)

| falls | 95% Wilson upper bound on true fall rate |
|---|---|
| 0 | 2.3% (exact one-sided: 1.9%) |
| 1 | 3.5% |
| 2 | 4.4% |
| 4 | 6.3% |
| 5 | 7.1% |

"0 falls" therefore does not show a zero fall rate. A rate above the bound is excluded; a rate below it is not. A 0-fall gate also fails a policy with a true rate of 0.5% in 55% of tests (1 - 0.995^160).

Success gate: 152/160 has Wilson interval 90.4% to 97.4%.

## 1. Criteria

| # | policy | metric (JSON key if it exists) | pass mark | unit | denominator | reason | source | mjlab now |
|---|---|---|---|---|---|---|---|---|
| 1 | turn_fast | common.falls + common.other_terminations | <= 2 | lost trials | 160 per simulator | Dynamic stepping turn with 5 command steps in 20 s. 2/160 excludes a true fall rate above 4.4%. | training/evaluate.py:66,383-385 | A (two keys, sum them) |
| 2 | turn_fast | task.{+1.57,-1.57,+2.5,-2.5}.net_yaw_ratio | 0.90 to 1.10 | ratio (each label) | mean over trial segments | Old 10% rule applied to net heading rate. Instantaneous error includes gait sway, which the task filters out (0.5 s). | training/evaluate.py:437; training/tasks.py:34-45 | A |
| 3 | turn_fast | task.{"+2.5 before reversal","-2.5 reversal"}.net_yaw_ratio | 0.85 to 1.10 | ratio | mean over segments | A 0.2 s linear reversal from -w to +w inside a 1.5 s segment costs 13% of net angle (arithmetic). | training/evaluate.py:65-67,437 | A |
| 4 | turn_fast | task.<label>.turned_90_fraction | = 1.0 | fraction | all segments, 6 labels | Every command must complete a quarter turn (old criterion). | training/evaluate.py:431 | A |
| 5 | turn_fast | task.<label>.time_to_90_s_median | <= 1.25 (1.57 rad/s); <= 0.85 (2.5 rad/s) | s | segments that reached 90 deg | Ideal 1.00 s and 0.63 s, plus 0.2 s start or reversal lag. | training/evaluate.py:433 | A |
| 6 | turn_fast | task.<label>.drift_per_90_m_mean | <= 0.020 | m | segments that reached 90 deg (all must) | Old 2 cm limit. Stock velstand primitives moved about 2.6 cm (+1.0 rad/s) and 6 cm (-1.0) per 90 deg (net displacement scaled from a 1.2 s run), so a dedicated turn skill must do better than the walker. | training/evaluate.py:434; data/primitives_velstand.json:854,1190; training/PROGRESS.md:44 | A |
| 7 | turn_fast | task.<label>.reverse_frame_fraction and task.snapback_exploit | <= 0.15; false | fraction; bool | live frames; per run and per seed | Guard against the twist-and-snap-back exploit seen on 2026-12-21. | training/evaluate.py:438-444 | A |
| 8 | turn_fast | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): no fall; every segment reaches 90 deg; trial net ratio inside the bands; trial mean drift <= 2 cm | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 9 | kick_from_walk | common.falls + common.other_terminations | <= 1 | lost trials | 160 per simulator | Single-support strike. Stock kick contracts had 0 falls in 245 trials per foot (Wilson upper 1.5%). 1/160 excludes above 3.5%. | data/skill_contracts.json:20-24 | A (two keys, sum them) |
| 10 | kick_from_walk | task.strike_rate | >= 0.95 (152/160) | fraction | 160, all mid-stride | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target; denominator must be mid-stride only | training/evaluate.py:466; training/handoff.py:40 | A (but mix of standing starts: S) |
| 11 | kick_from_walk | task.ball_direction_error_deg_struck_mean | <= 15 | deg | struck trials | Old value; half of the 30 deg success cone used by the kick contracts. | training/evaluate.py:469; training/PROGRESS.md:45; data/skill_contracts.json protocol.kick_success | A |
| 12 | kick_from_walk | task.ball_speed_peak_m_s_struck_mean | 0.6 to 1.0 | m/s | struck trials | Task target speed 0.8 m/s, +-25%; training also penalizes overshoot. | training/evaluate.py:468; ../microduck_rl/src/mjlab_microduck/tasks/microduck_ball_kick_env_cfg.py:104 | A |
| 13 | kick_from_walk | per trial: ball displacement over 2 s after strike; direction error | >= 0.30 m; <= 30 deg | m; deg | per trial | Same definition as the stock kick contracts, so the baseline is comparable. | data/skill_contracts.json protocol.kick_success | S |
| 14 | kick_from_walk | per trial: end state at 6 s, trunk tilt and height | < 5 deg and >= 0.105 m | deg; m | 160 | Recovery to standing without reset (old criterion), same thresholds as gesture recovery. | training/evaluate.py:536 | S |
| 15 | kick_from_walk | median time, walking reset to ball speed > 0.2 m/s, minus stop-then-kick baseline | <= -0.1 | s | struck trials of both arms | Stop-then-kick needs at least the 5-step (0.1 s) settle gate before it can kick; the combined skill has no value if it saves less. | nav/sim.py:74; training/PROGRESS.md:45 | S |
| 16 | kick_from_walk | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): mid-stride start; no fall; displacement >= 0.30 m; direction <= 30 deg; standing at end | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 17 | carry_walk | task.payload_{10,25,40}g.falls (plus common.other_terminations) | <= 4 per load | lost trials | 160 per load (480 per simulator); today about 53 | The original walker fell in 1/36 (2.8%) on mixed loads; 4/160 = 2.5% is not worse than that. It excludes a rate above 6.3%. | training/PROGRESS.md:99; training/evaluate.py:488 | A per seed group; S for 160 per load |
| 18 | carry_walk | task.payload_<g>.forward_velocity_mean_m_s | >= 0.105 | m/s at 0.15 command | per load, per-seed groups | 90% of the original walker (0.117 m/s); also 70% of the command. | training/evaluate.py:487; training/PROGRESS.md:99 | A (per_seed only; aggregate grouping is wrong) |
| 19 | carry_walk | task.payload_<g>.velocity_error_m_s | <= 1.0 x original walker, same seeds and load | ratio | per load | Value includes gait sway, so no absolute limit is meaningful. Baseline is not on file. | training/evaluate.py:486 | A (baseline run needed) |
| 20 | carry_walk | new: mouth_tip position excursion in trunk frame, peak deviation from its mean | < 10 | mm peak | per trial | Old limit kept. mouth_tip_ang_speed_rad_s is an angular speed and cannot be compared with mm. | training/PROGRESS.md:46; training/evaluate.py:489 | S |
| 21 | carry_walk | per trial: 10 s mean forward velocity | >= 0.105 with no fall | m/s | 160 per load; need >= 152 each | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | training/PROGRESS.md:46 | S |
| 22 | pick_from_walk | common.falls + common.other_terminations | <= 0 | lost trials | 160 per simulator | Feet stay planted after the stop; stock pick_user_20k had 0/30 falls. 0/160 excludes above 2.3%. | reports/policy_baselines.json:84-109 | A (two keys, sum them) |
| 23 | pick_from_walk | task.min_mouth_height_m (and per trial) | <= 0.0278 | m | 160 | Baseline pick_user_20k median 22.8 mm plus the old 5 mm tolerance. | reports/policy_baselines.json:89; training/evaluate.py:499; training/PROGRESS.md:47 | A (mean); S (per trial) |
| 24 | pick_from_walk | task.envs_with_head_contact_fraction | <= 0.05 (8/160) | fraction of trials | 160 | Training penalizes head force > 1 N; baseline had 0/30. 5% allows the same miss rate as the success gate. | reports/policy_baselines.json:90; training/evaluate.py:501,70 | A |
| 25 | pick_from_walk | per trial: trunk drift from hand-off to cycle end | <= 0.020 | m | 160 | Pick contract position tolerance is +-2 cm; more drift puts the mouth off the object. | data/skill_contracts.json pick.tol_half | S |
| 26 | pick_from_walk | per trial: tilt and height at end of the 4 s cycle | < 5 deg and >= 0.105 m; >= 152 | deg; m; trials | 160 | Return to standing (old criterion); ground-pick tasks report no recovery metric now. | training/evaluate.py:495-515,536 | S |
| 27 | pick_from_walk | median time, walking reset to lowest mouth height, minus stop-then-pick baseline | <= -0.1 | s | 160 per arm | Same reason as kick: minimum settle gate of the baseline. | nav/sim.py:74 | S |
| 28 | pick_from_walk | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): mid-stride start; no fall; mouth <= 27.8 mm; no head contact; drift <= 2 cm; standing at end | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 29 | lie_down | common.falls + common.other_terminations | <= 1 | lost trials | 160 per simulator | Slow motion but it passes through a large pitch. 1/160 excludes above 3.5%. other_terminations must count: supine and side lie end there, not in falls. | training/tasks.py:146-149; training/evaluate.py:283 | A (two keys, sum them) |
| 30 | lie_down | task.supported_prone_5s_episodes | >= 152 | episodes | 160 | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target. Supported = belly contact, no head contact, pitch >= 65 deg, continuous 5 s. | training/evaluate.py:544-550; training/PROGRESS.md:48 | A |
| 31 | lie_down | task.longest_supported_prone_s_mean | >= 5.0 | s | 160 | Old 5 s hold; the task leaves 5.52 s at the prone target. | training/evaluate.py:551; training/tasks.py:156-157 | A |
| 32 | lie_down | task.head_floor_contact_prone_fraction | <= 0.01 | fraction of frames | prone-window frames | No head support (old criterion); 1% of the window is about 0.07 s of contact noise. | training/evaluate.py:553 | A |
| 33 | lie_down | task.recovered_at_cycle_end_fraction (and per trial) | >= 0.95 | fraction | cycle ends; lost trials count as not recovered | Standing recovery (old criterion): tilt < 5 deg, trunk within 1 cm of 0.115 m. | training/evaluate.py:536,541 | A (denominator fix: S) |
| 34 | lie_down | new: peak downward trunk speed (0.1 s average) | <= 0.10 | m/s | per trial | Controlled descent. Target path peaks at 1.5 x 0.084 m / 3.24 s = 0.039 m/s; 2.5x margin. | training/tasks.py:157-159,186 | S |
| 35 | lie_down | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): not lost; >= 5 s supported prone; no head support; standing at final cycle end; descent limit | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 36 | deep_squat | common.falls + common.other_terminations | <= 0 | lost trials | 160 per simulator | Quasi-static, both feet planted. 0/160 excludes above 2.3%. | training/PROGRESS.md:49 | A (two keys, sum them) |
| 37 | deep_squat | task.lowering_error_m | <= 0.010 | m | 160 | Old 5 cm +-1 cm (0.115 to 0.065 m trunk height). | training/evaluate.py:555-556; training/tasks.py:186 | A |
| 38 | deep_squat | task.trunk_height_drop_m (per trial) | 0.040 to 0.060 | m | 160 | Same band; the lower edge is twice the heuristic Crouch depth (0.02 m), so the skill adds real range. | training/evaluate.py:538; nav/actions/behaviors.py:373 | A (mean); S (per trial) |
| 39 | deep_squat | new: hold-window time with lowering inside 0.040 to 0.060 m | >= 1.2 of 1.36 | s per cycle | per trial, both cycles | Phase 0.33 to 0.67 of 4 s is 1.36 s. The present drop is a single-frame maximum. | training/evaluate.py:525; training/tasks.py:157 | S |
| 40 | deep_squat | task.recovered_at_cycle_end_fraction | >= 0.95 | fraction | 320 cycle ends | Hold and recovery (old criterion). | training/evaluate.py:541 | A |
| 41 | deep_squat | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): no fall; hold time met; standing at both cycle ends | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 42 | bow_deep | common.falls + common.other_terminations | <= 0 | lost trials | 160 per simulator | Planted-feet posture move. 0/160 excludes above 2.3%. | training/PROGRESS.md:50 | A (two keys, sum them) |
| 43 | bow_deep | task.pitch_error_deg | <= 3.0 | deg | hold-window frames | Target 25 deg (0.436 rad). 3 deg is 12% of target and well under the 17 deg gap to the heuristic bow (about 8 deg). | training/evaluate.py:559-561; training/tasks.py:181; nav/actions/behaviors.py:8,377 | A |
| 44 | bow_deep | task.both_feet_contact_fraction | >= 0.98 | fraction | live frames | Stable feet (old criterion); 2% of 8 s is 0.16 s of contact flicker. | training/evaluate.py:562 | A |
| 45 | bow_deep | task.recovered_at_cycle_end_fraction | >= 0.95 | fraction | 320 cycle ends | Smooth recovery: upright within 5 deg at each cycle end. | training/evaluate.py:541 | A |
| 46 | bow_deep | new: signed forward pitch and \|roll\| in hold window | pitch 22 to 28; roll <= 5 | deg | per trial | abs(pitch) now accepts a backward bow; roll is not checked. | training/evaluate.py:524,558 | S |
| 47 | bow_deep | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): no fall; forward pitch 22-28 deg; feet down; standing at both cycle ends | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 48 | dance_steps | common.falls + common.other_terminations | <= 1 | lost trials | 160 per simulator | Dynamic single support. 1/160 excludes above 3.5%. | training/PROGRESS.md:51 | A (two keys, sum them) |
| 49 | dance_steps | task.foot_clearance_left_m and _right_m | 0.018 to 0.030 | m (each foot) | 160 | Target 24 mm; +-6 mm is half the 12 mm reward tracking width. | training/evaluate.py:579-580; training/tasks.py:174 | A |
| 50 | dance_steps | task.lift_onsets_per_s_left and _right | 0.75 to 0.92 | 1/s (each foot) | 160 | Old 10% rhythm limit on 1/1.2 s = 0.833. | training/evaluate.py:581-583; training/tasks.py:18; training/PROGRESS.md:51 | A |
| 51 | dance_steps | task.dominant_foot_switches_per_s | >= 1.35 | 1/s | 160 | Perfect alternation in 6 s gives 9 switches = 1.5/s; 10% margin. | training/evaluate.py:584 | A |
| 52 | dance_steps | new: fraction of time with both feet off the floor | <= 0.02 | fraction | live frames | Support contact maintained (old criterion). both_feet_contact_fraction cannot show this. | training/evaluate.py:585; training/tasks.py:173 | S |
| 53 | dance_steps | new: fraction of lifts on the commanded foot and half-beat | >= 0.90 | fraction | all lifts | Rate alone does not show timing with the beat. | training/tasks.py:166-167 | S |
| 54 | dance_steps | new: trunk horizontal displacement over 6 s | <= 0.05 | m | per trial | A dance in place must stay within about half a body length (judgement, no baseline). | none (judgement) | S |
| 55 | dance_steps | per-trial success (all per-trial gates of this policy; new key, e.g. task.success_count): no fall; both clearances and rates in band; on-beat; no flight phase | >= 152 | trials | 160 per simulator | 95% observed; Wilson lower bound 90.4% clears the old 18/20 = 90% target | nav/stats.py wilson_ci; training/PROGRESS.md:40-54 | S |
| 56 | multi_skill_distilled | per skill: student success count / teacher success count (walk + 8 skills) | >= 0.95 (every skill) | ratio | 160 per skill, same seeds as teacher | Old criterion, made paired. With a teacher at 152 the student needs 145. | training/PROGRESS.md:54; training/distill.py:14-16 | S |
| 57 | multi_skill_distilled | per skill: common.falls + other_terminations | <= teacher count + 2 | lost trials | 160 per skill | Cloning must not add falls; 2 trials is within sampling noise at this size. | nav/stats.py | S |
| 58 | multi_skill_distilled | per skill: every numeric gate of that teacher except falls | pass | - | 160 | A success count alone can hide a metric loss. | this file | S |
| 59 | multi_skill_distilled | switch tests walk->skill and skill->walk (16 directions): success | >= 152 each | trials | 160 per direction | Same success gate as the skills; switching is where the two-input policy differs from the teachers. | training/PROGRESS.md:54; training/distill.py:216-223 | S (no switch harness exists) |
| 60 | multi_skill_distilled | switch tests: falls | <= 2 per direction | falls | 160 | Excludes a switch fall rate above 4.4%. | nav/stats.py | S |
| 61 | multi_skill_distilled | two-input ONNX parity (obs[B,65], skill[B,9]) against checkpoint | rtol 1e-4, atol 1e-5 | - | export probe | Tolerance already in the exporter. | training/distill.py:269 | A (export step, not evaluate) |

## 2. What training.evaluate cannot measure now

All items below are "small code change" unless marked CANNOT.

| policy | not measurable now |
|---|---|
| all | per-trial values and success count; Wilson interval in the report |
| turn_fast | per-trial net ratio, drift and time; drift over the whole segment (only up to the first 90 deg); heading error at segment end |
| kick_from_walk | which trials started mid-stride; mid-stride-only run; ball displacement; first-strike time; which body struck the ball; end-of-run standing; stop-then-kick baseline arm |
| carry_walk | 160 trials per load (payload flag); correct aggregate groups; mouth excursion in mm; distance and heading; baseline walker values |
| pick_from_walk | mid-stride flag; recovery to standing; drift; time to lowest mouth; horizontal mouth position. CANNOT: actual pickup with the present mouth model |
| lie_down | descent speed; recovery with lost trials in the denominator; which termination ended a trial |
| deep_squat | hold duration and height in hold window; feet contact; drift |
| bow_deep | signed pitch; roll; foot slip |
| dance_steps | both-feet-off time; beat phase; drift |
| multi_skill_distilled | two-input ONNX (only the one-input export_skill files fit evaluate.py); walk skill (not in TASKS); any switch test; teacher-paired comparison |

CANNOT be measured by either simulator:
- Retention of a free carried object, and actual pickup, with the present mouth collision model. The jaw collision shape is a convex hull and no tested setting held an object (training/PROGRESS.md log, 2026-12-21 grip study). The carry payload is only an applied force (training/tasks.py:99-110).
- Anything about the real robot.

## 3. What nav.sim cannot measure now

nav.sim cannot run any of the 9 policies today: it accepts only 61 observations and 14 actions (nav/policies.py:200-202), and the new policies are 65/15. So every row in section 1 is currently unmeasurable in nav.sim.

Common changes: 65-slot observation and 15-action mouth layout; a mouth-capable robot model (both current nav.sim models have 14 servos, nav/sim.py:52-56, 205-217); the task action clip; lock entries; per-task phase period; a 160-trial harness with a fixed seed-to-trial rule (proposal: seed x 1000 + index).

| policy | extra nav.sim work (all code changes) |
|---|---|
| turn_fast | the TURN_CYCLE schedule and yaw integration; drift |
| kick_from_walk | walking hand-off with no settle gate (force_switch exists, nav/sim.py:724); ball placed from the swing foot as in handoff.py:71-82; ball metrics |
| carry_walk | mouth payload force; fixed head pitch -0.2 |
| pick_from_walk | walking hand-off; mouth_tip height; head contact force |
| lie_down | all-collision robot with trunk-floor and head contact; fall rule must exempt the prone window (nav/sim.py:68-69 calls tilt > 60 deg a fall) |
| deep_squat | height and recovery metrics |
| bow_deep | signed pitch, roll, foot contact |
| dance_steps | foot site height, contacts, 1.2 s phase |
| multi_skill_distilled | second ONNX input (skill code) or nine export_skill files; switch harness |

Note: nav.sim randomizes only battery voltage, sag, start yaw and (training mode) delays (nav/sim.py:417, 435-437). Its 160 trials may be nearly identical, so its Wilson interval overstates the evidence. Report the spread too.

Fall rules also differ: mjlab counts tilt > 60 deg (projected gravity z > -0.5) or fell_over; nav.sim counts tilt > 60 deg or trunk height < 0.020 m.

## 4. Existing raw results

Seeds 1000-1009 only. These were used for checkpoint selection and are not acceptance evidence. grasp files are left out. bow_deep c12 and lie_down c12 were not read. reward_sums are left out. multi_skill_distilled has no result file. Results may come from earlier versions of the task definitions. The *.trace.npz files hold env 0 of seed 1000 (time, root pose, 15 joint positions); they have no contacts, ball or success flag and were not used for any mark.

| file | policy | checkpoint | seeds x envs | seconds | falls | other terminations | note |
|---|---|---|---|---|---|---|---|
| bow_deep_c05.json | bow_deep | c05_model_999/bow_deep.onnx | 10 x 16 | 8.0 | 2/160 | 0/160 |  |
| bow_deep_c09.json | bow_deep | c09_model_1998/bow_deep.onnx | 10 x 16 | 8.0 | 10/160 | 0/160 |  |
| carry_walk.json | carry_walk | model_999/carry_walk.onnx | 10 x 16 | 10.0 | 33/160 | 0/160 | first scratch run |
| carry_walk_c07.json | carry_walk | c07_model_1998/carry_walk.onnx | 10 x 16 | 10.0 | 19/160 | 0/160 |  |
| carry_walk_c10.json | carry_walk | c10_model_10998/carry_walk.onnx | 10 x 16 | 10.0 | 19/160 | 0/160 |  |
| dance_steps_c05.json | dance_steps | c05_model_999/dance_steps.onnx | 10 x 16 | 6.0 | 0/160 | 0/160 |  |
| dance_steps_c09.json | dance_steps | c09_model_999/dance_steps.onnx | 10 x 16 | 6.0 | 1/160 | 0/160 |  |
| dance_steps_c11.json | dance_steps | c11_model_1998/dance_steps.onnx | 10 x 16 | 6.0 | 1/160 | 0/160 |  |
| deep_squat_c04.json | deep_squat | c04_model_999/deep_squat.onnx | 10 x 16 | 8.0 | 0/160 | 0/160 |  |
| deep_squat_c10.json | deep_squat | c10_model_1998/deep_squat.onnx | 10 x 16 | 8.0 | 0/160 | 0/160 |  |
| kick_from_walk.json | kick_from_walk | model_999/kick_from_walk.onnx | 10 x 16 | 6.0 | 0/160 | 0/160 |  |
| kick_from_walk_c01_8192.json | kick_from_walk | c01_8192_model_999/kick_from_walk.onnx | 10 x 16 | 6.0 | 0/160 | 0/160 |  |
| kick_from_walk_c03.json | kick_from_walk | c03_model_1998/kick_from_walk.onnx | 10 x 16 | 6.0 | 0/160 | 0/160 |  |
| lie_down.json | lie_down | scratchpad/random_policy.onnx | 10 x 4 | 2.0 | 40/40 | 0/40 | NOT A RESULT: random_policy.onnx smoke file |
| lie_down_c04.json | lie_down | c04_model_300/lie_down.onnx | 10 x 16 | 14.0 | 105/160 | 55/160 | diverged simulation (crashed run) |
| lie_down_c08.json | lie_down | c08_model_999/lie_down.onnx | 10 x 16 | 14.0 | 1/160 | 14/160 | older cycle length (14 s run) |
| pick_from_walk.json | pick_from_walk | model_999/pick_from_walk.onnx | 10 x 16 | 8.0 | 0/160 | 0/160 |  |
| pick_from_walk_c07.json | pick_from_walk | c07_model_1998/pick_from_walk.onnx | 10 x 16 | 8.0 | 0/160 | 0/160 |  |
| turn_fast.json | turn_fast | model_999/turn_fast.onnx | 10 x 16 | 20.0 | 1/160 | 0/160 | old snap-back policy, lacks net_yaw keys |
| turn_fast_c03.json | turn_fast | c03_model_999/turn_fast.onnx | 10 x 16 | 20.0 | 8/160 | 0/160 |  |
| turn_fast_c08.json | turn_fast | c08_model_1998/turn_fast.onnx | 10 x 16 | 20.0 | 11/160 | 0/160 |  |
| turn_fast_c11.json | turn_fast | c11_model_2997/turn_fast.onnx | 10 x 16 | 20.0 | 5/160 | 0/160 |  |

min / mean / max are over the 10 per-seed values. Count keys (falls, segments) are per seed.

| file | metric | min | mean | max |
|---|---|---|---|---|
| bow_deep_c05.json | common.episodes | 16 | 16 | 16 |
| bow_deep_c05.json | common.falls | 0 | 0.2 | 1 |
| bow_deep_c05.json | common.fall_fraction | 0 | 0.0125 | 0.0625 |
| bow_deep_c05.json | common.other_terminations | 0 | 0 | 0 |
| bow_deep_c05.json | common.episode_length_s | 7.609 | 7.953 | 8 |
| bow_deep_c05.json | common.action_rate_msq | 0.0002409 | 0.0005773 | 0.001674 |
| bow_deep_c05.json | common.joint_limit_hits_per_episode | 382.1 | 394.6 | 397.2 |
| bow_deep_c05.json | common.joint_limit_frame_fraction | 0.9873 | 0.9891 | 0.9905 |
| bow_deep_c05.json | task.trunk_height_drop_m | 0.0005625 | 0.001248 | 0.002788 |
| bow_deep_c05.json | task.pitch_max_deg | 20.08 | 21.19 | 23.66 |
| bow_deep_c05.json | task.cycle_ends_evaluated | 30 | 31.7 | 32 |
| bow_deep_c05.json | task.recovered_at_cycle_end_fraction | 0.9375 | 0.9875 | 1 |
| bow_deep_c05.json | task.pitch_hold_deg | 18.74 | 19.03 | 19.44 |
| bow_deep_c05.json | task.pitch_error_deg | 5.831 | 6.057 | 6.267 |
| bow_deep_c05.json | task.both_feet_contact_fraction | 0.9824 | 0.9904 | 0.9953 |
| bow_deep_c09.json | common.episodes | 16 | 16 | 16 |
| bow_deep_c09.json | common.falls | 0 | 1 | 2 |
| bow_deep_c09.json | common.fall_fraction | 0 | 0.0625 | 0.125 |
| bow_deep_c09.json | common.other_terminations | 0 | 0 | 0 |
| bow_deep_c09.json | common.episode_length_s | 7.354 | 7.753 | 8 |
| bow_deep_c09.json | common.action_rate_msq | 0.0003423 | 0.001297 | 0.002062 |
| bow_deep_c09.json | common.joint_limit_hits_per_episode | 364.4 | 385.1 | 398.4 |
| bow_deep_c09.json | common.joint_limit_frame_fraction | 0.9866 | 0.9884 | 0.9895 |
| bow_deep_c09.json | task.trunk_height_drop_m | 0.0005801 | 0.001189 | 0.002135 |
| bow_deep_c09.json | task.pitch_max_deg | 25.14 | 27.61 | 29.49 |
| bow_deep_c09.json | task.cycle_ends_evaluated | 28 | 30.5 | 32 |
| bow_deep_c09.json | task.recovered_at_cycle_end_fraction | 0.9032 | 0.9769 | 1 |
| bow_deep_c09.json | task.pitch_hold_deg | 23.39 | 23.65 | 23.84 |
| bow_deep_c09.json | task.pitch_error_deg | 1.516 | 1.653 | 1.909 |
| bow_deep_c09.json | task.both_feet_contact_fraction | 0.9874 | 0.9913 | 0.9956 |
| carry_walk.json | common.episodes | 16 | 16 | 16 |
| carry_walk.json | common.falls | 1 | 3.3 | 5 |
| carry_walk.json | common.fall_fraction | 0.0625 | 0.2062 | 0.3125 |
| carry_walk.json | common.other_terminations | 0 | 0 | 0 |
| carry_walk.json | common.episode_length_s | 8.416 | 8.971 | 9.726 |
| carry_walk.json | common.action_rate_msq | 0.01301 | 0.01496 | 0.01635 |
| carry_walk.json | common.joint_limit_hits_per_episode | 425.2 | 451.6 | 488.3 |
| carry_walk.json | common.joint_limit_frame_fraction | 0.9906 | 0.995 | 0.9972 |
| carry_walk.json | task.payload_10g.envs | 6 | 6 | 6 |
| carry_walk.json | task.payload_10g.velocity_error_m_s | 0.1649 | 0.1688 | 0.1757 |
| carry_walk.json | task.payload_10g.forward_velocity_mean_m_s | 0.08004 | 0.08701 | 0.09294 |
| carry_walk.json | task.payload_10g.falls | 0 | 1.3 | 3 |
| carry_walk.json | task.payload_10g.mouth_tip_ang_speed_rad_s | 0.8426 | 0.9243 | 1.035 |
| carry_walk.json | task.payload_25g.envs | 5 | 5 | 5 |
| carry_walk.json | task.payload_25g.velocity_error_m_s | 0.1614 | 0.1679 | 0.1781 |
| carry_walk.json | task.payload_25g.forward_velocity_mean_m_s | 0.08438 | 0.1005 | 0.1191 |
| carry_walk.json | task.payload_25g.falls | 0 | 1 | 2 |
| carry_walk.json | task.payload_25g.mouth_tip_ang_speed_rad_s | 0.7357 | 0.9073 | 1.037 |
| carry_walk.json | task.payload_40g.envs | 5 | 5 | 5 |
| carry_walk.json | task.payload_40g.velocity_error_m_s | 0.1571 | 0.1694 | 0.1746 |
| carry_walk.json | task.payload_40g.forward_velocity_mean_m_s | 0.07298 | 0.0905 | 0.108 |
| carry_walk.json | task.payload_40g.falls | 0 | 1 | 2 |
| carry_walk.json | task.payload_40g.mouth_tip_ang_speed_rad_s | 0.8111 | 0.8923 | 1.027 |
| carry_walk.json | task.velocity_error_m_s_all | 0.1649 | 0.1685 | 0.1723 |
| carry_walk_c07.json | common.episodes | 16 | 16 | 16 |
| carry_walk_c07.json | common.falls | 0 | 1.9 | 4 |
| carry_walk_c07.json | common.fall_fraction | 0 | 0.1187 | 0.25 |
| carry_walk_c07.json | common.other_terminations | 0 | 0 | 0 |
| carry_walk_c07.json | common.episode_length_s | 9.398 | 9.697 | 10 |
| carry_walk_c07.json | common.action_rate_msq | 0.008691 | 0.009752 | 0.011 |
| carry_walk_c07.json | common.joint_limit_hits_per_episode | 475.1 | 488.4 | 500.8 |
| carry_walk_c07.json | common.joint_limit_frame_fraction | 0.9957 | 0.9959 | 0.996 |
| carry_walk_c07.json | task.payload_10g.envs | 6 | 6 | 6 |
| carry_walk_c07.json | task.payload_10g.velocity_error_m_s | 0.1675 | 0.1757 | 0.1806 |
| carry_walk_c07.json | task.payload_10g.forward_velocity_mean_m_s | 0.04543 | 0.0559 | 0.06416 |
| carry_walk_c07.json | task.payload_10g.falls | 0 | 0.6 | 1 |
| carry_walk_c07.json | task.payload_10g.mouth_tip_ang_speed_rad_s | 0.6527 | 0.7398 | 0.8522 |
| carry_walk_c07.json | task.payload_25g.envs | 5 | 5 | 5 |
| carry_walk_c07.json | task.payload_25g.velocity_error_m_s | 0.1614 | 0.1677 | 0.177 |
| carry_walk_c07.json | task.payload_25g.forward_velocity_mean_m_s | 0.04652 | 0.06301 | 0.07981 |
| carry_walk_c07.json | task.payload_25g.falls | 0 | 0.7 | 2 |
| carry_walk_c07.json | task.payload_25g.mouth_tip_ang_speed_rad_s | 0.6808 | 0.7978 | 0.8744 |
| carry_walk_c07.json | task.payload_40g.envs | 5 | 5 | 5 |
| carry_walk_c07.json | task.payload_40g.velocity_error_m_s | 0.1629 | 0.173 | 0.1793 |
| carry_walk_c07.json | task.payload_40g.forward_velocity_mean_m_s | 0.05569 | 0.06798 | 0.09047 |
| carry_walk_c07.json | task.payload_40g.falls | 0 | 0.6 | 2 |
| carry_walk_c07.json | task.payload_40g.mouth_tip_ang_speed_rad_s | 0.6772 | 0.8273 | 0.8746 |
| carry_walk_c07.json | task.velocity_error_m_s_all | 0.1663 | 0.1723 | 0.1767 |
| carry_walk_c10.json | common.episodes | 16 | 16 | 16 |
| carry_walk_c10.json | common.falls | 0 | 1.9 | 5 |
| carry_walk_c10.json | common.fall_fraction | 0 | 0.1187 | 0.3125 |
| carry_walk_c10.json | common.other_terminations | 0 | 0 | 0 |
| carry_walk_c10.json | common.episode_length_s | 8.878 | 9.457 | 10 |
| carry_walk_c10.json | common.action_rate_msq | 0.008854 | 0.009611 | 0.01092 |
| carry_walk_c10.json | common.joint_limit_hits_per_episode | 447.6 | 479.4 | 502.4 |
| carry_walk_c10.json | common.joint_limit_frame_fraction | 0.9944 | 0.9953 | 0.9959 |
| carry_walk_c10.json | task.payload_10g.envs | 6 | 6 | 6 |
| carry_walk_c10.json | task.payload_10g.velocity_error_m_s | 0.1707 | 0.1799 | 0.1866 |
| carry_walk_c10.json | task.payload_10g.forward_velocity_mean_m_s | 0.0554 | 0.06502 | 0.07653 |
| carry_walk_c10.json | task.payload_10g.falls | 0 | 0.8 | 3 |
| carry_walk_c10.json | task.payload_10g.mouth_tip_ang_speed_rad_s | 0.7684 | 0.8798 | 0.9789 |
| carry_walk_c10.json | task.payload_25g.envs | 5 | 5 | 5 |
| carry_walk_c10.json | task.payload_25g.velocity_error_m_s | 0.1668 | 0.1761 | 0.1844 |
| carry_walk_c10.json | task.payload_25g.forward_velocity_mean_m_s | 0.06717 | 0.07682 | 0.09119 |
| carry_walk_c10.json | task.payload_25g.falls | 0 | 0.7 | 1 |
| carry_walk_c10.json | task.payload_25g.mouth_tip_ang_speed_rad_s | 0.7968 | 0.925 | 1.128 |
| carry_walk_c10.json | task.payload_40g.envs | 5 | 5 | 5 |
| carry_walk_c10.json | task.payload_40g.velocity_error_m_s | 0.1633 | 0.1728 | 0.1839 |
| carry_walk_c10.json | task.payload_40g.forward_velocity_mean_m_s | 0.07179 | 0.08396 | 0.09461 |
| carry_walk_c10.json | task.payload_40g.falls | 0 | 0.4 | 1 |
| carry_walk_c10.json | task.payload_40g.mouth_tip_ang_speed_rad_s | 0.8603 | 0.9665 | 1.205 |
| carry_walk_c10.json | task.velocity_error_m_s_all | 0.1709 | 0.1765 | 0.1828 |
| dance_steps_c05.json | common.episodes | 16 | 16 | 16 |
| dance_steps_c05.json | common.falls | 0 | 0 | 0 |
| dance_steps_c05.json | common.fall_fraction | 0 | 0 | 0 |
| dance_steps_c05.json | common.other_terminations | 0 | 0 | 0 |
| dance_steps_c05.json | common.episode_length_s | 6 | 6 | 6 |
| dance_steps_c05.json | common.action_rate_msq | 0.003882 | 0.00408 | 0.004392 |
| dance_steps_c05.json | common.joint_limit_hits_per_episode | 649.3 | 654.5 | 659.3 |
| dance_steps_c05.json | common.joint_limit_frame_fraction | 0.9827 | 0.9854 | 0.9881 |
| dance_steps_c05.json | task.trunk_height_drop_m | 0.003925 | 0.004305 | 0.004976 |
| dance_steps_c05.json | task.pitch_max_deg | 4.161 | 4.449 | 4.781 |
| dance_steps_c05.json | task.cycle_ends_evaluated | 80 | 80 | 80 |
| dance_steps_c05.json | task.recovered_at_cycle_end_fraction | 0.9875 | 0.9975 | 1 |
| dance_steps_c05.json | task.foot_clearance_left_m | 0.01703 | 0.01729 | 0.01772 |
| dance_steps_c05.json | task.foot_clearance_right_m | 0.007038 | 0.007392 | 0.007719 |
| dance_steps_c05.json | task.lift_onsets_per_s_left | 0.8333 | 0.8542 | 0.8646 |
| dance_steps_c05.json | task.lift_onsets_per_s_right | 0 | 0.001042 | 0.01042 |
| dance_steps_c05.json | task.dominant_foot_switches_per_s | 0 | 0.002083 | 0.02083 |
| dance_steps_c05.json | task.both_feet_contact_fraction | 0.6221 | 0.6354 | 0.6423 |
| dance_steps_c09.json | common.episodes | 16 | 16 | 16 |
| dance_steps_c09.json | common.falls | 0 | 0.1 | 1 |
| dance_steps_c09.json | common.fall_fraction | 0 | 0.00625 | 0.0625 |
| dance_steps_c09.json | common.other_terminations | 0 | 0 | 0 |
| dance_steps_c09.json | common.episode_length_s | 5.886 | 5.989 | 6 |
| dance_steps_c09.json | common.action_rate_msq | 0.0002043 | 0.0004899 | 0.00128 |
| dance_steps_c09.json | common.joint_limit_hits_per_episode | 291.2 | 295.4 | 296.8 |
| dance_steps_c09.json | common.joint_limit_frame_fraction | 0.9788 | 0.9863 | 0.9894 |
| dance_steps_c09.json | task.trunk_height_drop_m | 0.0006475 | 0.001093 | 0.002461 |
| dance_steps_c09.json | task.pitch_max_deg | 2.242 | 2.928 | 5.629 |
| dance_steps_c09.json | task.cycle_ends_evaluated | 78 | 79.8 | 80 |
| dance_steps_c09.json | task.recovered_at_cycle_end_fraction | 0.9744 | 0.9962 | 1 |
| dance_steps_c09.json | task.foot_clearance_left_m | 0.00513 | 0.006016 | 0.007372 |
| dance_steps_c09.json | task.foot_clearance_right_m | 0.00512 | 0.006156 | 0.009201 |
| dance_steps_c09.json | task.lift_onsets_per_s_left | 0 | 0.005074 | 0.0299 |
| dance_steps_c09.json | task.lift_onsets_per_s_right | 0 | 0.001495 | 0.01495 |
| dance_steps_c09.json | task.dominant_foot_switches_per_s | 0 | 0.001495 | 0.01495 |
| dance_steps_c09.json | task.both_feet_contact_fraction | 0.979 | 0.9915 | 0.9948 |
| dance_steps_c11.json | common.episodes | 16 | 16 | 16 |
| dance_steps_c11.json | common.falls | 0 | 0.1 | 1 |
| dance_steps_c11.json | common.fall_fraction | 0 | 0.00625 | 0.0625 |
| dance_steps_c11.json | common.other_terminations | 0 | 0 | 0 |
| dance_steps_c11.json | common.episode_length_s | 5.964 | 5.996 | 6 |
| dance_steps_c11.json | common.action_rate_msq | 0.01392 | 0.0144 | 0.01547 |
| dance_steps_c11.json | common.joint_limit_hits_per_episode | 783.9 | 789.6 | 795.1 |
| dance_steps_c11.json | common.joint_limit_frame_fraction | 0.9862 | 0.9884 | 0.9898 |
| dance_steps_c11.json | task.trunk_height_drop_m | 0.007266 | 0.007614 | 0.007861 |
| dance_steps_c11.json | task.pitch_max_deg | 4.773 | 5.342 | 7.429 |
| dance_steps_c11.json | task.cycle_ends_evaluated | 79 | 79.9 | 80 |
| dance_steps_c11.json | task.recovered_at_cycle_end_fraction | 0.9625 | 0.9888 | 1 |
| dance_steps_c11.json | task.foot_clearance_left_m | 0.0249 | 0.0254 | 0.02811 |
| dance_steps_c11.json | task.foot_clearance_right_m | 0.02498 | 0.02567 | 0.02672 |
| dance_steps_c11.json | task.lift_onsets_per_s_left | 0.8333 | 0.8339 | 0.8389 |
| dance_steps_c11.json | task.lift_onsets_per_s_right | 0.8333 | 0.8349 | 0.8438 |
| dance_steps_c11.json | task.dominant_foot_switches_per_s | 1.499 | 1.5 | 1.5 |
| dance_steps_c11.json | task.both_feet_contact_fraction | 0.2648 | 0.2708 | 0.2844 |
| deep_squat_c04.json | common.episodes | 16 | 16 | 16 |
| deep_squat_c04.json | common.falls | 0 | 0 | 0 |
| deep_squat_c04.json | common.fall_fraction | 0 | 0 | 0 |
| deep_squat_c04.json | common.other_terminations | 0 | 0 | 0 |
| deep_squat_c04.json | common.episode_length_s | 8 | 8 | 8 |
| deep_squat_c04.json | common.action_rate_msq | 0.0006121 | 0.000637 | 0.0006745 |
| deep_squat_c04.json | common.joint_limit_hits_per_episode | 984.8 | 992.7 | 999.8 |
| deep_squat_c04.json | common.joint_limit_frame_fraction | 0.9881 | 0.9896 | 0.9908 |
| deep_squat_c04.json | task.trunk_height_drop_m | 0.04893 | 0.04904 | 0.04911 |
| deep_squat_c04.json | task.pitch_max_deg | 5.224 | 5.488 | 5.781 |
| deep_squat_c04.json | task.cycle_ends_evaluated | 32 | 32 | 32 |
| deep_squat_c04.json | task.recovered_at_cycle_end_fraction | 0.9688 | 0.9875 | 1 |
| deep_squat_c04.json | task.lowering_error_m | 0.0008906 | 0.0009642 | 0.001066 |
| deep_squat_c10.json | common.episodes | 16 | 16 | 16 |
| deep_squat_c10.json | common.falls | 0 | 0 | 0 |
| deep_squat_c10.json | common.fall_fraction | 0 | 0 | 0 |
| deep_squat_c10.json | common.other_terminations | 0 | 0 | 0 |
| deep_squat_c10.json | common.episode_length_s | 8 | 8 | 8 |
| deep_squat_c10.json | common.action_rate_msq | 0.0005699 | 0.0005999 | 0.000626 |
| deep_squat_c10.json | common.joint_limit_hits_per_episode | 1005 | 1007 | 1019 |
| deep_squat_c10.json | common.joint_limit_frame_fraction | 0.9872 | 0.9887 | 0.9898 |
| deep_squat_c10.json | task.trunk_height_drop_m | 0.04868 | 0.04873 | 0.04892 |
| deep_squat_c10.json | task.pitch_max_deg | 4.068 | 4.291 | 4.526 |
| deep_squat_c10.json | task.cycle_ends_evaluated | 32 | 32 | 32 |
| deep_squat_c10.json | task.recovered_at_cycle_end_fraction | 0.9688 | 0.9938 | 1 |
| deep_squat_c10.json | task.lowering_error_m | 0.00126 | 0.001286 | 0.001321 |
| kick_from_walk.json | common.episodes | 16 | 16 | 16 |
| kick_from_walk.json | common.falls | 0 | 0 | 0 |
| kick_from_walk.json | common.fall_fraction | 0 | 0 | 0 |
| kick_from_walk.json | common.other_terminations | 0 | 0 | 0 |
| kick_from_walk.json | common.episode_length_s | 6 | 6 | 6 |
| kick_from_walk.json | common.action_rate_msq | 0.01006 | 0.0123 | 0.01513 |
| kick_from_walk.json | common.joint_limit_hits_per_episode | 584.1 | 587.8 | 602.2 |
| kick_from_walk.json | common.joint_limit_frame_fraction | 0.9785 | 0.9825 | 0.9865 |
| kick_from_walk.json | task.strike_rate | 0.9375 | 0.9875 | 1 |
| kick_from_walk.json | task.ball_speed_peak_m_s_mean | 0.8294 | 0.9314 | 1.008 |
| kick_from_walk.json | task.ball_speed_peak_m_s_struck_mean | 0.8847 | 0.9427 | 1.008 |
| kick_from_walk.json | task.ball_direction_error_deg_struck_mean | 6.034 | 8.08 | 11.28 |
| kick_from_walk.json | task.falls_after_strike | 0 | 0 | 0 |
| kick_from_walk.json | task.falls_after_strike_fraction | 0 | 0 | 0 |
| kick_from_walk_c01_8192.json | common.episodes | 16 | 16 | 16 |
| kick_from_walk_c01_8192.json | common.falls | 0 | 0 | 0 |
| kick_from_walk_c01_8192.json | common.fall_fraction | 0 | 0 | 0 |
| kick_from_walk_c01_8192.json | common.other_terminations | 0 | 0 | 0 |
| kick_from_walk_c01_8192.json | common.episode_length_s | 6 | 6 | 6 |
| kick_from_walk_c01_8192.json | common.action_rate_msq | 0.008024 | 0.009392 | 0.01058 |
| kick_from_walk_c01_8192.json | common.joint_limit_hits_per_episode | 586.4 | 588.2 | 590 |
| kick_from_walk_c01_8192.json | common.joint_limit_frame_fraction | 0.9858 | 0.9876 | 0.9896 |
| kick_from_walk_c01_8192.json | task.strike_rate | 0.9375 | 0.9875 | 1 |
| kick_from_walk_c01_8192.json | task.ball_speed_peak_m_s_mean | 0.903 | 0.9404 | 0.9911 |
| kick_from_walk_c01_8192.json | task.ball_speed_peak_m_s_struck_mean | 0.9127 | 0.9516 | 1 |
| kick_from_walk_c01_8192.json | task.ball_direction_error_deg_struck_mean | 4.974 | 6.728 | 8.05 |
| kick_from_walk_c01_8192.json | task.falls_after_strike | 0 | 0 | 0 |
| kick_from_walk_c01_8192.json | task.falls_after_strike_fraction | 0 | 0 | 0 |
| kick_from_walk_c03.json | common.episodes | 16 | 16 | 16 |
| kick_from_walk_c03.json | common.falls | 0 | 0 | 0 |
| kick_from_walk_c03.json | common.fall_fraction | 0 | 0 | 0 |
| kick_from_walk_c03.json | common.other_terminations | 0 | 0 | 0 |
| kick_from_walk_c03.json | common.episode_length_s | 6 | 6 | 6 |
| kick_from_walk_c03.json | common.action_rate_msq | 0.004435 | 0.005352 | 0.006285 |
| kick_from_walk_c03.json | common.joint_limit_hits_per_episode | 583.1 | 584.1 | 586.6 |
| kick_from_walk_c03.json | common.joint_limit_frame_fraction | 0.9804 | 0.9828 | 0.9852 |
| kick_from_walk_c03.json | task.strike_rate | 0.9375 | 0.9938 | 1 |
| kick_from_walk_c03.json | task.ball_speed_peak_m_s_mean | 0.9256 | 0.9882 | 1.054 |
| kick_from_walk_c03.json | task.ball_speed_peak_m_s_struck_mean | 0.9668 | 0.9943 | 1.054 |
| kick_from_walk_c03.json | task.ball_direction_error_deg_struck_mean | 6.233 | 8.508 | 10.77 |
| kick_from_walk_c03.json | task.falls_after_strike | 0 | 0 | 0 |
| kick_from_walk_c03.json | task.falls_after_strike_fraction | 0 | 0 | 0 |
| lie_down.json | common.episodes | 4 | 4 | 4 |
| lie_down.json | common.falls | 4 | 4 | 4 |
| lie_down.json | common.fall_fraction | 1 | 1 | 1 |
| lie_down.json | common.other_terminations | 0 | 0 | 0 |
| lie_down.json | common.episode_length_s | 0.675 | 0.7145 | 0.785 |
| lie_down.json | common.action_rate_msq | 0.3267 | 0.3699 | 0.426 |
| lie_down.json | common.joint_limit_hits_per_episode | 70.75 | 73.95 | 84.25 |
| lie_down.json | common.joint_limit_frame_fraction | 0.8207 | 0.8465 | 0.8726 |
| lie_down.json | task.trunk_height_drop_m | 0.04034 | 0.04321 | 0.04825 |
| lie_down.json | task.pitch_max_deg | 38.34 | 43.91 | 49.81 |
| lie_down.json | task.cycle_ends_evaluated | 0 | 0 | 0 |
| lie_down.json | task.recovered_at_cycle_end_fraction | 0 | 0 | 0 |
| lie_down.json | task.belly_contact_prone_fraction | 0 | 0 | 0 |
| lie_down.json | task.head_floor_contact_prone_fraction | 0 | 0 | 0 |
| lie_down_c04.json | common.episodes | 16 | 16 | 16 |
| lie_down_c04.json | common.falls | 9 | 10.5 | 11 |
| lie_down_c04.json | common.fall_fraction | 0.5625 | 0.6562 | 0.6875 |
| lie_down_c04.json | common.other_terminations | 5 | 5.5 | 7 |
| lie_down_c04.json | common.episode_length_s | 4.451 | 4.755 | 4.911 |
| lie_down_c04.json | common.action_rate_msq | 0.001512 | 425.1 | 2769 |
| lie_down_c04.json | common.joint_limit_hits_per_episode | 1212 | 1340 | 1406 |
| lie_down_c04.json | common.joint_limit_frame_fraction | 0.9817 | 0.9844 | 0.9868 |
| lie_down_c04.json | task.trunk_height_drop_m | 2.293 | 8.684 | 31.44 |
| lie_down_c04.json | task.pitch_max_deg | 72.04 | 74.94 | 78.64 |
| lie_down_c04.json | task.cycle_ends_evaluated | 0 | 0 | 0 |
| lie_down_c04.json | task.recovered_at_cycle_end_fraction | 0 | 0 | 0 |
| lie_down_c04.json | task.belly_contact_prone_fraction | 0.002203 | 0.004153 | 0.007447 |
| lie_down_c04.json | task.head_floor_contact_prone_fraction | 0 | 0.0007359 | 0.003593 |
| lie_down_c08.json | common.episodes | 16 | 16 | 16 |
| lie_down_c08.json | common.falls | 0 | 0.1 | 1 |
| lie_down_c08.json | common.fall_fraction | 0 | 0.00625 | 0.0625 |
| lie_down_c08.json | common.other_terminations | 0 | 1.4 | 3 |
| lie_down_c08.json | common.episode_length_s | 12.82 | 13.52 | 14 |
| lie_down_c08.json | common.action_rate_msq | 0.0006072 | 0.000644 | 0.0006993 |
| lie_down_c08.json | common.joint_limit_hits_per_episode | 3040 | 3211 | 3342 |
| lie_down_c08.json | common.joint_limit_frame_fraction | 0.9928 | 0.9938 | 0.9944 |
| lie_down_c08.json | task.trunk_height_drop_m | 0.0599 | 0.06006 | 0.06016 |
| lie_down_c08.json | task.pitch_max_deg | 78.85 | 79.91 | 81.06 |
| lie_down_c08.json | task.cycle_ends_evaluated | 28 | 30.1 | 32 |
| lie_down_c08.json | task.recovered_at_cycle_end_fraction | 0.8621 | 0.9699 | 1 |
| lie_down_c08.json | task.belly_contact_prone_fraction | 0 | 0 | 0 |
| lie_down_c08.json | task.head_floor_contact_prone_fraction | 0 | 0 | 0 |
| pick_from_walk.json | common.episodes | 16 | 16 | 16 |
| pick_from_walk.json | common.falls | 0 | 0 | 0 |
| pick_from_walk.json | common.fall_fraction | 0 | 0 | 0 |
| pick_from_walk.json | common.other_terminations | 0 | 0 | 0 |
| pick_from_walk.json | common.episode_length_s | 8 | 8 | 8 |
| pick_from_walk.json | common.action_rate_msq | 0.001198 | 0.001244 | 0.001306 |
| pick_from_walk.json | common.joint_limit_hits_per_episode | 1072 | 1080 | 1090 |
| pick_from_walk.json | common.joint_limit_frame_fraction | 0.9878 | 0.9891 | 0.9898 |
| pick_from_walk.json | task.min_mouth_height_m | 0.01675 | 0.01729 | 0.01803 |
| pick_from_walk.json | task.head_floor_contact_fraction | 0.0004687 | 0.001766 | 0.003906 |
| pick_from_walk.json | task.envs_with_head_contact_fraction | 0.125 | 0.225 | 0.3125 |
| pick_from_walk_c07.json | common.episodes | 16 | 16 | 16 |
| pick_from_walk_c07.json | common.falls | 0 | 0 | 0 |
| pick_from_walk_c07.json | common.fall_fraction | 0 | 0 | 0 |
| pick_from_walk_c07.json | common.other_terminations | 0 | 0 | 0 |
| pick_from_walk_c07.json | common.episode_length_s | 8 | 8 | 8 |
| pick_from_walk_c07.json | common.action_rate_msq | 0.0008166 | 0.0008753 | 0.0009692 |
| pick_from_walk_c07.json | common.joint_limit_hits_per_episode | 901.9 | 912.8 | 920.6 |
| pick_from_walk_c07.json | common.joint_limit_frame_fraction | 0.9873 | 0.989 | 0.9897 |
| pick_from_walk_c07.json | task.min_mouth_height_m | 0.02166 | 0.02194 | 0.0228 |
| pick_from_walk_c07.json | task.head_floor_contact_fraction | 0 | 0.0006719 | 0.001719 |
| pick_from_walk_c07.json | task.envs_with_head_contact_fraction | 0 | 0.0875 | 0.1875 |
| turn_fast.json | common.episodes | 16 | 16 | 16 |
| turn_fast.json | common.falls | 0 | 0.1 | 1 |
| turn_fast.json | common.fall_fraction | 0 | 0.00625 | 0.0625 |
| turn_fast.json | common.other_terminations | 0 | 0 | 0 |
| turn_fast.json | common.episode_length_s | 19.41 | 19.94 | 20 |
| turn_fast.json | common.action_rate_msq | 0.04031 | 0.04228 | 0.04425 |
| turn_fast.json | common.joint_limit_hits_per_episode | 1100 | 1137 | 1145 |
| turn_fast.json | common.joint_limit_frame_fraction | 0.9939 | 0.9948 | 0.9956 |
| turn_fast.json | task.+1.57.segments | 16 | 16 | 16 |
| turn_fast.json | task.+1.57.yaw_rate_abs_error_mean | 1.574 | 1.622 | 1.673 |
| turn_fast.json | task.+1.57.turned_90_fraction | 0 | 0.01875 | 0.0625 |
| turn_fast.json | task.+1.57.time_to_90_s_median | 0 | 0.796 | 3.36 |
| turn_fast.json | task.+1.57.drift_per_90_m_mean | 0 | 0.02043 | 0.08992 |
| turn_fast.json | task.+1.57.drift_under_2cm_fraction | 0 | 0 | 0 |
| turn_fast.json | task.-1.57.segments | 16 | 16 | 16 |
| turn_fast.json | task.-1.57.yaw_rate_abs_error_mean | 1.594 | 1.66 | 1.703 |
| turn_fast.json | task.-1.57.turned_90_fraction | 0 | 0.05625 | 0.125 |
| turn_fast.json | task.-1.57.time_to_90_s_median | 0 | 1.812 | 3.94 |
| turn_fast.json | task.-1.57.drift_per_90_m_mean | 0 | 0.03951 | 0.09758 |
| turn_fast.json | task.-1.57.drift_under_2cm_fraction | 0 | 0 | 0 |
| turn_fast.json | task.+2.5.segments | 16 | 16 | 16 |
| turn_fast.json | task.+2.5.yaw_rate_abs_error_mean | 2.457 | 2.485 | 2.529 |
| turn_fast.json | task.+2.5.turned_90_fraction | 0 | 0.1562 | 0.3125 |
| turn_fast.json | task.+2.5.time_to_90_s_median | 0 | 2.472 | 3.5 |
| turn_fast.json | task.+2.5.drift_per_90_m_mean | 0 | 0.06016 | 0.1092 |
| turn_fast.json | task.+2.5.drift_under_2cm_fraction | 0 | 0.17 | 0.5 |
| turn_fast.json | task.-2.5.segments | 15 | 15.9 | 16 |
| turn_fast.json | task.-2.5.yaw_rate_abs_error_mean | 2.509 | 2.591 | 2.664 |
| turn_fast.json | task.-2.5.turned_90_fraction | 0 | 0.08792 | 0.125 |
| turn_fast.json | task.-2.5.time_to_90_s_median | 0 | 2.538 | 3.93 |
| turn_fast.json | task.-2.5.drift_per_90_m_mean | 0 | 0.02752 | 0.06062 |
| turn_fast.json | task.-2.5.drift_under_2cm_fraction | 0 | 0.25 | 1 |
| turn_fast.json | task.+2.5 before reversal.segments | 15 | 15.9 | 16 |
| turn_fast.json | task.+2.5 before reversal.yaw_rate_abs_error_mean | 2.351 | 2.481 | 2.588 |
| turn_fast.json | task.+2.5 before reversal.turned_90_fraction | 0 | 0.03125 | 0.125 |
| turn_fast.json | task.+2.5 before reversal.time_to_90_s_median | 0 | 0.342 | 1.26 |
| turn_fast.json | task.+2.5 before reversal.drift_per_90_m_mean | 0 | 0.02196 | 0.09317 |
| turn_fast.json | task.+2.5 before reversal.drift_under_2cm_fraction | 0 | 0 | 0 |
| turn_fast.json | task.-2.5 reversal.segments | 15 | 15.9 | 16 |
| turn_fast.json | task.-2.5 reversal.yaw_rate_abs_error_mean | 2.508 | 2.561 | 2.666 |
| turn_fast.json | task.-2.5 reversal.turned_90_fraction | 0 | 0.05 | 0.1875 |
| turn_fast.json | task.-2.5 reversal.time_to_90_s_median | 0 | 0.851 | 2.08 |
| turn_fast.json | task.-2.5 reversal.drift_per_90_m_mean | 0 | 0.01795 | 0.05093 |
| turn_fast.json | task.-2.5 reversal.drift_under_2cm_fraction | 0 | 0.1333 | 1 |
| turn_fast.json | task.yaw_rate_abs_error_mean_all | 3.309 | 3.331 | 3.347 |
| turn_fast_c03.json | common.episodes | 16 | 16 | 16 |
| turn_fast_c03.json | common.falls | 0 | 0.8 | 2 |
| turn_fast_c03.json | common.fall_fraction | 0 | 0.05 | 0.125 |
| turn_fast_c03.json | common.other_terminations | 0 | 0 | 0 |
| turn_fast_c03.json | common.episode_length_s | 18.91 | 19.59 | 20 |
| turn_fast_c03.json | common.action_rate_msq | 0.03581 | 0.03744 | 0.04034 |
| turn_fast_c03.json | common.joint_limit_hits_per_episode | 957 | 992.5 | 1026 |
| turn_fast_c03.json | common.joint_limit_frame_fraction | 0.996 | 0.9964 | 0.9969 |
| turn_fast_c03.json | task.+1.57.segments | 16 | 16 | 16 |
| turn_fast_c03.json | task.+1.57.yaw_rate_abs_error_mean | 0.4375 | 0.4665 | 0.4932 |
| turn_fast_c03.json | task.+1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c03.json | task.+1.57.time_to_90_s_median | 0.98 | 1.004 | 1.02 |
| turn_fast_c03.json | task.+1.57.drift_per_90_m_mean | 0.0129 | 0.02375 | 0.03151 |
| turn_fast_c03.json | task.+1.57.drift_under_2cm_fraction | 0.4375 | 0.5625 | 0.875 |
| turn_fast_c03.json | task.+1.57.net_yaw_rate_mean | 1.588 | 1.617 | 1.631 |
| turn_fast_c03.json | task.+1.57.net_yaw_ratio | 1.012 | 1.03 | 1.039 |
| turn_fast_c03.json | task.+1.57.reverse_frame_fraction | 0.008125 | 0.01166 | 0.01847 |
| turn_fast_c03.json | task.-1.57.segments | 15 | 15.8 | 16 |
| turn_fast_c03.json | task.-1.57.yaw_rate_abs_error_mean | 0.485 | 0.497 | 0.509 |
| turn_fast_c03.json | task.-1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c03.json | task.-1.57.time_to_90_s_median | 1.03 | 1.042 | 1.06 |
| turn_fast_c03.json | task.-1.57.drift_per_90_m_mean | 0.01756 | 0.02903 | 0.03634 |
| turn_fast_c03.json | task.-1.57.drift_under_2cm_fraction | 0.3125 | 0.4608 | 0.6875 |
| turn_fast_c03.json | task.-1.57.net_yaw_rate_mean | -1.6 | -1.586 | -1.57 |
| turn_fast_c03.json | task.-1.57.net_yaw_ratio | 1 | 1.011 | 1.019 |
| turn_fast_c03.json | task.-1.57.reverse_frame_fraction | 0.01562 | 0.0187 | 0.02156 |
| turn_fast_c03.json | task.+2.5.segments | 15 | 15.7 | 16 |
| turn_fast_c03.json | task.+2.5.yaw_rate_abs_error_mean | 0.5352 | 0.5614 | 0.5867 |
| turn_fast_c03.json | task.+2.5.turned_90_fraction | 0.9375 | 0.9938 | 1 |
| turn_fast_c03.json | task.+2.5.time_to_90_s_median | 0.64 | 0.68 | 0.71 |
| turn_fast_c03.json | task.+2.5.drift_per_90_m_mean | 0.02007 | 0.02773 | 0.03839 |
| turn_fast_c03.json | task.+2.5.drift_under_2cm_fraction | 0.25 | 0.4871 | 0.625 |
| turn_fast_c03.json | task.+2.5.net_yaw_rate_mean | 2.398 | 2.513 | 2.543 |
| turn_fast_c03.json | task.+2.5.net_yaw_ratio | 0.9591 | 1.005 | 1.017 |
| turn_fast_c03.json | task.+2.5.reverse_frame_fraction | 0.01063 | 0.0132 | 0.01663 |
| turn_fast_c03.json | task.-2.5.segments | 15 | 15.6 | 16 |
| turn_fast_c03.json | task.-2.5.yaw_rate_abs_error_mean | 0.5651 | 0.601 | 0.643 |
| turn_fast_c03.json | task.-2.5.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c03.json | task.-2.5.time_to_90_s_median | 0.68 | 0.701 | 0.72 |
| turn_fast_c03.json | task.-2.5.drift_per_90_m_mean | 0.0185 | 0.02758 | 0.03592 |
| turn_fast_c03.json | task.-2.5.drift_under_2cm_fraction | 0.4375 | 0.5079 | 0.7333 |
| turn_fast_c03.json | task.-2.5.net_yaw_rate_mean | -2.539 | -2.506 | -2.474 |
| turn_fast_c03.json | task.-2.5.net_yaw_ratio | 0.9897 | 1.002 | 1.015 |
| turn_fast_c03.json | task.-2.5.reverse_frame_fraction | 0.01167 | 0.01482 | 0.02063 |
| turn_fast_c03.json | task.+2.5 before reversal.segments | 15 | 15.5 | 16 |
| turn_fast_c03.json | task.+2.5 before reversal.yaw_rate_abs_error_mean | 0.6595 | 0.6927 | 0.7226 |
| turn_fast_c03.json | task.+2.5 before reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c03.json | task.+2.5 before reversal.time_to_90_s_median | 0.7 | 0.708 | 0.72 |
| turn_fast_c03.json | task.+2.5 before reversal.drift_per_90_m_mean | 0.01668 | 0.02388 | 0.03936 |
| turn_fast_c03.json | task.+2.5 before reversal.drift_under_2cm_fraction | 0.3125 | 0.5625 | 0.75 |
| turn_fast_c03.json | task.+2.5 before reversal.net_yaw_rate_mean | 2.375 | 2.415 | 2.465 |
| turn_fast_c03.json | task.+2.5 before reversal.net_yaw_ratio | 0.9501 | 0.9659 | 0.9861 |
| turn_fast_c03.json | task.+2.5 before reversal.reverse_frame_fraction | 0.03022 | 0.03555 | 0.04356 |
| turn_fast_c03.json | task.-2.5 reversal.segments | 15 | 15.5 | 16 |
| turn_fast_c03.json | task.-2.5 reversal.yaw_rate_abs_error_mean | 0.6061 | 0.6519 | 0.7154 |
| turn_fast_c03.json | task.-2.5 reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c03.json | task.-2.5 reversal.time_to_90_s_median | 0.7 | 0.708 | 0.72 |
| turn_fast_c03.json | task.-2.5 reversal.drift_per_90_m_mean | 0.01993 | 0.02942 | 0.04663 |
| turn_fast_c03.json | task.-2.5 reversal.drift_under_2cm_fraction | 0.4375 | 0.58 | 0.6875 |
| turn_fast_c03.json | task.-2.5 reversal.net_yaw_rate_mean | -2.492 | -2.443 | -2.372 |
| turn_fast_c03.json | task.-2.5 reversal.net_yaw_ratio | 0.949 | 0.9772 | 0.9969 |
| turn_fast_c03.json | task.-2.5 reversal.reverse_frame_fraction | 0.0192 | 0.02622 | 0.04252 |
| turn_fast_c03.json | task.net_yaw_ratio_min | 0.949 | 0.9583 | 0.9736 |
| turn_fast_c03.json | task.snapback_exploit | true in 0/10 seeds | | |
| turn_fast_c03.json | task.yaw_rate_abs_error_mean_all | 0.5407 | 0.5578 | 0.5693 |
| turn_fast_c08.json | common.episodes | 16 | 16 | 16 |
| turn_fast_c08.json | common.falls | 0 | 1.1 | 2 |
| turn_fast_c08.json | common.fall_fraction | 0 | 0.06875 | 0.125 |
| turn_fast_c08.json | common.other_terminations | 0 | 0 | 0 |
| turn_fast_c08.json | common.episode_length_s | 18.37 | 19.63 | 20 |
| turn_fast_c08.json | common.action_rate_msq | 0.01318 | 0.01439 | 0.01593 |
| turn_fast_c08.json | common.joint_limit_hits_per_episode | 950.2 | 1018 | 1038 |
| turn_fast_c08.json | common.joint_limit_frame_fraction | 0.9957 | 0.9963 | 0.9968 |
| turn_fast_c08.json | task.+1.57.segments | 16 | 16 | 16 |
| turn_fast_c08.json | task.+1.57.yaw_rate_abs_error_mean | 0.3288 | 0.3543 | 0.3836 |
| turn_fast_c08.json | task.+1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c08.json | task.+1.57.time_to_90_s_median | 0.96 | 0.984 | 1 |
| turn_fast_c08.json | task.+1.57.drift_per_90_m_mean | 0.0123 | 0.02159 | 0.02936 |
| turn_fast_c08.json | task.+1.57.drift_under_2cm_fraction | 0.375 | 0.5875 | 0.9375 |
| turn_fast_c08.json | task.+1.57.net_yaw_rate_mean | 1.608 | 1.621 | 1.637 |
| turn_fast_c08.json | task.+1.57.net_yaw_ratio | 1.024 | 1.033 | 1.043 |
| turn_fast_c08.json | task.+1.57.reverse_frame_fraction | 0.0075 | 0.01075 | 0.01406 |
| turn_fast_c08.json | task.-1.57.segments | 16 | 16 | 16 |
| turn_fast_c08.json | task.-1.57.yaw_rate_abs_error_mean | 0.4134 | 0.4418 | 0.4608 |
| turn_fast_c08.json | task.-1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c08.json | task.-1.57.time_to_90_s_median | 1.04 | 1.068 | 1.1 |
| turn_fast_c08.json | task.-1.57.drift_per_90_m_mean | 0.02067 | 0.02682 | 0.03526 |
| turn_fast_c08.json | task.-1.57.drift_under_2cm_fraction | 0.3125 | 0.4688 | 0.5625 |
| turn_fast_c08.json | task.-1.57.net_yaw_rate_mean | -1.583 | -1.564 | -1.543 |
| turn_fast_c08.json | task.-1.57.net_yaw_ratio | 0.9825 | 0.9962 | 1.008 |
| turn_fast_c08.json | task.-1.57.reverse_frame_fraction | 0.01562 | 0.02354 | 0.02844 |
| turn_fast_c08.json | task.+2.5.segments | 15 | 15.9 | 16 |
| turn_fast_c08.json | task.+2.5.yaw_rate_abs_error_mean | 0.4493 | 0.4899 | 0.5332 |
| turn_fast_c08.json | task.+2.5.turned_90_fraction | 0.9375 | 0.9938 | 1 |
| turn_fast_c08.json | task.+2.5.time_to_90_s_median | 0.72 | 0.755 | 0.78 |
| turn_fast_c08.json | task.+2.5.drift_per_90_m_mean | 0.01489 | 0.02733 | 0.05983 |
| turn_fast_c08.json | task.+2.5.drift_under_2cm_fraction | 0.2667 | 0.5233 | 0.8125 |
| turn_fast_c08.json | task.+2.5.net_yaw_rate_mean | 2.372 | 2.444 | 2.466 |
| turn_fast_c08.json | task.+2.5.net_yaw_ratio | 0.9488 | 0.9777 | 0.9865 |
| turn_fast_c08.json | task.+2.5.reverse_frame_fraction | 0.01375 | 0.01817 | 0.02328 |
| turn_fast_c08.json | task.-2.5.segments | 14 | 15.7 | 16 |
| turn_fast_c08.json | task.-2.5.yaw_rate_abs_error_mean | 0.5686 | 0.5925 | 0.6351 |
| turn_fast_c08.json | task.-2.5.turned_90_fraction | 0.9333 | 0.9933 | 1 |
| turn_fast_c08.json | task.-2.5.time_to_90_s_median | 0.74 | 0.773 | 0.8 |
| turn_fast_c08.json | task.-2.5.drift_per_90_m_mean | 0.01815 | 0.02399 | 0.03039 |
| turn_fast_c08.json | task.-2.5.drift_under_2cm_fraction | 0.375 | 0.4813 | 0.5625 |
| turn_fast_c08.json | task.-2.5.net_yaw_rate_mean | -2.456 | -2.434 | -2.383 |
| turn_fast_c08.json | task.-2.5.net_yaw_ratio | 0.9532 | 0.9737 | 0.9823 |
| turn_fast_c08.json | task.-2.5.reverse_frame_fraction | 0.01906 | 0.02255 | 0.02912 |
| turn_fast_c08.json | task.+2.5 before reversal.segments | 14 | 15.4 | 16 |
| turn_fast_c08.json | task.+2.5 before reversal.yaw_rate_abs_error_mean | 0.661 | 0.695 | 0.7323 |
| turn_fast_c08.json | task.+2.5 before reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c08.json | task.+2.5 before reversal.time_to_90_s_median | 0.76 | 0.791 | 0.81 |
| turn_fast_c08.json | task.+2.5 before reversal.drift_per_90_m_mean | 0.019 | 0.02744 | 0.04458 |
| turn_fast_c08.json | task.+2.5 before reversal.drift_under_2cm_fraction | 0.25 | 0.4554 | 0.6429 |
| turn_fast_c08.json | task.+2.5 before reversal.net_yaw_rate_mean | 2.217 | 2.249 | 2.275 |
| turn_fast_c08.json | task.+2.5 before reversal.net_yaw_ratio | 0.8868 | 0.8996 | 0.9099 |
| turn_fast_c08.json | task.+2.5 before reversal.reverse_frame_fraction | 0.05 | 0.0545 | 0.07048 |
| turn_fast_c08.json | task.-2.5 reversal.segments | 14 | 15.3 | 16 |
| turn_fast_c08.json | task.-2.5 reversal.yaw_rate_abs_error_mean | 0.5816 | 0.6543 | 0.7065 |
| turn_fast_c08.json | task.-2.5 reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c08.json | task.-2.5 reversal.time_to_90_s_median | 0.74 | 0.764 | 0.78 |
| turn_fast_c08.json | task.-2.5 reversal.drift_per_90_m_mean | 0.01816 | 0.02736 | 0.03241 |
| turn_fast_c08.json | task.-2.5 reversal.drift_under_2cm_fraction | 0.2857 | 0.415 | 0.5 |
| turn_fast_c08.json | task.-2.5 reversal.net_yaw_rate_mean | -2.433 | -2.392 | -2.314 |
| turn_fast_c08.json | task.-2.5 reversal.net_yaw_ratio | 0.9256 | 0.9567 | 0.9732 |
| turn_fast_c08.json | task.-2.5 reversal.reverse_frame_fraction | 0.02571 | 0.03282 | 0.04057 |
| turn_fast_c08.json | task.net_yaw_ratio_min | 0.8868 | 0.8996 | 0.9099 |
| turn_fast_c08.json | task.snapback_exploit | true in 0/10 seeds | | |
| turn_fast_c08.json | task.yaw_rate_abs_error_mean_all | 0.4967 | 0.5077 | 0.5195 |
| turn_fast_c11.json | common.episodes | 16 | 16 | 16 |
| turn_fast_c11.json | common.falls | 0 | 0.5 | 2 |
| turn_fast_c11.json | common.fall_fraction | 0 | 0.03125 | 0.125 |
| turn_fast_c11.json | common.other_terminations | 0 | 0 | 0 |
| turn_fast_c11.json | common.episode_length_s | 18.35 | 19.62 | 20 |
| turn_fast_c11.json | common.action_rate_msq | 0.01313 | 0.01404 | 0.01451 |
| turn_fast_c11.json | common.joint_limit_hits_per_episode | 947.2 | 1010 | 1030 |
| turn_fast_c11.json | common.joint_limit_frame_fraction | 0.996 | 0.9961 | 0.9966 |
| turn_fast_c11.json | task.+1.57.segments | 16 | 16 | 16 |
| turn_fast_c11.json | task.+1.57.yaw_rate_abs_error_mean | 0.3586 | 0.3747 | 0.3919 |
| turn_fast_c11.json | task.+1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c11.json | task.+1.57.time_to_90_s_median | 0.93 | 0.942 | 0.96 |
| turn_fast_c11.json | task.+1.57.drift_per_90_m_mean | 0.01471 | 0.02014 | 0.02282 |
| turn_fast_c11.json | task.+1.57.drift_under_2cm_fraction | 0.5625 | 0.6375 | 0.75 |
| turn_fast_c11.json | task.+1.57.net_yaw_rate_mean | 1.649 | 1.666 | 1.679 |
| turn_fast_c11.json | task.+1.57.net_yaw_ratio | 1.05 | 1.061 | 1.07 |
| turn_fast_c11.json | task.+1.57.reverse_frame_fraction | 0.00625 | 0.009055 | 0.01125 |
| turn_fast_c11.json | task.-1.57.segments | 15 | 15.9 | 16 |
| turn_fast_c11.json | task.-1.57.yaw_rate_abs_error_mean | 0.3765 | 0.3959 | 0.4139 |
| turn_fast_c11.json | task.-1.57.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c11.json | task.-1.57.time_to_90_s_median | 1.07 | 1.094 | 1.12 |
| turn_fast_c11.json | task.-1.57.drift_per_90_m_mean | 0.02253 | 0.02725 | 0.03245 |
| turn_fast_c11.json | task.-1.57.drift_under_2cm_fraction | 0.1875 | 0.4146 | 0.5625 |
| turn_fast_c11.json | task.-1.57.net_yaw_rate_mean | -1.593 | -1.564 | -1.548 |
| turn_fast_c11.json | task.-1.57.net_yaw_ratio | 0.9862 | 0.9962 | 1.014 |
| turn_fast_c11.json | task.-1.57.reverse_frame_fraction | 0.01594 | 0.02132 | 0.02467 |
| turn_fast_c11.json | task.+2.5.segments | 14 | 15.7 | 16 |
| turn_fast_c11.json | task.+2.5.yaw_rate_abs_error_mean | 0.4596 | 0.4794 | 0.5048 |
| turn_fast_c11.json | task.+2.5.turned_90_fraction | 0.9375 | 0.9938 | 1 |
| turn_fast_c11.json | task.+2.5.time_to_90_s_median | 0.7 | 0.722 | 0.74 |
| turn_fast_c11.json | task.+2.5.drift_per_90_m_mean | 0.01746 | 0.02433 | 0.03424 |
| turn_fast_c11.json | task.+2.5.drift_under_2cm_fraction | 0.3333 | 0.5696 | 0.8125 |
| turn_fast_c11.json | task.+2.5.net_yaw_rate_mean | 2.486 | 2.53 | 2.545 |
| turn_fast_c11.json | task.+2.5.net_yaw_ratio | 0.9945 | 1.012 | 1.018 |
| turn_fast_c11.json | task.+2.5.reverse_frame_fraction | 0.01375 | 0.01476 | 0.01607 |
| turn_fast_c11.json | task.-2.5.segments | 14 | 15.6 | 16 |
| turn_fast_c11.json | task.-2.5.yaw_rate_abs_error_mean | 0.4656 | 0.4899 | 0.5033 |
| turn_fast_c11.json | task.-2.5.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c11.json | task.-2.5.time_to_90_s_median | 0.75 | 0.774 | 0.8 |
| turn_fast_c11.json | task.-2.5.drift_per_90_m_mean | 0.01725 | 0.02717 | 0.03297 |
| turn_fast_c11.json | task.-2.5.drift_under_2cm_fraction | 0.25 | 0.4264 | 0.6429 |
| turn_fast_c11.json | task.-2.5.net_yaw_rate_mean | -2.474 | -2.452 | -2.408 |
| turn_fast_c11.json | task.-2.5.net_yaw_ratio | 0.9633 | 0.9807 | 0.9894 |
| turn_fast_c11.json | task.-2.5.reverse_frame_fraction | 0.01812 | 0.02077 | 0.02438 |
| turn_fast_c11.json | task.+2.5 before reversal.segments | 14 | 15.5 | 16 |
| turn_fast_c11.json | task.+2.5 before reversal.yaw_rate_abs_error_mean | 0.6544 | 0.6832 | 0.7393 |
| turn_fast_c11.json | task.+2.5 before reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c11.json | task.+2.5 before reversal.time_to_90_s_median | 0.76 | 0.774 | 0.8 |
| turn_fast_c11.json | task.+2.5 before reversal.drift_per_90_m_mean | 0.01729 | 0.02359 | 0.03416 |
| turn_fast_c11.json | task.+2.5 before reversal.drift_under_2cm_fraction | 0.375 | 0.5769 | 0.75 |
| turn_fast_c11.json | task.+2.5 before reversal.net_yaw_rate_mean | 2.273 | 2.318 | 2.345 |
| turn_fast_c11.json | task.+2.5 before reversal.net_yaw_ratio | 0.9093 | 0.9273 | 0.9381 |
| turn_fast_c11.json | task.+2.5 before reversal.reverse_frame_fraction | 0.04476 | 0.04996 | 0.055 |
| turn_fast_c11.json | task.-2.5 reversal.segments | 14 | 15.5 | 16 |
| turn_fast_c11.json | task.-2.5 reversal.yaw_rate_abs_error_mean | 0.5303 | 0.5744 | 0.6003 |
| turn_fast_c11.json | task.-2.5 reversal.turned_90_fraction | 1 | 1 | 1 |
| turn_fast_c11.json | task.-2.5 reversal.time_to_90_s_median | 0.75 | 0.785 | 0.81 |
| turn_fast_c11.json | task.-2.5 reversal.drift_per_90_m_mean | 0.01875 | 0.02516 | 0.03323 |
| turn_fast_c11.json | task.-2.5 reversal.drift_under_2cm_fraction | 0.1875 | 0.5248 | 0.7143 |
| turn_fast_c11.json | task.-2.5 reversal.net_yaw_rate_mean | -2.414 | -2.38 | -2.331 |
| turn_fast_c11.json | task.-2.5 reversal.net_yaw_ratio | 0.9323 | 0.9519 | 0.9656 |
| turn_fast_c11.json | task.-2.5 reversal.reverse_frame_fraction | 0.02686 | 0.03402 | 0.039 |
| turn_fast_c11.json | task.net_yaw_ratio_min | 0.9093 | 0.9267 | 0.9381 |
| turn_fast_c11.json | task.snapback_exploit | true in 0/10 seeds | | |
| turn_fast_c11.json | task.yaw_rate_abs_error_mean_all | 0.4572 | 0.4702 | 0.4776 |


## 5. Baseline for Step 2

Run each baseline on the same seeds, in the same simulator, with the same metric code.

| policy | baseline | exact comparison metric | value on file |
|---|---|---|---|
| turn_fast | stock velstand (upstream/policies/velstand.onnx), same turn schedule; its envelope stops at 1.5 rad/s | task.{+1.57,-1.57}.time_to_90_s_median and drift_per_90_m_mean; common.falls | only primitives at 1.0 rad/s (data/primitives_velstand.json:854,1190) |
| kick_from_walk | stop with the walker, then stock kick_right (also kick_right_user) | median time from walking reset to ball speed > 0.2 m/s; success count with the same 0.30 m / 30 deg rule | success 0.927 right, 0.931 left over an offset grid, standing start (data/skill_contracts.json:20,4426). Time: not on file |
| carry_walk | original walking/model_9999.pt (61/14 extended to 65/15), 10/25/40 g, head pitch -0.2 | task.payload_<g>.forward_velocity_mean_m_s, velocity_error_m_s, falls | 0.117 m/s at 0.15, 1/36 falls, mixed loads, log text only (training/PROGRESS.md:99) |
| pick_from_walk | stop with the walker, then pick_user_20k | per-trial min mouth height (median); head-contact trials; falls; time to lowest mouth | 22.8 mm median, 0/30 head contact, 0/30 falls (reports/policy_baselines.json:84-109). Time: not on file |
| lie_down | no existing policy lies prone on its belly; use c08 model_999 as regression reference only | task.supported_prone_5s_episodes; recovered_at_cycle_end_fraction | 0 supported (belly contact 0.0); recovery 0.970 (lie_down_c08.json) |
| deep_squat | heuristic Crouch (velstand, body z = -0.02 m) | task.trunk_height_drop_m in the hold window | not measured |
| bow_deep | heuristic Bow(depth 0.16) | hold pitch in deg; falls | about 8 deg by the command map comment (nav/actions/behaviors.py:8); not measured |
| dance_steps | heuristic Dance (no stepping by design) | foot_clearance_*_m; falls | not measured |
| multi_skill_distilled | each accepted teacher, plus the stock walker for walk | per-skill success count and falls, paired by seed | none |

## 6. Metric problems that can give a wrong pass

1. A fallen env is frozen and its later steps are dropped (training/evaluate.py:284, 333). Turn, carry, mouth, drop and contact means then cover only the good frames.
2. _per_env returns 0 for an env with no live frame (evaluate.py:368-375). A 0 mouth height, or 0 head contact, looks like a pass.
3. _f returns 0.0 for an empty set (evaluate.py:362-365). A turn that never reaches 90 deg reports drift 0.0, which passes "<= 2 cm". turn_fast.json shows a per-seed minimum of 0 for drift.
4. Recovery is tested only at cycle ends, and only for envs still alive there (evaluate.py:528-536). A fall removes the env from the denominator. Roll, joint pose and stillness are not tested.
5. Trunk drop, pitch maximum and foot clearance are single-frame maxima (evaluate.py:523-524, 566-567). One spike or one stumble passes a depth or height gate. Spawn is excluded for drop only by using nominal 0.115 m.
6. lie_down: supine and side lie end as other_terminations, not falls (tasks.py:146-149, evaluate.py:283). The gravity fall rule is off for phase 0.15 to 0.9 (evaluate.py:279-280).
7. Handoff applies a walking state to only about 70% of resets (training/handoff.py:40). About 30% of kick and pick "from walk" trials start standing. This is the largest risk for those two policies.
8. Kick strike is any ball speed above 0.2 m/s, once, from any body part (evaluate.py:452-454). Direction is taken at the speed peak and averaged over struck trials only. No displacement check.
9. carry_metrics groups by index % 3 after seeds are joined (evaluate.py:479), so aggregate payload groups hold 54/53/53 mixed loads. Use per_seed (60/50/50 in total).
10. Carry forward velocity is in the body frame. A robot that walks in a circle passes.
11. Turn values are means over all envs, so a few bad trials are hidden. Drift is measured only up to the first 90 deg. time_to_90 excludes segments that never got there.
12. Bow uses abs(pitch) (evaluate.py:524, 558): a backward lean counts.
13. both_feet_contact_fraction does not tell alternating steps from hopping.
14. common.joint_limit_frame_fraction is 0.98 or more in every gait and gesture file (0.82-0.87 only in the random-policy file). It does not discriminate. Likely cause, not checked: the idle mouth is held closed at its limit. Do not gate on it.
15. A diverged simulation is averaged in if values stay finite (lie_down_c04.json: trunk drop mean 8.7 m, action_rate mean above 400).
16. evaluate.py writes reports/eval/<task>.json by default and can overwrite older results. lie_down.json is a random-policy smoke run.
17. --seconds changes the number of cycles and the meaning of fractions. The lie_down c04 and c08 files used 14 s; the present default is 24 s with a 12 s period. They are not comparable with c12.
18. Seeds 1000-1009 selected checkpoints. Keep 2000-2009 unused.

## 7. Differences from the old proposal (training/PROGRESS.md:40-54)

| old | new | reason |
|---|---|---|
| 20 seeds, passes/20 | 160 trials per simulator, per-trial gates, >= 152 | agreed final test; 20 trials cannot bound failure rates |
| "0 falls" everywhere | 0 (pick, squat, bow), 1 (kick, lie, dance), 2 (turn), 4 per load (carry) | 0/160 still allows 2.3%; limits follow how dynamic the skill is and the baselines |
| falls only | falls + other terminations | lie_down failures hide in other_terminations |
| turn: yaw error within 10% | net yaw ratio; wider 0.85 on reversals; time to 90 deg added; snap-back guard | instantaneous error contains gait sway |
| kick: 18/20 strikes | 152/160, mid-stride only, ball speed band, displacement, time gain | standing starts and light touches must not count |
| kick: handoff delay not set | at least 0.1 s faster than stop-then-kick | measurable against a baseline |
| carry: "velocity tracking" | forward speed >= 0.105 m/s, error not above walker, 160 per load | old text had no number |
| carry: mouth motion < 10 mm | same, needs a new metric | present key is rad/s |
| carry: free-object retention | marked not measurable now | mouth model |
| pick: approach within 5 mm | trunk drift <= 20 mm; mouth height <= 27.8 mm | 5 mm is below the pick contract tolerance of 2 cm; 5 mm is kept as the height tolerance |
| pick: actual pickup | marked not measurable now | mouth model |
| lie: 5 s hold | same, plus 152/160, head contact <= 1%, descent speed | makes "controlled" and "no head support" numeric |
| squat: 5 +-1 cm | same, plus hold duration | maximum depth does not show a hold |
| bow: about 25 deg | 25 +-3 deg, signed, roll <= 5 deg, feet >= 0.98 | numeric |
| dance: about 24 mm, 10% rhythm | 24 +-6 mm, rate and switches, beat timing, no flight, drift | numeric |
| distilled: >= 95% of each expert | same, paired seeds, fall and metric gates, numeric switch tests | numeric |

Judgement numbers with no baseline or physics limit (please check): dance drift 5 cm, dance on-beat 0.90, lie head contact 1%, descent margin 2.5x, pick head contact 5%, distilled fall margin +2, kick speed band +-25%, bow tolerance +-3 deg, the 0.1 s time gain (a floor only), and every fall limit.

## 8. Values not found

- Raw result file for the original walker carry comparison (only the log line). Its per-load speed, velocity error and mouth angular speed.
- Stop-then-kick and stop-then-pick times.
- Measured results for the heuristic Crouch, Bow and Dance.
- Velstand run on the turn_fast schedule (+-1.57 rad/s).
- Any mouth excursion in mm.
- Recovery-to-standing values for kick_from_walk and pick_from_walk.
- Per-trial values or success counts in any result file.
- Any multi_skill_distilled result.
- bow_deep c12 and lie_down c12 scores (not read, as instructed).
