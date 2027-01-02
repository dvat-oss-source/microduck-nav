# Proposed pass marks: 10 heuristics and recover

Status: PROPOSED, not approved. Nothing was run, simulated or scored. Values come from files only.

Path prefixes: N = .; E = /Volumes/TB SSD/mac-projects-2026-12-15/microduck.

Seeds: propose 2000-2009 for the acceptance run (unused so far by this project's selection), and 0-9 while writing the tests. 10/10 has a Wilson 95% interval of about 72-100%, so a per-heuristic pass is weak evidence.

A trial is a success only if all per-trial rows of that heuristic hold.

## 1. Criteria

| heuristic | metric | pass mark | unit | seeds / trials | reason | source |
|---|---|---|---|---|---|---|
| all 10 + recover | falls (sim `fallen`: tilt > 60 deg or height < 0.02 m) | 0 | falls | 10 per scene; recover 40 | Standing actions must not fall. Frozen fall definition. | N/nav/sim.py:68-69, 764 |
| approach | final distance to the stand-off pose (0.25 m short of the object) | <= 0.05 | m | 10 | Goal tolerance of goto/follower. | N/tools/follower_sim_gate.py:80; N/nav/actions/skills.py:263-278 |
| approach | final yaw error (facing the object) | <= 10 | deg | 10 | Same goal tolerance. | N/tools/follower_sim_gate.py:80 |
| approach | object displacement | <= 0.02 | m | 10 | Frozen checker calls a larger pre-action move a disturbance. | N/nav/checker.py:309 |
| approach | trials meeting all criteria | >= 9 | of 10 | 10 | Baseline is 199/200 (99.5%) per goto leg; 1 miss allowed. | N/reports/STATUS.md:561 |
| follow (static object) | abs(range - 0.35), mean of last 3 s | <= 0.10 | m | 10 | Keeps range <= 0.45 m: 0.35 m is both the set distance and the planner "near" radius; 0.10 m is the gap to the 0.25 m stand-off. | N/nav/actions/behaviors.py:207; task_planner.py:183; skills.py:266 |
| follow (static) | final bearing error | <= 10 | deg | 10 | TurnToward tolerance ("facing it"). | N/nav/actions/behaviors.py:107 |
| follow (moving 0.05 m/s) | mean abs(range - 0.35) for t >= 5 s | <= 0.10 | m | 10 | Same band; target speed is half of the about 0.10 m/s that a 0.3 m/s command achieves. | N/nav/actions/behaviors.py:32-33 |
| follow (moving) | mean abs(bearing) for t >= 5 s | <= 20 | deg | 10 | Twice the static facing tolerance, for lag while moving. | N/nav/actions/behaviors.py:107 |
| follow | minimum range at any time | >= 0.14 | m | 10 | Robot inflation radius 0.1396 m: closer is a collision. | N/reports/FINAL_REPORT.md:219 |
| follow | trials meeting all criteria (each scene) | >= 9 | of 10 | 10 | Closed loop on ground truth; 1 miss for gait start. | proposal |
| unstick | backward travel along start heading, at end of back phase | 0.09 to 0.15 | m | 10 | Command 0.12 m with WalkDistance tolerance 0.03 m. | N/nav/actions/behaviors.py:124, 228 |
| unstick | yaw change | 60 +/- 8 | deg | 10 | Commanded turn and TurnInPlace tolerance. | N/nav/actions/behaviors.py:76, 228 |
| unstick | completion time | <= 13 | s | 10 | Sum of the two internal timeouts (6.0 + 6.6 s). | N/nav/actions/behaviors.py:85, 134 |
| unstick (wall scene) | clearance from wall gained, with no new contact after start of retreat | >= 0.09 | m | 10 | The action exists to leave an obstacle; same lower bound as travel. | N/nav/actions/behaviors.py:223-229 |
| unstick | trials meeting all criteria | 10 | of 10 | 10 | Fixed open sequence on ground truth. | proposal |
| patrol | position error at each of 6 arrivals (3 places, 2 loops) | <= 0.05 | m | 10 missions, 60 legs | goto tolerance. | N/tools/follower_sim_gate.py:80 |
| patrol | missions with all 6 legs done in order, 0 stair-hole entries | >= 9 | of 10 | 10 | 0.995^6 = 0.97 expected from the 199/200 leg baseline. | N/reports/STATUS.md:561 |
| patrol | time per leg | <= 120 | s | 60 legs | Executor default; older benchmark p95 was 103 s. | N/nav/actions/executor.py:187; N/reports/FINAL_REPORT.md:111 |
| explore | distinct rooms reached within 0.30 m of centre | 6 | of 6 rooms | 10 | "Every room"; 0.30 m is the planner "at" radius. | N/nav/actions/catalog.py:95; task_planner.py:183; mapping.py:427-431 |
| explore | peak head yaw each side during the scan in each room | >= 0.70 | rad | 10 x 6 rooms | 70% of the 1.0 rad scan amplitude, the ratio the existing head test uses. | N/tests/test_actions_sim.py:45; behaviors.py:304 |
| explore | missions meeting all criteria, 0 stair-hole entries | >= 9 | of 10 | 10 | 0.995^6 = 0.97 expected per mission. | N/reports/STATUS.md:561 |
| explore | mission time | <= 720 | s | 10 | 6 legs x 120 s. A 6-room route took 380.8 s. | N/reports/STATUS.md:406 |
| lean | change of trunk pitch (command 0.12 rad) and, separate run, roll (0.12 rad), mean of last 0.5 s of hold | 6.9 +/- 1.7 | deg | 10 + 10 | Command 6.9 deg; 25% tracking error allowed. Disclosure: the old 0.15 rad probe (7.4/7.6 deg, 86-88%) would be inside this. | N/nav/actions/behaviors.py:8, 369 |
| lean | trunk xy drift | <= 0.02 | m | 10 | A posture action must not walk; same 2 cm disturbance limit. | N/nav/checker.py:309 |
| lean | tilt 1 s after the end | <= 5 | deg | 10 | Policy hand-off needs tilt < 5 deg. | N/nav/sim.py:72 |
| lean | trials meeting all criteria (per axis) | 10 | of 10 | 10 | Deterministic command. | proposal |
| crouch | drop of trunk-foot height (command 20 mm), mean of last 0.5 s of hold | 20 +/- 5 (15 to 25) | mm | 10 | Catalog says about 2 cm; +/-5 mm was the "alive" (untracked) range, so smaller precision means nothing. | N/nav/actions/catalog.py:118; E/upstream/microduck_rl/src/mjlab_microduck/tasks/microduck_velstand_env_cfg.py:309-313 |
| crouch | trunk tilt during hold; xy drift | <= 5; <= 0.02 | deg; m | 10 | Hand-off tilt limit; disturbance limit. | N/nav/sim.py:72; N/nav/checker.py:309 |
| crouch | height 1 s after end, relative to start | within 5 | mm | 10 | Returns to standing; same 5 mm resolution. | same as above |
| crouch | trials meeting all criteria | 10 | of 10 | 10 | Deterministic command. | proposal |
| localize | true position error when it reports converged | <= 0.05 | m | 10 | Terminal xy limit used to derive the convergence gate. | N/data/convergence_threshold.json (_provenance rules) |
| localize | true yaw error when converged | <= 10 | deg | 10 | Terminal yaw limit, same file. | N/data/convergence_threshold.json (_provenance rules) |
| localize | time in localize state until P_xy trace <= 6.31e-4 m2, yaw var <= 5.62e-4 rad2, fix age <= 10 s | <= 20 | s | 10 | Configured budget_s. | N/data/convergence_threshold.json:131, 166-167 |
| localize | trials meeting all criteria | >= 9 | of 10 | 10 | Odom+fiducial nav baseline 179/200 (89.5%). | N/reports/STATUS.md:558 |
| tilt_head | head_roll joint delta from default (command +0.22 rad), at 0.7 to 1.0 s | >= 0.154 | rad | 10 | 70% of command, the existing head-tracking test ratio. Disclosure: the old probe (0.23 of 0.30 = 77%) would pass. | N/tests/test_actions_sim.py:45; behaviors.py:6, 347 |
| tilt_head | trunk tilt; xy drift | <= 5; <= 0.02 | deg; m | 10 | Gaze must not disturb stance. | N/nav/sim.py:72; N/nav/checker.py:309 |
| tilt_head | trials meeting all criteria | 10 | of 10 | 10 | Deterministic command. | proposal |
| kick (nav) | ball displacement and peak speed | >= 0.30 and >= 0.30 | m, m/s | 10 | Task definition. | N/data/skill_contracts.json:9172 |
| kick (nav) | direction error over 2 s | <= 30 | deg | 10 | Task definition. | N/data/skill_contracts.json:9172 |
| kick (nav) | ball movement before the kick policy starts | <= 0.02 | m | 10 | Frozen checker. | N/nav/checker.py:309 |
| kick (nav) | successful trials | >= 8 | of 10 | 10 | Baseline 150/200 (75%, Wilson 68.6-80.5) on the flat approach sweep; 8/10 is not below it. Canonical 50-task result is lower (19/50 to 21/50). | N/reports/STATUS.md:512-513, 558 |
| kick (nav) | time | <= 60 | s | 10 | Catalog cost 25 s; about 2x margin. | N/nav/actions/catalog.py:137 |
| kick (nav) | wrong morphology refuses with skill_morphology_mismatch, no kick policy activation | 10 | of 10 | 10 | Fail-closed contract. | N/nav/fsm.py:143-157 |
| recover back | stands (tilt < 15 deg, height >= 0.09 m, held 0.5 s; hold complete) within 6 s, velstand only | 10 | of 10 | 10 | Standup episode is 6 s; get-up gate G5 uses the same rule. | N/nav/skills.py:45-46; E/nav/reports/dev/v6/skills/getup/eval/g5_velstand/RESULTS.md |
| recover front | stands (tilt < 15 deg, height >= 0.09 m, held 0.5 s; hold complete) within 6 s, velstand only | 10 | of 10 | 10 | Standup episode is 6 s; get-up gate G5 uses the same rule. | N/nav/skills.py:45-46; E/nav/reports/dev/v6/skills/getup/eval/g5_velstand/RESULTS.md |
| recover side_left | stands (tilt < 15 deg, height >= 0.09 m, held 0.5 s; hold complete) within 6 s, velstand only | 10 | of 10 | 10 | Standup episode is 6 s; get-up gate G5 uses the same rule. | N/nav/skills.py:45-46; E/nav/reports/dev/v6/skills/getup/eval/g5_velstand/RESULTS.md |
| recover side_right | stands (tilt < 15 deg, height >= 0.09 m, held 0.5 s; hold complete) within 6 s, velstand only | 10 | of 10 | 10 | Standup episode is 6 s; get-up gate G5 uses the same rule. | N/nav/skills.py:45-46; E/nav/reports/dev/v6/skills/getup/eval/g5_velstand/RESULTS.md |
| recover pooled | successes over 4 directions | 40 | of 40 | 40 | G5 requires Wilson lower bound >= 0.90; 40/40 gives 0.912, 39/40 gives 0.871. | g5_velstand/RESULTS.md (PASS / FAIL section) |
| recover | falls during 2 s zero-command atlantis_walk hand-off | 0 | falls | 40 | The robot must be able to resume. | g5_velstand/RESULTS.md |

## 2. How a test can call each one

| action | callable now | missing |
|---|---|---|
| approach | Catalog factory is None (catalog.py:70). Use `S.ApproachSkill("ball")` with `Executor.for_scene(..., ball=(x,y), nav_policy="atlantis_walk")`; task_planner.Grounded.make special-cases it (task_planner.py:74-80). | NavStack loads the follower gate from reports dirs and may flag it stale. Morphology/walker differ from the catalog's "velstand". |
| follow | Factory exists: `S.BehaviorSkill(B.FollowTarget("t", duration=25))` or `catalog.get("follow").factory(object="t")`. Set `ex.ctx.objects["t"] = lambda: xy(ex.sim.t)`. | Moving-target function (in the test). |
| unstick | Factory exists: `S.BehaviorSkill(B.Unstick())`. | Nothing detects "stuck"; wall scene setup (apartment pose). |
| patrol | Factory None. **mission.patrol() does not exist: there is no nav/mission.py** and no patrol function in nav, tools, tests or training. A test can compose `CH.Sequence(S.GotoSkill(a), S.GotoSkill(b), S.GotoSkill(c), ...)` or `CH.Loop(..., times=2)`. | The patrol action itself. |
| explore | Factory None. **mission.explore() does not exist.** A test can compose goto + `B.HeadScan` over `ex.nav.room_places()` (executor.py:103-110). | The explore action; setting the "explored" fact. |
| lean | Factory exists: `S.BehaviorSkill(B.Lean(roll=..., pitch=..., duration=3.0))`. Default duration 1.5 s holds full amplitude only 0.5 s; use 3.0 s. | Nothing. |
| crouch | Factory exists: `S.BehaviorSkill(B.Crouch(depth=0.02, duration=3.0))`. | Nothing. |
| localize | Factory None. NavFSM reaches its "localize" state only when the localizer advertises active_look, which is true only for mode learned+fiducial (localization.py, Localizer.__init__), or if NavFSM(active_look=True) is passed. NavStack.make_fsm passes neither a learned model nor active_look (executor.py:94-101). | A localize skill, and the learned odometry model path and hash. |
| tilt_head | Factory exists: `S.BehaviorSkill(B.TiltHead())`. | Nothing. |
| kick (nav) | Factory exists: `S.KickSkill("ball", direction)`. Needs `nav.skills.benchmark_ball_sim("atlantis_walk")`, objects["ball"], `NavStack(sim, "atlantis_walk")`, `Executor(sim, ...)`. `Executor.for_scene` cannot be used (wrong morphology). | A helper that builds this; not covered by tests/test_actions_sim.py. |
| recover | `nav.skills.make_fallen(ex.sim, orient, seed, stand_policy="velstand")` then `S.RecoverSkill(keys=("velstand",), max_time_s=6.0)`. The default keys fall back to "stand", which would hide a velstand failure. | 2 s atlantis_walk hand-off step (in the test). |

## 3. Scenes and set-up (proposed)

| action | scene, start | motion / disturbance | duration / max time |
|---|---|---|---|
| approach | flat, pose (0,0,0); ball at 1.0 m, bearing drawn from seed in +/-45 deg | none; measure ball displacement | max 40 s |
| follow | flat, (0,0,0). Static: target 0.8 m ahead, bearing +/-30 deg. Moving: starts 0.8 m ahead, moves 0.05 m/s on a line 30 deg off the start heading, side from seed | virtual point, no collision body | static 10 s; moving 25 s (max 30 s) |
| unstick | (a) flat, (0,0,0). (b) apartment, facing a wall with about 0.02 m gap ahead of the head, free space behind (pose to be chosen from the map) | wall | max 13 s (executor max_time 15 s) |
| patrol | apartment, default spawn (2.0, 0.0), seeded yaw; office, corridor, kitchen (room centres), 2 loops | none | 120 s per leg, 720 s total |
| explore | apartment, same spawn; all 6 rooms; one HeadScan cycle (3 s) per room | none | 720 s |
| lean | flat, standing, settled 1 s | none | 3 s action + 1 s settle |
| crouch | flat, standing, settled 1 s (record start height) | none | 3 s action + 1 s settle |
| localize | apartment, seeded room-centre start; estimator initialised 0.10 m and 10 deg wrong (offset direction from seed). Note: the initial covariance (p0_pos, p0_head 0.02 rad) must be widened to match, or fixes may be gated out | the initial estimate error | 20 s looking budget; max 40 s |
| tilt_head | flat, standing | none | 1.0 s; max 5 s |
| kick (nav) | benchmark_ball_sim flat, (0,0,0); ball at 0.3 / 0.5 / 0.75 / 1.0 m, bearing from seed; direction = 0 | none after start | max 60 s |
| recover | flat, allcollisions morphology (B), make_fallen (drop 0.15 m, 1.5 s hold, jitter 0.15 rad), 10 seeds per direction | the fall | 6 s + 2 s hand-off |

## 4. What nav.sim can and cannot measure

| action | can measure | cannot measure |
|---|---|---|
| approach | true pose error, ball motion, contacts, time | perception of the object (GT position is given), real floor and servo behaviour |
| follow | range, bearing, falls | a real person or detector: no detection noise, latency or occlusion; no collision with the virtual target |
| unstick | travel, yaw, wall contacts | detection of being stuck (no code); entanglement, carpet, snagging |
| patrol / explore | arrivals, holes (by geometry, needs the checker), time, falls | dynamic obstacles; semantic "inspection" of a room; whether anything was seen during the scan |
| lean / crouch | trunk angles, height, drift, joint angles | real servo sag, heat and battery behaviour beyond the model |
| localize | estimate error against GT, covariance, fix age, rendered-marker detections | real camera (blur, lighting, lens, latency); detections come from MuJoCo renders |
| tilt_head | joint angle, trunk disturbance | how the gesture looks to a person |
| kick (nav) | ball speed, direction, displacement, pre-contact | ball perception, real ball/floor contact and rolling |
| recover | stand time, tilt, height, falls, all four directions | falls with momentum from walking, against walls or furniture; real shell contact |

## 5. recover: present values

data/skill_contracts.json:8916+ (policy atlantis_standup_flat, md5 dcf3e735..., supported: false, max_time_s 10, protocol morphology robot_walk_backlash.xml):

| direction | success / trials | policy |
|---|---|---|
| back | 0/5 | atlantis_standup_flat |
| front | 0/5 | atlantis_standup_flat |
| side_left | 0/5 | atlantis_standup_flat |
| side_right | 0/5 | atlantis_standup_flat |

All 20 start "fallen" with end trunk height about -0.1 m: the walk morphology has no trunk-floor collision, so the robot sinks. These are not velstand values.

Existing velstand evidence (read, not re-run):
- Morphology B (allcollisions), DEV seeds 1000000-1000016: back 17/17 (done 1.06-1.16 s), front 17/17 (0.82-0.96), side_left 17/17 (1.20-1.32), side_right 17/17 (0.98-1.06), 0 hand-off falls. E/nav/reports/dev/v6/skills/getup/eval/g5_velstand/RESULTS.md.
- Canonical walk morphology: velstand 0/35; allcollisions 35/35. E/nav/reports/dev/v4/pickrec/DECISION.md.
- docs/ACTIONS.md:107 also quotes 3/3 front and back.

Side falls CAN be made now: FALL_ORIENTS has side_left and side_right (N/nav/skills.py:397-404). The marks above were set from the G5 rule, but the existing G5 data would meet them; a new run on seeds 2000-2009 is confirmation, not a new test of difficulty. A pass applies to morphology B only and does not make the contract "supported".

## 6. crouch: what velstand really reaches

**Not found.** No file I read has a measured trunk height for the locked velstand under a body_pose z command.
- behaviors.py:4-8 measured pitch and roll only.
- E/upstream/policies/manifest.json says v8 velstand steers roll/pitch (about +/-10 deg) and does not mention z.
- microduck_velstand_env_cfg.py:308-313 comments that the then-deployed velstand ignored body commands (0 mm / 0 deg) and that alpha_stand did not track z (crouch -> 0). That is about earlier policies, not a measurement of this ONNX.
So the crouch mark may fail. For comparison, the deep_squat proposed target is 5 cm within 1 cm (N/training/PROGRESS.md:49), and reports/eval/deep_squat_c10.json records 4.87 cm (mjlab, a different simulator and height reference).

## 7. kick (nav): contracts and refusal conditions

Contracts (N/data/skill_contracts.json): right = kick_right, ball target in trunk frame (0.095, -0.037) m; left = mirrored kick_right, (0.095, +0.037) m; both tol_half 0.025 m, direction_bias 0, duration 2.0 s, md5 9695407b..., supported true. Protocol: scene flat, dynamics training cb8561f6_nominal_v2, morphology robot_walk_backlash.xml, stand policy atlantis_walk (md5 5e13c503...), ball apartment_sphere_40mm_25g_origin_floor_v1.

NavFSM refuses (N/nav/fsm.py:143-201) with: skill_dynamics_mismatch; skill_dynamics_version_mismatch; skill_morphology_mismatch; skill_ball_model_mismatch (ball mass 0.025 kg, inertia, radius 0.04, friction, solver params); skill_stand_policy_mismatch (sim initial policy or md5); skill_policy_invalid; skill_policy_mismatch; skill_unsupported_kick.
Later in the run it also fails with: skill_precision_unachievable, a kick_stage_plan reason, kick_stage_clearance, follower_stuck, kick_ball_unstable, kick_retarget_limit, kick_approach_exhausted, skill_precondition, handoff_timeout, kick_handoff_precondition. A fall leads to recovery_unsupported (recover contract unsupported).

## 8. Bugs and gaps seen (not corrected)

1. follow: vx = 0.8 x (range - 0.35) has no dead-band compensation (behaviors.py:218, 32-34). velstand stands still for vx <= 0.15 forward and needs about 0.28 backward. So it can stop up to about 0.19 m too far (more if 0.2 is needed to start), and about 0.35 m of closeness error is needed before it backs up. The static mark is likely to fail for this reason.
2. follow: returns SUCCESS at the end of the duration whatever the range; vx = 0 when abs(bearing) >= 0.8 rad.
3. unstick: always turns left 60 deg; no obstacle or stuck sensing; BackUp cannot tell that it is blocked behind (only times out).
4. lean / crouch: return SUCCESS without checking the pose; default 1.5 s has only 0.5 s at full command (behaviors.py:357-366); out-of-range values are clipped silently (commands.py BODY_LIMITS).
5. tilt_head: no ramp out; SUCCESS is time only.
6. patrol, explore: catalog notes name mission.patrol()/explore(), which do not exist; patrol and localize are marked status "implemented" with factory None; docs/ACTIONS.md repeats this.
7. explore: room_places() silently drops a room whose centre is lethal (executor.py:103-110).
8. approach: not available() (factory None) yet the planner includes it; ApproachSkill runs a plain nav goto, so a ball is not a planning obstacle there (only the kick task overlays it).
9. approach and kick: GotoSkill/KickSkill read ctx.nav.policy (skills.py:254, 291) before the "needs ctx.nav" check, so a missing NavStack gives AttributeError.
10. localize: unreachable through NavStack (see section 2).
11. kick: Executor.for_scene default morphology makes the factory refuse; the catalog marks it only as "contract-gated".
12. recover (affects FSM users): the FSM uses the contract policy atlantis_standup_flat and refuses, while RecoverSkill uses velstand.
13. ensure_policy forces a switch when the settle times out and always returns True (skills.py:58-65), so a test cannot see that case.
