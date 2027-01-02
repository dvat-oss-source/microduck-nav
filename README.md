# microduck-nav

Simulation-only navigation stack for a small bipedal robot (CPU MuJoCo + BAM): mapping, lattice planner, MPPI path follower, learned + fiducial odometry, skill FSM.

- `nav/` — runtime stack (planner, follower, mapping, localization, FSM)
- `tools/` — gates, benchmarks, rendering
- `tests/` — test suite
- `CONTRACTS.md` — interface spec; `policies.lock.json` — policy registry
- `reports/` — final reports
- `nav/actions/` — action library: heuristic behaviours, learned-skill wrappers, behaviour trees, task planner, executor ([docs/ACTIONS.md](docs/ACTIONS.md))
- `docs/NEW_POLICIES.md` — training plan for new policies
- `training/` — training harness: tasks and rewards (`tasks.py`), PC, Kaggle and Colab jobs, evaluation against fixed limits (`evaluate.py`, `marks.py`), distillation (`distill.py`). Status: [training/PROGRESS.md](training/PROGRESS.md), results: [training/FINAL_REPORT.md](training/FINAL_REPORT.md)
- `tools/nav_accept.py`, `tools/distill_accept.py`, `tools/measure_actions.py` — acceptance tests in `nav.sim` for policies, the combined policy and the heuristics
- `models/` — all trained policies ([models/README.md](models/README.md))

Large artifacts (seed sets, traces, models, videos under `data/` and `reports/`) are not included.

## Skills

Each trained policy and each heuristic is a named action. The executor, the task planner and a mission call it by that name.

Set-up: you need MuJoCo, ONNX Runtime and `bam`, and checkouts of https://github.com/pollen-robotics/microduck_rl (not included here, non-commercial meshes):

| place | commit | paths |
|---|---|---|
| `$MICRODUCK_ROOT/upstream/microduck_rl` | 53b8971b, plus `scripts/odom_anchor_sets.json` from b131352f | `src/mjlab_microduck/robot`, `scripts` |
| `$MICRODUCK_ROOT/upstream/rl_cb8561f6` | cb8561f6 | `src/mjlab_microduck` |
| `$MICRODUCK_RL_ROOT` | 5cb94acc | `src/mjlab_microduck` |

Set `MICRODUCK_ROOT` to `models/locked` of this repository.

```bash
python -m nav.actions list                                   # all actions and policies
python -m nav.actions bow_deep                               # run one action
python -m nav.actions goto place=office --seed 1             # with parameters
python tools/run_mission.py --scene apartment --nav --ball 3.0 0.0 "localize; goto corridor; turn 90; bow_deep; goto office"
```

An experimental action runs when you call it by name. A plan that the planner makes alone does not use it.

The results are from `nav.sim` (simulation only, no hardware) with very small samples: 2 or 3 seeds per action.

| skill | type | status | nav.sim success (seeds), falls | known limits |
|---|---|---|---|---|
| `goto` | heuristic | verified | 2/2, 0 falls | atlantis_walk follower with true pose; places are the room names of the map |
| `approach` | heuristic | verified | 2/2, 0 falls | uses the true object position |
| `walk_velocity` | heuristic | verified | 2/2, 0 falls | open loop; forward commands below 0.25 often do not start |
| `walk_distance` | heuristic | verified | 2/2, 0 falls | forward commands below 0.25 often do not start on the jaw model; policy=KEY picks a walker |
| `strafe` | heuristic | verified | 2/2, 0 falls | small lateral gain |
| `back_up` | heuristic | verified | 5/5, 0 falls | needs a command of 0.35 or more on the jaw model |
| `turn_in_place` | heuristic | verified | 2/2, 0 falls | velstand walker |
| `turn_toward` | heuristic | verified | 2/2, 0 falls | true object position |
| `orbit` | heuristic | verified | 2/2, 0 falls | true object position |
| `follow` | heuristic | verified | 2/2, 0 falls | true object position |
| `unstick` | heuristic | implemented | 2/2, 0 falls | does not detect that it is stuck |
| `patrol` | heuristic | verified | 2/2, 0 falls | needs the apartment map |
| `explore` | heuristic | verified | 2/2, 0 falls | needs the apartment map |
| `walk_rough` | policy | experimental | 0/3, 0 falls | times out on the flat floor: the policy does not cover the distance; partial training |
| `turn_in_place_fast` | policy | experimental | 3/3, 0 falls | not compared with velstand; mjlab 95/160 (drift) |
| `carry_walk` | policy | verified | 3/3, 0 falls | no held object is simulated |
| `sit` | policy | verified | 3/3, 0 falls | - |
| `stand` | policy | verified | 3/3, 0 falls | from sitting |
| `recover` | policy | verified | 3/3, 0 falls | full-collision model only |
| `lean` | heuristic | verified | 2/2, 0 falls | about 7 deg |
| `crouch` | heuristic | implemented | 2/2, 0 falls | holds deep_squat at a partial phase |
| `lie_down` | policy | experimental | 0/3, 0 falls | does not lie down in this simulator (training dynamics) |
| `look_at` | heuristic | verified | 2/2, 0 falls | true object position |
| `look_around` | heuristic | verified | 2/2, 0 falls | - |
| `localize` | heuristic | verified | 2/2, 0 falls | jaw model: uses the 14-joint camera kinematics of the renderer |
| `nod` | heuristic | verified | 2/2, 0 falls | - |
| `shake_head` | heuristic | verified | 2/2, 0 falls | - |
| `tilt_head` | heuristic | verified | 2/2, 0 falls | - |
| `kick` | heuristic | verified | 2/2, 0 falls | runs only on the 14-joint benchmark ball scene; refuses on the jaw simulator, so not for missions there |
| `kick_in_place` | policy | verified | 3/3, 0 falls | ball must be at the foot |
| `push_ball` | heuristic | experimental | 1/2, 0 falls | true ball position; can time out |
| `ground_pick` | policy | verified | 3/3, 0 falls | lifts nothing |
| `kick_from_walk` | policy | verified | 3/3, 0 falls | works from 0.5 m behind the ball; often misses from farther away, and did so after goto in the apartment mission (2/2 seeds); right foot; true ball position |
| `pick_from_walk` | policy | experimental | 3/3, 0 falls | blind scoop, lifts nothing; mjlab 140/160 |
| `grasp` | policy | experimental | 0/3, 1 falls | nav.sim 0/3 held, 1 fall; do not rely on it (mjlab evaluator 32/32 held 2 s, no final check); object must be 125 mm ahead +/-3 mm, the policy does not see it; head touches the floor in the grip |
| `grasp_v3` | policy | experimental | 0/3, 2 falls | does not hold the object in nav.sim; can fall |
| `roulade` | policy | verified | 3/3, 0 falls | - |
| `bow` | heuristic | verified | 2/2, 0 falls | shallow (heuristic) |
| `bow_deep` | policy | verified | 3/3, 0 falls | - |
| `wiggle` | heuristic | verified | 2/2, 0 falls | - |
| `dance` | heuristic | verified | 2/2, 0 falls | - |
| `dance_steps` | policy | experimental | 3/3, 0 falls | no final check for this file; a 2 s stand follows |
| `celebrate` | heuristic | verified | 2/2, 0 falls | - |
| `greet` | heuristic | verified | 2/2, 0 falls | - |
| `deep_squat` | policy | verified | 3/3, 0 falls | - |

Not callable:

- `head_push`: no trained policy head_push
- `spin_roller`: needs other hardware (roller hardware variant)
- `swizzle_roller`: needs other hardware (roller hardware variant)
- `crouch_glide_roller`: needs other hardware (roller hardware variant)
- `jump`: infeasible (XL330 ~0.6 N.m stall; body weight ~0.6 kg on ~5 cm levers gives no take-off margin)
- `run`: infeasible (servo speed and torque limits; envelope tops out at vx 0.5 m/s commanded (~0.25 achieved))
- `climb_stairs_tall`: infeasible (leg length ~10 cm; HardRough trains up to 4 cm)

Apartment mission (2 seeds): localize, goto, turn, bow_deep and goto passed; kick_from_walk did not move the ball, so the mission stopped there. The same mission without the kick, with dance_steps and a last goto: passed on 2/2 seeds.

