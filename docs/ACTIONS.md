# Microduck action library

`nav/actions/` puts everything the robot can do behind one interface and chains it with the nav stack.

- `commands.py`: the shared 13D command block, split into channels (`twist | head | body`) with the trained ranges.
- `behaviors.py`: the new **heuristic actions**. These are closed-loop controllers that drive an existing learned policy (mostly `velstand`) through its command inputs, with no new training.
- `skills.py`: wrappers for learned policies (kicks, ground pick, roulade, sit/stand, recovery) and for nav (`goto`, `approach`, the FSM kick).
- `chain.py`: behavior-tree combinators: `Sequence`, `Fallback`, `Retry`, `Loop`, `Parallel`, `Wait`, `Step`.
- `task_planner.py`: a symbolic A* planner over the catalog's preconditions and effects, plus a mission language.
- `executor.py`: runs a skill, tree, mission or goal on `nav.sim`. It watches for falls, recovers, re-plans and retries.
- `catalog.py`: one entry per physical action, with its implementation, status, policies and training task.

## The robot (what limits the action set)

The microduck is about 25 cm tall, with 14 Dynamixel XL330 servos at a 50 Hz policy rate:

- Each leg (2): hip_yaw, hip_roll, hip_pitch, knee, ankle.
- Head (4): neck_pitch, head_pitch, head_yaw, head_roll.

It has no arms and no jaw motor (the mouth is a passive scoop), and an IMU sits in the trunk. Every
policy shares one 61D observation layout, so all of them can be swapped at runtime with `Sim.switch_policy`
(settle first, then switch with continuous joint targets). Chaining actions depends on that.

## Capability map

| action | category | impl | status | policies | training task |
|---|---|---|---|---|---|
| `goto` | locomotion | nav | verified | velstand | Mjlab-VelStand-Rough-Backlash-MicroDuck |
| `approach` | locomotion | nav | verified | velstand | - |
| `walk_velocity` | locomotion | heuristic | verified | velstand | - |
| `walk_distance` | locomotion | heuristic | verified | velstand | - |
| `strafe` | locomotion | heuristic | verified | velstand | - |
| `back_up` | locomotion | heuristic | experimental | velstand | - |
| `turn_in_place` | locomotion | heuristic | verified | velstand | - |
| `turn_toward` | locomotion | heuristic | verified | velstand | - |
| `orbit` | locomotion | heuristic | verified | velstand | - |
| `follow` | locomotion | heuristic | verified | velstand | - |
| `unstick` | locomotion | heuristic | implemented | velstand | - |
| `patrol` | locomotion | composite | verified | velstand | - |
| `explore` | locomotion | composite | verified | velstand | - |
| `walk_rough` | locomotion | learned | experimental | velocity_hard | Mjlab-Velocity-HardRough-MicroDuck |
| `turn_in_place_fast` | locomotion | new_policy | experimental | turn_fast | Mjlab-TurnInPlace-Flat-MicroDuck |
| `carry_walk` | locomotion | new_policy | verified | carry_walk | Mjlab-CarryWalk-Flat-MicroDuck |
| `sit` | posture | learned | verified | sitstand | Mjlab-SitStand-Flat-MicroDuck |
| `stand` | posture | learned | verified | sitstand, velstand | Mjlab-SitStand-Flat-MicroDuck |
| `recover` | posture | learned | verified | velstand, stand | Mjlab-VelStand-Rough-Backlash-MicroDuck |
| `lean` | posture | heuristic | verified | velstand | - |
| `crouch` | posture | heuristic | implemented | deep_squat | - |
| `lie_down` | posture | new_policy | experimental | lie_down | Mjlab-LieDown-Flat-MicroDuck |
| `look_at` | gaze | heuristic | verified | velstand | - |
| `look_around` | gaze | heuristic | verified | velstand | - |
| `localize` | gaze | nav | verified | velstand | - |
| `nod` | gaze | heuristic | verified | velstand | - |
| `shake_head` | gaze | heuristic | verified | velstand | - |
| `tilt_head` | gaze | heuristic | verified | velstand | - |
| `kick` | manipulation | nav | verified | velstand, kick_right, kick_left | Mjlab-BallKick-Flat-MicroDuck |
| `kick_in_place` | manipulation | learned | verified | kick_right | Mjlab-BallKick-Flat-MicroDuck |
| `push_ball` | manipulation | heuristic | experimental | velstand | - |
| `ground_pick` | manipulation | learned | verified | pick | Mjlab-GroundPick-Flat-MicroDuck |
| `kick_from_walk` | manipulation | new_policy | verified | kick_from_walk | Mjlab-KickFromWalk-Flat-MicroDuck |
| `pick_from_walk` | manipulation | new_policy | experimental | pick_from_walk, walk | Mjlab-PickFromWalk-Flat-MicroDuck |
| `grasp` | manipulation | new_policy | experimental | grasp_v2 | Mjlab-GraspV2-Flat-MicroDuck |
| `grasp_v3` | manipulation | new_policy | experimental | grasp_v3 | Mjlab-GraspV3-Flat-MicroDuck |
| `head_push` | manipulation | new_policy | spec | head_push | Mjlab-HeadPush-Flat-MicroDuck (proposed) |
| `roulade` | acrobatic | learned | verified | roulade | Mjlab-Roulade-Flat-MicroDuck |
| `spin_roller` | acrobatic | hardware | spec | - | Mjlab-Spin-Flat-MicroDuck |
| `swizzle_roller` | locomotion | hardware | spec | - | Mjlab-Velocity-Swizzle-MicroDuck |
| `crouch_glide_roller` | acrobatic | hardware | spec | - | Mjlab-RollerCrouch-Flat-MicroDuck |
| `bow` | expressive | heuristic | verified | velstand | - |
| `bow_deep` | expressive | new_policy | verified | bow_deep | Mjlab-Bow-Flat-MicroDuck |
| `wiggle` | expressive | heuristic | verified | velstand | - |
| `dance` | expressive | heuristic | verified | velstand | - |
| `dance_steps` | expressive | new_policy | experimental | dance_steps | Mjlab-DanceSteps-Flat-MicroDuck |
| `celebrate` | expressive | heuristic | verified | velstand | - |
| `greet` | expressive | heuristic | verified | velstand | - |
| `deep_squat` | expressive | new_policy | verified | deep_squat | Mjlab-DeepSquat-Flat-MicroDuck |
| `jump` | acrobatic | infeasible | implemented | - | - |
| `run` | locomotion | infeasible | implemented | - | - |
| `climb_stairs_tall` | locomotion | infeasible | implemented | - | - |

Status meanings:
- **verified**: the action was run end to end on `nav.sim` (training dynamics, skill morphology), and the matching test is in `tests/test_actions_sim.py`.
- **implemented**: the code exists but hasn't been exercised in sim.
- **spec**: the action is described but has no executable code yet.

New policies are planned in [NEW_POLICIES.md](NEW_POLICIES.md).

## New heuristic actions (`behaviors.py`)

Measured on `nav.sim` with velstand (flat floor, training dynamics). Positive head_yaw looks left.
Positive head_pitch looks down: the mouth drops 2.4 cm at +0.5. Positive neck_pitch is **not tracked**,
so a forward head fold uses negative neck_pitch. Body pitch +0.15 gives a 7.4° nose-down trunk.

velstand has a **dead band**: it stands still for |vx| ≤ 0.15 and |vy| ≤ 0.15. Going backwards needs
about 0.28, and forward 0.2 walks. `DEADBAND` in `behaviors.py` handles this.

| group | behaviours |
|---|---|
| locomotion | `Stop`, `WalkVelocity`, `WalkDistance` (closed-loop, heading held), `Strafe`, `BackUp`, `TurnInPlace` (by angle or to heading), `TurnToward`, `Orbit` (walk forward along a circle, because lateral gain is tiny), `FollowTarget`, `Unstick`, `drive_to` |
| gaze | `HeadPose`, `LookAt` (tracks an object, works while walking), `HeadScan`, `Nod`, `ShakeHead`, `TiltHead` |
| posture | `BodyPose`, `Lean`, `Crouch`, `Bow` |
| expressive | `Choreography` (keyframes per channel), `Wiggle`, `Dance`, `Celebrate`, `Greet` |
| object | `PushBallTo` dribbles a ball to a goal: line up behind it, walk through it, go around if on the wrong side, repeat. In the probe it moved a ball 1.2 m to within 15 cm of its goal in 30 s of sim time. |

### Sim probe results (2026-12-21)

- Nod, shake, look-at, head scan, bow, wiggle, celebrate, greet, dance, turn ±90°, walk 0.3 m, strafe, back-up, orbit, walk + look-at in parallel, sit, nod while seated, stand, and roulade (lands upright, about 0.5 m forward) all succeeded.
- Kicks in place: right kick moved the ball 0.29 m, left kick 0.23 m. Ground pick ended upright.
- **Recovery:** `velstand` stands up from front, back and side falls in 0.9-1.2 s (3/3 seeds, front and back). `alpha_stand` also went 6/6. The user's `atlantis_standup_flat` and `standup_rough` went 0/6. That is why `RecoverSkill` uses velstand, with stand as the fallback. Note that `data/skill_contracts.json` still lists `recover` as unsupported, pointing at atlantis_standup_flat. It should be re-measured with velstand.
- **Missions:** `look_around; sit; goto corridor; nod 2; goto office` ran in the apartment. The planner inserted `stand` before `goto`, and both gotos used the lattice planner and the follower (atlantis_walk).
- The FSM kick (`kick ball 0`) is **contract-gated**: `NavFSM` refuses unless the Sim uses walk morphology, the benchmark ball model and the atlantis_walk stand policy. Use `nav.skills.benchmark_ball_sim` for nav kicks. `kick_in_place` works on any Sim.

## Chaining

Three layers, from manual to automatic:

1. **Behavior trees** (`chain.py`):
   ```python
   Sequence(GotoSkill("office"),
            Parallel(BehaviorSkill(WalkDistance(0.3)), BehaviorSkill(LookAt("ball", duration=None))),
            Fallback(kick_in_place("right"), BehaviorSkill(PushBallTo("ball", goal=(0, 1.5)))),
            BehaviorSkill(Celebrate()))
   ```
   `Parallel` merges commands by channel, so the walker follows the path while the head tracks a target.
2. **Missions** (`task_planner.parse_mission` and `Executor.run_mission`):
   `"look_around; sit; goto kitchen; kick ball 90; dance 1"`. Each step's preconditions are planned
   from the observed state, so `sit; goto x` becomes `sit, stand, goto(x)`, and a fallen robot gets `recover` first.
3. **Goals** (`Executor.achieve(Goal(...))`): plans the whole chain with A*, using catalog costs.
   `Goal(facts={"kicked:ball"}, posture="sitting")` from sitting gives `stand → approach(ball) → kick_in_place(ball) → sit`.
   Actions join the planner automatically once their policy is in `policies.lock.json`, so newly trained policies need no planner changes.

Fall handling: the executor aborts the running skill on a fall unless the skill tolerates transient
tilt (roulade, recovery). It then runs `RecoverSkill`, observes the state again, re-plans and retries the step (bounded).

## Running

```bash
export MICRODUCK_ROOT=~/microduck   # policies, upstream scenes, nav/data, nav/reports
PY=$MICRODUCK_ROOT/upstream/microduck_rl/.venv/bin/python
$PY tools/run_mission.py "nod 2; bow; turn_in_place 90; walk_distance 0.3; dance 1"
$PY tools/run_mission.py --scene apartment --nav "look_around; sit; goto corridor; nod 2; goto office"
$PY -m pytest tests/test_actions_planner.py tests/test_actions_sim.py -q
```

If this checkout lacks the gate file, `NavStack` uses `$MICRODUCK_ROOT/nav/reports` for the follower gate
and for the hash-pinned A6 footprint calibration. The atlantis_walk follower gate was produced by an older
`follower.py`. Interactive missions reuse its recorded closed-loop sigma and flag `stale_gate` in the
provenance. Benchmarks should rerun `tools/follower_sim_gate.py`.

## Run by name

`python -m nav.actions list` shows each action and policy; `python -m nav.actions NAME [key=value ...]` runs one.
Actions that need the motorised jaw run on the 15-joint "mouth-v1" model; the executor hands control back to
`velstand` after them. Results, status and known limits: section "Skills" in README.md.
