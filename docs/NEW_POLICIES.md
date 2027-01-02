# New policies: training plan

Every new policy keeps the shared **61D observation / 14D action** layout (`OBS_SLOTS` in `nav/policies.py`)
and the 13D command block, so it drops into `Sim.switch_policy`, the catalog and the task planner without
runtime changes. Each one is an mjlab task derived from an upstream factory in
`upstream/microduck_rl/src/mjlab_microduck/tasks/`, modified the same way `microduck_velocity_hard_env_cfg.py` modifies its base.

**Update 2026-12-26:** items 1 to 8 were trained. They use a newer layout (65 observations, 15 actions). Results: [../training/FINAL_REPORT.md](../training/FINAL_REPORT.md). The text below is the original plan.

This document is the plan. A full run is about 10-12 h on the M3 Pro
(about 8k control steps/s on Warp CPU) or a few hours on the cluster. Train one at a time on the Mac.

## Priority order

| # | policy (lock key) | task id | base factory | why it matters for nav chaining |
|---|---|---|---|---|
| 1 | `kick_from_walk` | Mjlab-KickFromWalk-Flat-MicroDuck | ball_kick | removes the 0.1-3 s settle before every kick; the FSM can kick out of the run-in |
| 2 | `turn_fast` | Mjlab-TurnInPlace-Flat-MicroDuck | velocity (walk_backlash) | turning is the slowest planner primitive (velstand dead band, ±1.5 rad/s) |
| 3 | `carry_walk` | Mjlab-CarryWalk-Flat-MicroDuck | velocity | makes "pick, carry, drop" a real chain; ground_pick currently ends empty-mouthed |
| 4 | `pick_from_walk` | Mjlab-PickFromWalk-Flat-MicroDuck | ground_pick | same hand-off argument as #1 |
| 5 | `lie_down` | Mjlab-LieDown-Flat-MicroDuck | sitstand | rest / low-power pose, shelters from pushes |
| 6 | `deep_squat` | Mjlab-DeepSquat-Flat-MicroDuck | ground_pick (phase gesture) | duck under low obstacles, 5 cm below HOME vs body_pose's 2.5 cm |
| 7 | `bow_deep` | Mjlab-Bow-Flat-MicroDuck | ground_pick (phase gesture) | expressive, beyond the ±12° body_pose range |
| 8 | `dance_steps` | Mjlab-DanceSteps-Flat-MicroDuck | ground_pick + multistage waypoints | rhythmic stepping the heuristic `Dance` cannot do (feet leave the ground) |
| 9 | `roulade` (user) | Mjlab-Roulade-Flat-MicroDuck | existing | `runs/atlantis_final/roulade_flat_10749.onnx` exists but is **not in the lock**: register and measure |
| 10 | `velocity_rollers` | Mjlab-Velocity-Flat-MicroDuck-Rollers | existing | ONNX exists (`runs/atlantis_final/velocity_rollers.onnx`); needs a roller Sim model before nav can use it |

Also unregistered: `runs/atlantis_final/groundpick_flat_20000run.onnx`.

## 1. kick_from_walk: hand-off-state training (the general chaining recipe)

Today every learned skill is trained from a standing HOME reset, so the nav stack has to stop and settle
(`Sim.switch_policy`: tilt < 5°, |dq| < 0.25 rad/s for 0.1 s, timeout 3 s) before each hand-off.
The fix applies to every skill: **train each skill from the states the previous skill actually hands over.**

1. **Record a hand-off bank** (new `tools/record_handoff_states.py`): run `nav.sim` (training dynamics,
   `atlantis_walk` / `velstand`) through the FSM run-in and random twist commands. Every time the FSM
   *would* hand off, save the servo qpos/qvel, root lin/ang velocity, projected gravity and the last 2
   actions to `data/handoff_<from>_<to>.npz`. Use about 20k samples, 5 seeds × all run-in speeds.
2. **mjlab reset event `reset_from_handoff_bank`**: on reset, sample rows. Write joint state with
   `asset.write_joint_state_to_sim` and root velocity with `write_root_link_velocity_to_sim` (the same calls
   `mdp.reset_with_forward_velocity` uses). Seed the action-history buffer from the saved actions so the first obs is consistent.
   Mix 70 % bank and 30 % HOME, and anneal to 90/10.
3. **Task:** `make_microduck_ball_kick_env_cfg()`, plus the reset event above, plus ball placement relative to the
   *sampled* foot position (not HOME). Keep `ball_forward_velocity` and `ball_speed_overshoot`. Drop `pose_stand_legs`
   for the first 0.3 s of the episode (the robot starts mid-stride).
4. **Gate:** the kick contract sweep (`tools/kick_sweep.py`) run from the run-in instead of from standing.
   Success means at least the current contract's success rate with the settle removed.
   Then set `contracts.kick.*.policy_key = kick_from_walk`, and in `NavFSM.approach` use `force_switch` instead of `switch_policy`.

The same recipe produces `pick_from_walk` (#4) and a `sit_from_walk` variant of sitstand.

## 2. turn_fast

`make_microduck_velocity_env_cfg()` on the walk_backlash robot, with:
- `commands.twist.ranges`: lin_vel_x = lin_vel_y = (0, 0), ang_vel_z = (-2.5, 2.5), rel_standing_envs 0.1.
  Delete the `command_vel` curriculum so it doesn't widen the linear ranges back.
- `track_angular_velocity` weight ×2. Add a foot-slip penalty ×2 and a base xy-drift penalty
  (`-|v_xy|²`, weight -1.0) so the turn happens on the spot.
- **Gate:** a yaw-rate step response (`tools/measure_steering_response.py`) and turn drift under 2 cm per 90°.
  Then re-measure `primitives_turn_fast.json` and let the planner use it for in-place rotations (mixed-policy lattice).

## 3. carry_walk

The velocity cfg plus mouth payload during walking:
- Reuse `mdp.sample_mouth_payload` (10-40 g per episode). Add a new `apply_constant_mouth_payload` hook
  (the upstream `apply_mouth_payload_force` is phase-gated on the ground-pick phase command, which velocity doesn't have).
- Head command fixed to a carry pose (head_pitch -0.2) with `head_pose_tracking` kept, so the object stays level.
- Add a jaw/mouth-tip angular-velocity penalty (don't drop it) and keep all walking rewards.
- Chain: `approach(obj) → ground_pick → carry_walk (goto) → lower head (HeadPose) → back_up`.
  The catalog's `carry_walk` entry already has `pre: facts holding`.

## 4. pick_from_walk

Recipe 1 applied to `make_microduck_ground_pick_env_cfg()`. Start the phase at 0 (`randomize_phase=False`)
from bank states.

## 5. lie_down

Derived from `make_microduck_sitstand_env_cfg()`, which already has the posture-flag command, seated
stillness and sit pose matching:
- A second target posture "prone" (trunk on the floor, legs folded, head down) at flag = 1.
  `multistage_pose_target_match` waypoints go stand → sit → prone, and the reverse at flag 0.
- Use the allcollisions robot. Keep the head-impact penalty (upstream lesson: positive contact rewards create head-tripods).

## 6-8. Phase gestures: deep_squat, bow_deep, dance_steps

One factory, `make_phase_gesture_cfg(target_pose, period, waypoints=None)`:
- Start from `make_microduck_ground_pick_env_cfg()`. Delete `mouth_ground_proximity`, `mouth_perpendicular_to_ground`
  and `mouth_payload_force`.
- Add `phase_pose_track` and `phase_pose_track_l1` with `target_pose` (joint names to angles) and the
  descent / hold / rise split. Keep `return_upright`, `feet_grounded` and `feet_flat`.
- **deep_squat:** knees about +1.0 / -1.0, hip_pitch about ∓0.9, ankles compensating, trunk target z 0.065 (`height_target_gaussian`).
- **bow_deep:** hip_pitch forward 0.5, neck_pitch -0.8, head_pitch +0.4, trunk pitch about 25°.
- **dance_steps:** `multistage_pose_target_match` waypoints alternating left and right foot lifts. Drop `feet_grounded`
  and use `single_foot_grounded_reward` on alternating sensors.
- Runtime: `command_mode="phase"`, `period_s`, `end_phase` in the registry, exactly like `pick`. `PolicySkill` runs them unchanged.

## 9-10. Register the untracked policies

Add `roulade_user` (`runs/atlantis_final/roulade_flat_10749.onnx`, command_mode zero, duration_s 2.0) and
`pick_user_20k` to `REGISTRY`, then `python -m nav.policies --write`. Measure them with the same trials as
`tests/test_actions_sim.py::test_roulade` and the pick trial.

## Distillation (after 1-8)

Upstream `tasks/distill.py` can distill several expert policies into one student. Once the experts exist,
a student conditioned on a skill one-hot (squeezed into the unused `body_pose` x / y / yaw slots, which are
untracked in every policy) removes policy switching entirely. Every hand-off becomes a command change.
Gate: each skill's contract at 95 % or more of its expert's.

## Ruled out (see `catalog.py`)

Jumping, running, grasping (passive jaw) and steps above 4 cm. The XL330's ~0.6 N·m stall torque and
10 cm legs leave no margin. Pushing a box with the head needs object-relative observations, which breaks
the shared 61D layout. It would need its own runtime slot.
