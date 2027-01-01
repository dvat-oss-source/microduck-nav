# MicroDuck training environments: audit report

Date: 2026-12-21. Scope: the ten skills in `training/tasks.py` (SKILLS). No source file was edited. Training and optimization were not run.

Method: built each task with `training.tasks.build()` on the CPU (`DUCK_BANK=training/banks/walk.npz`, mjlab venv at `microduck_rl/.venv`), read every reward and termination term, then ran 8 environments for 50 zero-action steps and recorded the weighted reward terms (`env.reward_manager._step_reward`) and the termination counts (`env.termination_manager._term_dones`). Raw sign comes from the function source plus the observed raw output (weighted value divided by weight). Scripts and raw JSON are in `audit/` (`introspect.json`, `sim_audit.json`).

## Summary

No reward term has a sign that pays for a violation. Every negative weight sits on a non-negative cost, and every positive weight sits on a non-negative reward or on a self-negating penalty with a positive ramp. The findings below are about reward design and config. Severity: **defect** (behaves wrongly against the stated intent), **risk** (exploitable or fragile, unproven in training), **note** (informational).

| ID | Severity | Task(s) | Finding | Evidence | Proposed fix |
|---|---|---|---|---|---|
| F1 | defect | lie_down | A supine (on-back) lie scores above standing, and no termination stops the policy from lying on its back. Standing scores 1.677 at the hold phase, a supine lie 3.317, and a side lie at ground height 3.317. | `tasks.py:187-190` pops `fell_over` and `upright`; gesture numbers in the table below (phase 0.5) | Add a bad-orientation termination for lie_down that fires on supine and side lies and allows prone, or make the gesture upright term potential-based so a supine lie earns less than standing. |
| F2 | risk | deep_squat, bow_deep, dance_steps | With the robot rolled 90 deg about x, the gesture keeps 28-57 percent of its standing score when the root is near ground height (z=0.05, estimate). At z=0.115 (non-physical) bow_deep keeps 78 percent. The height and still terms pay without the alignment term. `fell_over` (70 deg) ends the episode, which limits exposure to the fall step. | `tasks.py:122-129` (height term line 124, still term line 128); gesture numbers below | Multiply the height and still terms of gesture by the same uprightness factor as the alignment term, so a side lie earns nothing from them. |
| F3 | risk | carry_walk | The payload wrench is applied from inside the reward function, so it is silently dropped if the `carry` weight is ever set to 0, and it acts one physics step late. | `tasks.py:39-50` (wrench write line 45), registered at `tasks.py:69-75`; `reward_manager.py:122-124` skips a zero-weight term | Apply the payload force from a per-step event term, not from a reward function. |
| F4 | risk | grasp_v2, grasp_v3 | `lifted` pays 15 per step whenever the object is pinched between head shell and jaw and lifted. Nothing requires the object to stay near the mouth tip, so pressing it up with the head also pays. | `objects.py:86-96` (pinch line 86, lifted line 87, bonus line 96); not exercised at zero action (raw max 0.13 and 0.37) | Require the object to stay within a fixed offset of `mouth_tip` in the pinch-and-lift term. |
| F5 | note | lie_down and other skills | The base `out_of_terrain_bounds` termination has `time_out=True` (truncation). It never fires here because every task uses plane terrain (0 counts in every task). | mjlab `tasks/velocity/mdp/terminations.py:32-44`; table below | None on plane terrain. Set `time_out=False` if rough or generator terrain is added. |
| F6 | note | turn_fast | The pivot target is a hard step with no slew. Consecutive resamples flip the sign of the commanded yaw rate in 47.8 percent of pairs (chance level). | Command statistics below; `tasks.py:58,62`; AGENTS.md "No jackpots" | Track a constant-rate slewed yaw target in `pivot` (optional, check in training first). |
| F7 | note | all | Reset order is as the task requires (confirmed from source). `Handoff.reset` sets the leg and neck action-rate caches from the restored `last` action, not the bank `previous`. This makes the first-step rate delta from those caches zero. `prev_action` is restored correctly. | Reset order below; `handoff.py:63-65`; `mdp.py` `reset_action_history` (body lines 368-400) | Set the leg and neck caches from `b["previous"]` in `Handoff.reset`. |
| F8 | note | turn_fast, carry_walk | `head_pose_bias` is self-negating (returns -mean\|EMA\| <= 0), with weight 0 at start. Its curriculum ramps 0 -> 1 -> 2 -> 3 (positive), so the sign is correct. Any future ramp must stay positive. | `mdp.py` `head_pose_bias_penalty` (return line 5914); `microduck_velocity_env_cfg.py:910-921` | None. Keep the ramp positive. |
| F9 | note | pick_from_walk, grasp_v2, grasp_v3 | `soft_landing` has weight -0.00001 and is effectively dead (observed weighted mean -5e-6 per step). | Reward table below | Remove the term, or raise its weight deliberately. |
| F10 | note | turn_fast | Turn-in-place works (91 percent of samples have abs(w) >= 1.0, against 92 percent expected). From the code, the effective standing share is about 1 percent (5 percent x 20 percent), not the configured 5 percent, because turn-in-place envs are un-marked as standing (inferred, not measured directly). | `mdp.py` `VelocityCommandCommandOnly._resample_command`; `velocity_command.py:136-138`; `tasks.py:61` | Note only: set `rel_standing_envs` to 0.25 if you want about 5 percent effective standing. |
| F11 | note | mouth_perpendicular_to_ground | Signed term in [-1, 1] with positive weight 2. The negative half pays a penalty. This is intended but worth a look. | `mdp.py` `mouth_perpendicular_phased` (line 3237) | None. |

Sign table result: no VIOLATION row in any task (see the flag column).

## Reward table (all ten tasks)

Function sign is from source. Raw output is the observed value at zero action over 8 envs x 50 steps. Weighted mean is the per-step mean of weight x raw output. "not exercised" means the observed raw output was 0 throughout (for example, contact terms with no contact at zero action), so only the static sign applies.

### turn_fast

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| track_linear_velocity | track_linear_velocity (mjlab) | 2 | >=0 | 0.2839 .. 1.0000 | 1.9468 | ok (reward) |
| track_angular_velocity | track_angular_velocity (mjlab) | 2 | >=0 | 3.43e-10 .. 0.0766 | 0.0339 | ok (reward) |
| upright | upright (mjlab) | 2 | >=0 | 0.0013 .. 0.9999 | 1.3945 | ok (reward) |
| pose | variable_posture (mjlab) | 1 | >=0 | 0.8902 .. 0.9987 | 0.9714 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 4.52e-7 .. 5.2329 | -0.0095 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 4.13e-15 .. 1.42e-4 | -9.37e-8 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -0.1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| air_time | feet_air_time (mjlab) | 3 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| foot_clearance | feet_clearance (mjlab) | -2 | >=0 | 1.33e-5 .. 0.0010 | -1.59e-4 | ok (cost, negative weight) |
| foot_swing_height | feet_swing_height (mjlab) | -0.25 | >=0 | 0.0000 .. 1.3254 | -0.0047 | ok (cost, negative weight) |
| foot_slip | feet_slip (mjlab) | -0.1 | >=0 | 0.0000 .. 0.0014 | -1.49e-6 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 5.73e-6 .. 0.5712 | 0.1781 | ok (reward) |
| head_pose_tracking | head_pose_tracking (microduck mdp) | 2 | >=0 | 0.9830 .. 0.9999 | 1.9865 | ok (reward) |
| body_pose_tracking | body_pose_tracking_6d (microduck mdp) | 0 | >=0 | - | 0.0000 | inactive (weight 0) |
| head_pose_bias | head_pose_bias_penalty (microduck mdp) | 0 | <=0 | - | 0.0000 | inactive at audit (weight 0); self-negating, must be positive when ramped |
| pivot | pivot (nav tasks.py) | 4 | >=0 | 6.30e-18 .. 0.0092 | 0.0038 | ok (reward) |

### kick_from_walk

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 2 | >=0 | 5.28e-9 .. 0.9978 | 0.7528 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.2 | >=0 | 3.13e-4 .. 98.1742 | -1.4510 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 8.39e-9 .. 0.0024 | -3.53e-6 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -0.1 | >=0 | 0.0000 .. 1.6292 | -0.0032 | ok (cost, negative weight) |
| ball_forward_velocity | ball_forward_velocity (microduck mdp) | 15 | >=0 | 0.0000 .. 0.2782 | 0.3499 | ok (reward) |
| ball_speed_overshoot | ball_speed_overshoot_penalty (microduck mdp) | -30 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| support_foot_grounded | single_foot_grounded_reward (microduck mdp) | 2 | >=0 | 0.0000 .. 1.0000 | 1.6500 | ok (reward) |
| pose_stand_legs | recover_after_kick (nav tasks.py) | 2 | >=0 | 0.0000 .. 0.9960 | 0.9214 | ok (reward) |
| pose_stand_neck | pose_target_match (microduck mdp) | 1 | >=0 | 0.2207 .. 0.9992 | 0.9470 | ok (reward) |
| height_stand | height_target_gaussian (microduck mdp) | 1 | >=0 | 0.0859 .. 1.0000 | 0.9459 | ok (reward) |
| leg_joint_vel_l2 | leg_joint_vel_l2 (microduck mdp) | -0.01 | >=0 | 3.30e-6 .. 30.2920 | -0.0256 | ok (cost, negative weight) |
| neck_joint_vel_l2 | neck_joint_vel_l2 (microduck mdp) | -0.02 | >=0 | 3.83e-8 .. 50.3003 | -0.0427 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 4.42e-6 .. 0.9997 | 0.2525 | ok (reward) |

### carry_walk

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| track_linear_velocity | track_linear_velocity (mjlab) | 2 | >=0 | 2.93e-6 .. 0.9966 | 0.8568 | ok (reward) |
| track_angular_velocity | track_angular_velocity (mjlab) | 2 | >=0 | 0.0000 .. 0.8176 | 0.4431 | ok (reward) |
| upright | upright (mjlab) | 2 | >=0 | 5.14e-9 .. 1.0000 | 1.0099 | ok (reward) |
| pose | variable_posture (mjlab) | 1 | >=0 | 0.8715 .. 0.9987 | 0.9561 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 0.0103 .. 52.7681 | -0.1838 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 2.64e-14 .. 0.0015 | -2.04e-6 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -0.1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| air_time | feet_air_time (mjlab) | 3 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| foot_clearance | feet_clearance (mjlab) | -2 | >=0 | 2.06e-5 .. 0.0022 | -4.26e-4 | ok (cost, negative weight) |
| foot_swing_height | feet_swing_height (mjlab) | -0.25 | >=0 | 0.0000 .. 2.0000 | -0.0150 | ok (cost, negative weight) |
| foot_slip | feet_slip (mjlab) | -0.1 | >=0 | 0.0000 .. 0.1413 | -2.38e-4 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 0.3438 .. 0.3575 | 0.3511 | ok (reward) |
| head_pose_tracking | head_pose_tracking (microduck mdp) | 2 | >=0 | 0.9157 .. 0.9717 | 1.8842 | ok (reward) |
| body_pose_tracking | body_pose_tracking_6d (microduck mdp) | 0 | >=0 | - | 0.0000 | inactive (weight 0) |
| head_pose_bias | head_pose_bias_penalty (microduck mdp) | 0 | <=0 | - | 0.0000 | inactive at audit (weight 0); self-negating, must be positive when ramped |
| carry | carry (nav tasks.py) | -0.04 | >=0 | 6.63e-4 .. 46.0429 | -0.1504 | ok (cost, negative weight) |

### pick_from_walk

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.0092 .. 0.9999 | 0.1393 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 0.0195 .. 46.8546 | -0.1938 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 1.21e-15 .. 0.0013 | -2.06e-6 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 1.8903 | -0.0368 | ok (cost, negative weight) |
| soft_landing | soft_landing (mjlab) | -0.00001 | >=0 | 0.0000 .. 30.6355 | -7.63e-6 | ok (cost, negative weight) |
| mouth_ground_proximity | mouth_ground_proximity_phased (microduck mdp) | 3 | >=0 | 0.0000 .. 0.4534 | 0.0707 | ok (reward) |
| mouth_perpendicular_to_ground | mouth_perpendicular_phased (microduck mdp) | 2 | mixed/signed | -0.0026 .. 0.4797 | 0.1936 | signed term: review range |
| ground_pick_return_pose_legs | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| ground_pick_return_pose_neck | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| return_upright | ground_pick_return_upright_phased (microduck mdp) | 4 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| neck_vel_descent | neck_vel_descent_penalty (microduck mdp) | -0.1 | >=0 | 5.40e-9 .. 1.3598 | -0.0060 | ok (cost, negative weight) |
| mouth_payload_force | apply_mouth_payload_force (microduck mdp) | 0 | 0 (hook) | - | 0.0000 | inactive (hook, weight 0) |
| feet_grounded | feet_grounded_reward (microduck mdp) | 3 | >=0 | 0.0000 .. 1.0000 | 2.9063 | ok (reward) |
| feet_flat | feet_flat_penalty (microduck mdp) | -2 | >=0 | 3.95e-5 .. 1.4812 | -0.1968 | ok (cost, negative weight) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0733 | -4.90e-4 | ok (cost, negative weight) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0040 .. 0.2870 | -1.46e-4 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 2.20e-5 .. 0.9989 | 0.3486 | ok (reward) |

### lie_down

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 7.62e-4 .. 15.8229 | -0.0250 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 1.63e-15 .. 4.08e-4 | -2.61e-7 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0035 .. 0.2124 | -7.23e-5 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 1.32e-5 .. 0.9990 | 0.3728 | ok (reward) |
| gesture | gesture (nav tasks.py) | 1 | mixed (has a negative sub-term) | 5.1530 .. 14.9822 | 12.3714 | ok in rollouts (positive weight); negative sub-term reviewed |

### deep_squat

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.0085 .. 1.0000 | 0.1739 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 0.0023 .. 46.7949 | -0.0332 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 5.11e-15 .. 0.0013 | -3.58e-7 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| feet_grounded | feet_grounded_reward (microduck mdp) | 3 | >=0 | 0.0000 .. 1.0000 | 2.8875 | ok (reward) |
| feet_flat | feet_flat_penalty (microduck mdp) | -2 | >=0 | 4.26e-5 .. 1.3408 | -0.0272 | ok (cost, negative weight) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0031 .. 0.2110 | -6.38e-5 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 6.19e-6 .. 1.0000 | 0.2159 | ok (reward) |
| gesture | gesture (nav tasks.py) | 1 | mixed (has a negative sub-term) | 3.3310 .. 14.9622 | 10.8848 | ok in rollouts (positive weight); negative sub-term reviewed |

### bow_deep

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.0184 .. 1.0000 | 0.1694 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 2.22e-9 .. 30.7514 | -0.0295 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 2.12e-14 .. 8.32e-4 | -3.03e-7 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| feet_grounded | feet_grounded_reward (microduck mdp) | 3 | >=0 | 0.0000 .. 1.0000 | 2.8837 | ok (reward) |
| feet_flat | feet_flat_penalty (microduck mdp) | -2 | >=0 | 3.53e-5 .. 0.8832 | -0.0241 | ok (cost, negative weight) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0034 .. 0.2330 | -8.30e-5 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 1.42e-4 .. 0.9952 | 0.2360 | ok (reward) |
| gesture | gesture (nav tasks.py) | 1 | mixed (has a negative sub-term) | 3.4217 .. 14.9319 | 13.8924 | ok in rollouts (positive weight); negative sub-term reviewed |

### dance_steps

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.1380 .. 1.0000 | 0.1846 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 1.99e-5 .. 8.3014 | -0.0078 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 8.15e-15 .. 2.30e-4 | -7.22e-8 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0031 .. 0.2209 | -5.32e-5 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| mouth_tracking | mouth_tracking (microduck mdp) | 1 | >=0 | 9.72e-5 .. 0.9752 | 0.3525 | ok (reward) |
| gesture | gesture (nav tasks.py) | 1 | mixed (has a negative sub-term) | 7.1462 .. 17.9353 | 15.9738 | ok in rollouts (positive weight); negative sub-term reviewed |

### grasp_v2

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.0147 .. 1.0000 | 0.1776 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 0.0017 .. 35.9138 | -0.0254 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 4.60e-15 .. 9.46e-4 | -2.63e-7 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| soft_landing | soft_landing (mjlab) | -0.00001 | >=0 | 0.0000 .. 32.1111 | -5.40e-6 | ok (cost, negative weight) |
| ground_pick_return_pose_legs | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| ground_pick_return_pose_neck | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| return_upright | ground_pick_return_upright_phased (microduck mdp) | 4 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| neck_vel_descent | neck_vel_descent_penalty (microduck mdp) | -0.1 | >=0 | 2.87e-8 .. 0.9167 | -0.0019 | ok (cost, negative weight) |
| feet_grounded | feet_grounded_reward (microduck mdp) | 3 | >=0 | 0.0000 .. 1.0000 | 2.9175 | ok (reward) |
| feet_flat | feet_flat_penalty (microduck mdp) | -2 | >=0 | 2.25e-5 .. 1.0488 | -0.0215 | ok (cost, negative weight) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0031 .. 0.2181 | -5.73e-5 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| grasp | grasp (nav objects.py) | 1 | mixed (has a negative sub-term) | 0.0015 .. 0.1332 | 0.0027 | ok in rollouts (positive weight); negative sub-term reviewed |

### grasp_v3

| Term | Function | Weight | Function sign (source) | Raw output min..max (zero action) | Weighted mean per step | Flag |
|---|---|---|---|---|---|---|
| upright | upright (mjlab) | 0.2 | >=0 | 0.0091 .. 1.0000 | 0.1496 | ok (reward) |
| body_ang_vel | body_angular_velocity_penalty (mjlab) | -0.05 | >=0 | 0.0078 .. 43.0533 | -0.1032 | ok (cost, negative weight) |
| angular_momentum | angular_momentum_penalty (mjlab) | -0.02 | >=0 | 6.94e-15 .. 0.0012 | -1.10e-6 | ok (cost, negative weight) |
| dof_pos_limits | joint_pos_limits (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| action_rate_l2 | action_rate_l2 (mjlab) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| soft_landing | soft_landing (mjlab) | -0.00001 | >=0 | 0.0000 .. 35.3738 | -5.91e-6 | ok (cost, negative weight) |
| ground_pick_return_pose_legs | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| ground_pick_return_pose_neck | ground_pick_return_pose_phased (microduck mdp) | 6 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| return_upright | ground_pick_return_upright_phased (microduck mdp) | 4 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| neck_vel_descent | neck_vel_descent_penalty (microduck mdp) | -0.1 | >=0 | 7.33e-9 .. 0.8981 | -0.0032 | ok (cost, negative weight) |
| feet_grounded | feet_grounded_reward (microduck mdp) | 3 | >=0 | 0.0000 .. 1.0000 | 2.8725 | ok (reward) |
| feet_flat | feet_flat_penalty (microduck mdp) | -2 | >=0 | 2.80e-5 .. 1.3667 | -0.0945 | ok (cost, negative weight) |
| neck_action_rate_l2 | neck_action_rate_l2 (microduck mdp) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| joint_torques_l2 | joint_torques_l2 (microduck mdp) | -0.005 | >=0 | 0.0038 .. 0.2043 | -1.14e-4 | ok (cost, negative weight) |
| self_collisions | self_collision_cost (mjlab) | -1 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| head_impact_penalty | body_impact_cost (microduck mdp) | -2 | >=0 | 0.0000 .. 0.0000 | 0.0000 | not exercised at zero action (static sign only) |
| grasp | grasp (nav objects.py) | 1 | mixed (has a negative sub-term) | 0.0015 .. 0.3715 | 0.0096 | ok in rollouts (positive weight); negative sub-term reviewed |

## Termination table

Counts are summed over 8 envs x 50 zero-action steps. `time_out` terms are truncations. Other terms are failures.

| Task | Term | Function | time_out | Count (zero action) | Assessment |
|---|---|---|---|---|---|
| turn_fast | time_out | time_out | true | 0 | episode end (truncation), correct |
| turn_fast | fell_over | bad_orientation | false | 0 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| turn_fast | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| turn_fast | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| kick_from_walk | time_out | time_out | true | 0 | episode end (truncation), correct |
| kick_from_walk | fell_over | bad_orientation | false | 10 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| kick_from_walk | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| kick_from_walk | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| carry_walk | time_out | time_out | true | 0 | episode end (truncation), correct |
| carry_walk | fell_over | bad_orientation | false | 6 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| carry_walk | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| carry_walk | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| pick_from_walk | time_out | time_out | true | 0 | episode end (truncation), correct |
| pick_from_walk | fell_over | bad_orientation | false | 6 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| pick_from_walk | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| pick_from_walk | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| lie_down | time_out | time_out | true | 0 | episode end (truncation), correct |
| lie_down | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| lie_down | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| deep_squat | time_out | time_out | true | 0 | episode end (truncation), correct |
| deep_squat | fell_over | bad_orientation | false | 1 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| deep_squat | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| deep_squat | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| bow_deep | time_out | time_out | true | 0 | episode end (truncation), correct |
| bow_deep | fell_over | bad_orientation | false | 0 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| bow_deep | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| bow_deep | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| dance_steps | time_out | time_out | true | 0 | episode end (truncation), correct |
| dance_steps | fell_over | bad_orientation | false | 0 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| dance_steps | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| dance_steps | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| grasp_v2 | time_out | time_out | true | 0 | episode end (truncation), correct |
| grasp_v2 | fell_over | bad_orientation | false | 0 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| grasp_v2 | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| grasp_v2 | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |
| grasp_v3 | time_out | time_out | true | 0 | episode end (truncation), correct |
| grasp_v3 | fell_over | bad_orientation | false | 3 | failure (bad_orientation, 70 deg limit: mjlab velocity_env_cfg.py:379-381) |
| grasp_v3 | out_of_terrain_bounds | out_of_terrain_bounds | true | 0 | time_out=True: truncation by design (mjlab terminations.py:37); inert on plane terrain |
| grasp_v3 | nan_state | robot_state_is_nan | false | 0 | failure (NaN state) |

## Reset order (Handoff)

Source (mjlab 1.x, `envs/manager_based_rl_env.py` `_reset_idx`, lines 545-578):

1. `sim.reset`, `scene.reset`, then `event_manager.apply(mode="reset")`. This runs `Handoff.__call__` (writes root, velocity and joints; stores `pending`, `handoff.py:39-52`) and the `reset_ball` term (ball pose, `objects.py` / event config). The event dict order puts `handoff` first (`tasks.py:156-159`).
2. `observation_manager.reset`, then `action_manager.reset` (line 560, zeroes `action` and `prev_action`, `managers/action_manager.py:140-146`).
3. `reward`, `metrics`, `curriculum`, `command` resets.
4. `event_manager.reset` (line 575). This calls `reset` on every class-based term (`managers/event_manager.py:216-219`), which is `Handoff.reset`.
5. `termination_manager.reset` (line 578).

Result: `Handoff.reset` runs after `ActionManager.reset` and after the ball reset, as the task requires. It restores `action` and `prev_action` (`handoff.py:63-64`) and overwrites the ball pose for handed-off envs (`handoff.py:66-77`). The handoff path ran during the zero-action rollouts for kick_from_walk and pick_from_walk. I did not check numerically that the restored state matches the bank row.

## Command sampling (turn_fast)

Sampled 2000 twist commands with `_resample_command` over 8 envs (250 calls), range ang_vel_z in (-2.5, 2.5).

- Range: min -2.4986, max 2.4999, mean 0.0038.
- Fraction with abs(w) < 0.05: 0.40 percent. With abs(w) < 0.1: 0.85 percent.
- Fraction with abs(w) >= 1.0: 91.1 percent (80 percent turn-in-place plus uniform remainder, expected about 92 percent).
- Sign reversals between consecutive resamples: 953 of 1992 pairs (47.8 percent). Reversals with both |w| >= 0.05: 946 (47.5 percent). This is chance level for i.i.d. sampling.
- Standing envs are zeroed per step in `_update_command`, not in `_resample_command`. The 2000-sample figure therefore excludes the standing zeroing. See F10 for the effective share.

## Action ranges

All ten tasks use the same joint-position action: scale 1.0, `use_default_offset=True`, no clip. Scale is set in `microduck_velocity_env_cfg.py:275-276` (turn_fast, carry_walk), `microduck_ground_pick_env_cfg.py:164-165` (pick_from_walk, lie_down, deep_squat, bow_deep, dance_steps, grasp_v2, grasp_v3), and `microduck_ball_kick_env_cfg.py:235-236` (kick_from_walk). The wide ctrlrange is intentional (AGENTS.md).

## Gesture check (lie_down, deep_squat, bow_deep, dance_steps)

Method: after `reset`, write the root pose and the default joint pose for each of 8 envs, call `env.sim.forward()`, then evaluate the `gesture` reward function directly with the phase fixed at 0.5 (the hold phase, blend = 1). The standing reference is the upright root at z=0.115. The ground-height cases use z=0.05, which is an estimate, not a measured value. The z=0.115 side-lie cases are not physical and are shown only as an upper bound.
| Task | State | Description | Gesture reward (phase 0.5) |
|---|---|---|---|
| lie_down | standing_z0.115 | upright, z=0.115 (standing reference) | 1.677 |
| lie_down | roll+90x_z0.115 | roll 90 deg about x, root at standing height (non-physical) | 1.676 |
| lie_down | roll+90x_z0.05 | roll 90 deg about x, root near ground (z=0.05, estimate) | 3.317 |
| lie_down | pitch+90y_z0.05 | pitch +90 deg about y (nose-down, prone target orientation) | 8.895 |
| lie_down | pitch-90y_z0.05 | pitch -90 deg about y (supine) | 3.317 |
| deep_squat | standing_z0.115 | upright, z=0.115 (standing reference) | 8.223 |
| deep_squat | roll+90x_z0.115 | roll 90 deg about x, z=0.115 (non-physical) | 2.223 |
| deep_squat | roll+90x_z0.05 | roll 90 deg about x, z=0.05 (estimate) | 4.718 |
| deep_squat | pitch+90y_z0.05 | pitch +90 deg about y, z=0.05 | 4.718 |
| bow_deep | standing_z0.115 | upright, z=0.115 (standing reference) | 10.741 |
| bow_deep | roll+90x_z0.115 | roll 90 deg about x, z=0.115 (non-physical) | 8.387 |
| bow_deep | roll+90x_z0.05 | roll 90 deg about x, z=0.05 (estimate) | 3.387 |
| bow_deep | pitch+90y_z0.05 | pitch +90 deg about y, z=0.05 | 3.406 |
| dance_steps | standing_z0.115 | upright, z=0.115 (standing reference) | 17.902 |
| dance_steps | roll+90x_z0.115 | roll 90 deg about x, z=0.115 (non-physical) | 9.000 |
| dance_steps | roll+90x_z0.05 | roll 90 deg about x, z=0.05 (estimate) | 5.008 |
| dance_steps | pitch+90y_z0.05 | pitch +90 deg about y, z=0.05 | 4.000 |

Notes:
- lie_down: the standing pose scores 1.677 and a side roll at standing height 1.676, so the standing and side states are indistinguishable. A supine lie (pitch -90 deg) scores 3.317, about twice standing. The prone target orientation (pitch +90 deg, nose-down) scores 8.895. That is the orientation the task asks for, but nothing requires it to be reached by controlled motion. This is F1.
- deep_squat, bow_deep, dance_steps: a 90 deg side roll at ground height keeps 57, 32 and 28 percent of the standing score. This is F2.
- Zero-action gesture means in the reward table (for example lie_down 12.37) are dominated by the early phase, where blend is about 0 and the standing pose is rewarded. They are not evidence of flopping. The hold-phase numbers above are the relevant comparison.

## Items not completed and caveats

- Zero-action rollouts exercise only some terms. `dof_pos_limits`, `self_collisions`, `action_rate_l2`, `air_time`, the ground-pick return terms, and the contact terms are 0 throughout, so their sign is from source only. No random-action or trained rollouts were run.
- Gesture checks are single states after `sim.forward()`, not rollouts. The belly contact sensor value in the prone case was not checked numerically, so the +4 contact bonus is not confirmed in the 8.895 figure.
- The ground height z=0.05 is an estimate, not measured. Phase was fixed at 0.5 (hold). Other phases were not evaluated.
- All checks used plane terrain. Rough or generator terrain was not tested, so F5 is unverified beyond source.
- wandb `Episode_Reward` checks (the AGENTS.md infallible check) were not run. No training was run.
- The handoff bank row was not compared to the post-reset state numerically (see Reset order).
