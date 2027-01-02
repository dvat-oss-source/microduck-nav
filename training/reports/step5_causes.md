# Step 5: causes of the policy failures

Status: all sections are complete (READY).
No training was done for this report. All runs use seeds 1000-1009 x 16 (160 trials). No limit was changed.
The replays use the evaluator's own rollout, cover all 160 trials of each policy, and give the step2 results exactly (52, 15, 135, 44, 159 passes).
Time for one training iteration below is from turn_fast (2.45 s at 4096 environments). Other tasks are not measured.

## Read this first: the evaluator does not use the training push schedule

`training/evaluate.py` builds each task with `play=True`. In the upstream configs, play mode pushes the robot more often than training does.

| task family | push interval in training | in the evaluator | push size (x and y) |
|---|---|---|---|
| turn_fast (velocity) | 3-6 s | 0.5-1.0 s | +-0.3 m/s |
| ground-pick family (pick, bow, dance, squat, lie) | 3-6 s | 2-4 s | +-0.15 m/s |
| kick_from_walk | 3-6 s | 0.5-1.0 s, but the size is 0 | 0 (the push curriculum is at step 0 in the evaluator) |

So turn_fast is tested with about 5 times more pushes than it was trained with, and kick_from_walk is tested with no pushes.
pass_marks.md does not give a push schedule. The evaluator stays as it is (user decision, reported by the coordinator). So the corrections train for the pushes of the evaluator where this is necessary.

| task | evaluator as it is | training push interval | no push |
|---|---|---|---|
| turn_fast | 52/160, 12 falls | 142/160, 0 falls | 150/160 |
| bow_deep | 135/160 | 151/160, 1 fall | 158/160 |
| dance_steps | 44/160 | 46/160 | 54/160 |
| pick_from_walk | 15/160 | 11/160 | 18/160 |
| kick_from_walk | 159/160 (size 0) | 156/160 (+-0.3) | 159/160 |

## Order for training

All five training corrections are ready. Each change is inside the branch of its own task in `training/tasks.py`, so all can be added at once.

1. turn_fast: 1000 iterations (about 41 min). Both changes are already in `tasks.py` (added by another agent).
2. dance_steps: 500 iterations. Not yet in `tasks.py`.
3. bow_deep: second correction, 500 iterations from c12. Not yet in `tasks.py`. The first correction is in `tasks.py` and stays.
4. pick_from_walk: 1000 iterations. Not yet in `tasks.py`.
5. lie_down: 1000 iterations from c08. Last, because it is the least certain (see section 4).

kick_from_walk needs no training.

## Corrections without training

- kick_from_walk: no correction is necessary.
- pick_from_walk: a trim of the gravity input removes most tilt failures (15 to 50 of 160, 79 with an ankle offset), but not the drift. It does not meet the limits.
- turn_fast: a yaw command trim was tested and does not help.
- bow_deep, dance_steps, lie_down: none found.
- No policy that fails now can meet its limits without training.

## 1. bow_deep - READY (second and last correction)

Results on the same seeds (1000-1009): c12 135/160. pc_r3 (first correction, 500 iterations) 110/160, which is worse.

| | c12 evaluator | pc_r3 evaluator | c12 no push | pc_r3 no push |
|---|---|---|---|---|
| passes | 135 | 110 | 158 | 158 |
| both feet contact fails | 20 | 47 | 0 | 0 |
| roll fails | 5 | 15 | 0 | 0 |
| frames with a lifted foot per trial, after the first 0.2 s | 1.69 | 4.07 | 0.04 | 0.29 |
| pushes that lift a foot within 0.6 s | 15% | 22% | - | - |
| lift episodes in which the foot lands > 20 mm away (recovery step) | 37% | 53% | - | - |
| hold pitch p5 / median / p95, deg | 22.6 / 23.7 / 24.9 | 23.3 / 24.5 / 26.2 | 22.6 / 23.6 / 24.5 | 23.4 / 24.4 / 25.4 |

The pushes are the same in both runs (same frames).

When the feet lose contact:
- 85% (c12) and 59% (pc_r3) of the lost frames start within 0.5 s after a push.
- c12: mostly in the return (181 of 270 lost frames), then the hold (55).
- pc_r3: return 346, hold 240. The lifts in the hold are 4 times more frequent.
- The spawn drop takes 1.66 frames of the 8 that the limit allows. This is the same in both.
- pc_r3 makes a recovery step: the median landing offset is 23 mm (c12: 13 mm). No trial falls in either run, so these steps are not necessary to stay up at this push size.

Main cause: reward. A lifted foot costs almost nothing.
- `feet_grounded` (weight 3.0) adds the contact **counts** of both feet and clamps the sum at 2. `found` is a match count of 0 to 4 per foot (the comment in `gesture()` says the same). One foot flat on the floor gives the full value.
- Measured: with one foot in the air the term pays 2.98 (c12) and 2.88 (pc_r3) of 3.0. In 99% and 92% of these frames it pays exactly 3.0.
- The other terms in these frames: gesture -3.5 to -3.9, action_rate -1.2 to -1.4, feet_flat -0.08 to -0.09 per second. None of them is a price for the lift itself.
- The first correction trained with more frequent pushes while a step was free for this term. The policy learned to step more.

The pitch target of the first correction did its job without pushes (0 pitch fails, c12 had 2). With pushes, 5 pc_r3 trials are above 28 deg, and 5 c12 trials are below 22 deg.

Correction (one): price the lifted foot. Add the function next to `carry` in `training/tasks.py`:

```python
def both_feet_grounded(env, sensor_name):
    """1 only when each foot touches the floor. `found` is a match count (0 to 4) per foot."""
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, 2)
    return (found > 0).all(1).float()
```

and in `build()`, in the existing `if skill == "bow_deep":` block:

```python
        cfg.rewards["feet_grounded"].func = both_feet_grounded
```

Keep the push interval (2-4 s) and the pitch target (0.454) as they are in `tasks.py` now.

Sign and size, measured by adding the function to a replay of pc_r3 (no training): with one foot in the air it gives 0.0 (the old term 2.88), with both feet on the floor 3.0. A lifted foot then costs 3.0 per second, about as much as the gesture term loses in the same frames.

- Resume from: **c12**, `training/runs/colab-c12/bow_deep/logs/rsl_rl/bow_deep/2026-12-22_17-26-12_ground_pick/model_2997.pt`. Not from pc_r3: it has learned to step (2.4 times more lifted frames, 3 times more roll fails).
- Iterations: 500 more.
- Why a resume is possible: observation, action and network are the same. One reward function changes.
- Not verified: the effect needs the training run. The price of a lift is higher, but the policy could also answer a push with a different motion.
- The same free lift exists in every task that keeps `feet_grounded` (deep_squat, pick_from_walk). Do not change it there: deep_squat passes, and a free step can help the pick to brake.

## 2. turn_fast c11 - READY

Result: 52/160, 12 falls. Drift mean 1.5-2.8 cm per 90 deg (limit 2.0).

Main cause: measurement condition (the push schedule). The pushes of the evaluator cause the falls and most of the drift.

Evidence:
- 52/160 (evaluator), 142/160 (training interval), 150/160 (no push), 157/160 (no push, no randomization, no noise).
- The mean trial drift falls from 2.2 cm (median) to 1.08 cm (training interval) and 0.94 cm (no push).
- All 12 falls come 0.1-0.7 s after a push. The evaluator gives 26 pushes in a 20 s trial.

Second cause, for the failures that stay: reward. `net_yaw_progress` clamps the turn ratio at 1.0, so a turn that is too fast costs nothing in this term.

Evidence: with the training interval, 18 trials fail: net yaw ratio 10, drift 7, reversal ratio 1. With no push, all 10 failures are a +1.57 rad/s ratio of 1.10-1.12 (limit 1.10). The +1.57 mean is 1.05 and the -1.57 mean is 0.98.

Correction 1 (necessary with both push schedules), in `class net_yaw_progress`:

```python
    def __call__(self, env):
        self._update(env)
        ratio = self.signed_f / self.cmd_abs.clamp_min(1e-6)
        progress = (1 - (ratio - 1).abs()).clamp(-1.0, 1.0)
        return torch.where(self.cmd_abs < TURN_STILL, torch.zeros_like(progress), progress)
```

Below a ratio of 1.0 this is the same value as before. Above 1.0 it falls again (ratio 1.10 pays 0.90).

Correction 2 (necessary, because the evaluator keeps its pushes), in `velocity()`, in the `turn_fast` branch:

```python
        cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
```

Risk: it is not known that 152/160 is possible with this push schedule. In the training-interval run, a segment with a push has a mean drift of 1.94 cm and a segment without one has 1.02 cm.

- Resume from: `training/runs/c11-turn-r2-dance-r1/v1/out/turn_fast/logs/rsl_rl/turn_fast/2026-12-22_06-15-48_velocity/model_2997.pt`
- Iterations: 1000 (about 41 min).
- Why a resume is possible: observation, action and network are the same. One reward changes above ratio 1.0, and one push timer.
- Run `python -m training.test_turn_reward` after the change.
- Without training: a trim of the yaw command (x0.96) was tested and does not help (140/160 with the training interval, 31/160 with the evaluator pushes: it moves failures to the reversal segment).

Can the policy correct a drift? It has no position input and no memory, so it cannot go back to a start point.
It can measure velocity: a regression from one observation frame gives the body velocity with R2 0.91 (lateral) and 0.58 (forward); 5 frames give almost no more.
So it can stop a drift that a push starts, but it cannot undo the displacement that already happened.

## 3. kick_from_walk c03 - READY (no correction)

Question: deliberate kick, or contact by the walking foot? It is a deliberate kick.

| same start states, same ball, no push | c03 kick | walker, zero command | walker, bank command | hold default pose |
|---|---|---|---|---|
| ball moved (> 0.2 m/s) | 159 | 48 | 122 | 8 |
| ball peak speed, median m/s | 1.00 | 0.42 | 0.38 | 0.26 |
| ball displacement, median m | 1.59 | 0.56 | 0.58 | 0.07 |
| right foot top speed in 0.3 s, median m/s | 1.01 | 0.20 | 0.32 | 0.08 |
| right foot top height, median cm | 4.1 | 0.8 | 1.0 | 0.7 |
| right foot forward of trunk, median cm | 5.5 | 0.0 | 0.3 | -0.6 |
| first ball contact, median s | 0.12 | 0.16 | 0.26 | 0.48 (mostly not a foot) |

- The kick policy moves the ball from every gait phase: 58/58 starts with the right foot in the air, 101/102 with it on the floor.
- It is early (0.12 s) because the ball is 9 cm in front of the right foot (about 2 cm from the toe) at the hand-off.
- The bank has no command. The bank command here is the body velocity of the bank state, cut to the capture ranges.
- Measurement note: the walker at the bank command meets all per-trial limits in 115/160 trials. The per-trial limits (0.30 m, 30 deg) do not separate a kick from a walking contact. The mean ball speed limit (0.6 m/s) does (0.38 m/s).
- Measurement note: the pass of 159/160 is with no push. With +-0.3 m/s pushes every 3-6 s it is 156/160 with 0 lost (still a pass). With pushes every 0.5-1.0 s it is 138/160 (20 trials do not stand at the end).

## 4. lie_down c12 and c08 - READY (uncertain: standing up and the reset drop)

Result: c12 0/160, 63 lost. c08 0/160, 34 lost. Supported prone time is 0 s in every trial.

**Correction to the first version of this section.** It said that no motion can meet the limit. That is wrong: the search covered only symmetric poses and small roll. A pose with 37 deg of roll meets the support criteria.

What the policies do in the prone window:

| | c12 | c08 |
|---|---|---|
| trunk pitch, median | 55 deg | 78 deg |
| trunk height, median | 5.3 cm | 5.6 cm |
| belly contact | never | never |
| head or neck base contact | never | never |
| lost (side lie / other) | 61 / 2 | 31 / 3 |

Main cause: reward. The target pose in `gesture()` is symmetric (pitch 83 deg, both legs folded), and no symmetric pose can meet the limit. The support bonus is therefore never paid.

Other failure types:

| failure | c12 | c08 | cause |
|---|---|---|---|
| side lie (lost) | 61 | 31 | controller: the policy rolls over in the prone window (median phase 0.57 and 0.67), where it has no support |
| not standing at the cycle ends | 153 | 57 | lost trials, and for c12 a forward lean: of 97 trials not lost, 90 fail, median pitch 6.6 deg (limit 5). c08: 23 of 126 fail |
| descent speed > 0.10 m/s | 37 | 43 | **measurement**: 33 (c12) and 34 (c08) of them exceed the limit in the first 0.3 s alone |

**Measurement error in descent speed.** `lie_trial` takes the fastest 0.1 s of the whole trial. This includes the drop at the reset: the trunk starts at 11.8-12.7 cm and settles at 11.6 cm. About 21% of the trials fail from this drop, and only 8 failures of 160 are allowed. After 0.5 s, only 4 (c12) and 12 (c08) trials are too fast. A policy can change the drop only a little (with its legs, in 0.04 s). The limit and the evaluator are not changed here, so lie_down is unlikely to reach 152/160 even with a good policy. The user should decide if the reset drop counts.

Why (geometry):
- "Belly contact" reads only body `trunk_base`. "Head contact" reads the subtree of `cable_guide`, which includes the neck base servo.
- The neck base reaches 2.0 mm further forward than the front of the trunk. With no roll, the trunk cannot touch the floor first, at any pitch from 75 to 100 deg. Under load the contacts sink only 0.2-0.3 mm.
- With roll, the trunk can touch first. In 1536 random joint poses started rolled and past 85 deg, 6 rest with belly contact, no head contact and pitch >= 65 deg. All have 30-42 deg of roll (the side-lie termination is at 44 deg).

Test of the best of these poses (no training, randomization and noise on, no push):
- Held from a prone start: 13 of 16 meet 5 s of support with <= 1% head contact.
- Reached from standing by moving the joints along the gesture timing, with no feedback: 7 of 16. The longest support is 7.0 s (median). A trained policy has feedback.
- It rests at pitch 103 deg, roll -37 deg, trunk height 4.4 cm.
- **Standing up again is not shown.** None of the open-loop motions stood again at 12 s. A policy must learn the return, or lie_down fails on "standing at cycle ends".

For the user: this pose is a rest on one side of the front of the trunk, not a flat prone pose. It meets the words of the limit. If that is not the wanted motion, the only other way is to count the neck base as trunk, which changes the definition. The evaluator and the limits are not changed here.

Correction (`training/tasks.py`, three edits).

Before `def bad_lie`:

```python
# A rest on the side of the trunk front: the only pose found that reaches the floor with the trunk
# and not with the neck base. Joint targets in layout order.
LIE_POSE = (0.34, 0.07, -1.41, -0.54, -1.09, 0.74, -1.23, 1.33, -0.32, 0.0, 0.17, 0.20, 0.36, 1.02, -1.20)
LIE_PITCH, LIE_ROLL, LIE_HEIGHT = 1.80, -0.645, 0.044
```

In `gesture()`, add `roll = torch.zeros_like(z)` after `pitch = torch.zeros_like(z)`, and replace the start of the last `else:` block, up to the `# found is a match count` comment:

```python
    else:
        prone = skill == "lie_down"
        if prone:
            height -= (0.115 - LIE_HEIGHT) * blend
            pitch = LIE_PITCH * blend
            roll = LIE_ROLL * blend
            pose += (pose.new_tensor(LIE_POSE) - pose) * blend[:, None]
        else:
            height -= 0.05 * blend
            for leg, sign in [(layout.LEFT_LEG, 1), (layout.RIGHT_LEG, -1)]:
                for idx, target in zip(leg[2:], (-0.95, 1.1, 0.12)):
                    pose[:, idx] = pose[:, idx] * (1 - blend) + sign * target * blend
        if prone:
            # found is a match count, so count > 0 is the contact flag.
```

(the lines from `contact =` on stay; the old `pitch = 1.45 * blend` and neck line are gone), and replace the `alignment` line:

```python
    alignment = (g[:, 0] * pitch.sin() - g[:, 2] * pitch.cos()) * roll.cos() + g[:, 1] * roll.sin()
```

and add after `upright = alignment.clamp(0, 1)`:

```python
    if skill == "lie_down":
        # The target is rolled, so a full side lie has alignment 0.6. Pay nothing for that.
        upright = ((alignment - 0.6) / 0.4).clamp(0, 1)
```

Checked in a scratch copy of `tasks.py`: the task builds and steps, and `gesture()` gives the same values as before for deep_squat, bow_deep and dance_steps (maximum difference 0.0000). Sign and size in the hold window, on the open-loop motion: the new target pays 22.8 per second, the old target 10.2. c08 gets 5.6 in its present hold.

Tests (run on the scratch copy): `check_belly_count_invariant` in `test_contact_rewards.py` and `check_side_roll_gesture` in `test_audit_fixes.py` put the trunk at the old target (pitch 80, no roll). With this change the first one fails until its pose is the new target. With the pose changed to the new target, all contact checks pass, and a full side roll pays 0.08 against 8.43 at the target. The test files are not changed by this report.

- Resume from: `training/runs/c08-turn-r1-lie-fix/v1/out/lie_down/logs/rsl_rl/lie_down/2026-12-22_03-46-54_ground_pick/model_999.pt` (c08: it already pitches to 78 deg and loses 34, c12 pitches to 55 deg and loses 63).
- Iterations: 1000 more.
- Why a resume is possible: observation, action and network are the same. Only the target of one reward changes.
- Risk: the target roll (|g_y| 0.60) is near the side-lie termination (0.7).
- Without training: no correction.

## 5. dance_steps c11 - READY

Result: 44/160, no falls. Drift > 5 cm in 112 trials (median 6.8 cm), foot clearance in 12, lift rate in 11.

Main cause (drift): reward. No term looks at horizontal motion or at the heading, so the policy walks to one side and turns.

The other failures are small and come from randomization and pushes, not from the reward: foot clearance 12 and lift rate 11 become 1 and 6 with no push, and 0 and 0 with no push, no randomization and no noise.

Evidence:
- The end displacement has a fixed direction in the frame of the robot: 5.2 cm to the left (mean of 160), forward -0.1 cm. With no randomization and no noise: 4.8 +- 1.2 cm to the left. The limit is 5.0 cm.
- The policy turns 135 deg (median) in 6 s, about 23 deg/s. No limit measures the heading. A person will see this.
- Pushes are not the cause: 46/160 with the training interval, 54/160 with no push. With no randomization and no noise: 90/160, and drift is the only failure (70).
- The first beat cycle moves the trunk 3.5 cm, each later cycle 1.5 cm.

Can the policy correct it? It has no position input and no memory. It can measure velocity: from one observation frame a regression gives the lateral body velocity with R2 0.93 (instant) and 0.92 (0.6 s average), forward 0.70 and 0.49. The drift is lateral and constant, so it can be removed. A random offset cannot be undone.

Correction (1 new reward in `training/tasks.py`). Add the class next to `carry`:

```python
class dance_still:
    """Up to 2 for no net motion. Velocity and yaw rate are low-passed over one beat period
    (1.2 s), so the side-to-side weight shift of the dance costs little."""

    def __init__(self, cfg, env):
        self.decay = math.exp(-env.step_dt / 1.2)
        self.v = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        keep = torch.ones(self.v.shape[0], 1, device=self.v.device)
        keep[slice(None) if env_ids is None else env_ids] = 0.0
        self.v = self.v * keep

    def __call__(self, env):
        d = env.scene["robot"].data
        now = torch.cat((d.root_link_lin_vel_w[:, :2], d.root_link_ang_vel_w[:, 2:3]), 1)
        self.v = self.decay * self.v + (1 - self.decay) * now
        return torch.exp(-self.v[:, :2].square().sum(1) / 0.015**2) + torch.exp(
            -self.v[:, 2].square() / 0.3**2
        )
```

and in `build()`, in the existing `if skill == "dance_steps":` block:

```python
        cfg.rewards["still"] = reward(dance_still, 2.0)
```

Sign and size, measured by adding this term to the replay of c11 (no training): the weighted value is 1.58 of a maximum of 4.0 per second (gesture: 20.2; action_rate: -0.12). It is lower in trials with more drift (correlation -0.57). The class ran in mjlab with resets.

- Resume from: `training/runs/c11-turn-r2-dance-r1/v1/out/dance_steps/logs/rsl_rl/dance_steps/2026-12-22_06-17-40_ground_pick/model_1998.pt`
- Iterations: 500 more.
- Why a resume is possible: observation, action and network are the same. One reward is added.
- Do not change the push interval for this task.
- Without training: no correction found. The dance task has no velocity command to trim.
- Not verified: the effect on drift needs the training run.

## 6. pick_from_walk c07 - READY

Result: 15/160. Trunk drift > 2 cm in 110 trials, end tilt >= 5 deg in 96, mouth height in 7, standing height in 3. Head contact in 15% of trials (limit 5%). 1 lost.

There are two causes. Mouth height (7) and standing height (3) are small (8 failures of 160 are allowed) and were not studied further. Head contact belongs to cause B.

Cause A (tilt): reward. The policy ends each cycle with a forward lean, and the reward almost does not see it.
- End pitch 5.3 deg (median), roll -0.1 deg. The same from a standing start, with no push, and at the end of a second cycle. The walker from the same starts ends at 1.1 deg.
- `return_upright` (std 0.4) pays 3.99 of 4.0 at 0-2 deg and 3.83 at 6-9 deg. With std 0.1 it pays 3.86 and 2.00.

Cause B (drift and head contact): reset state plus reward. The robot arrives with 0.22 m/s (median; p95 0.39). The policy does not brake well, and no reward asks for the hand-off position.
- Median drift: 2.46 cm mid-stride, 1.23 cm with the start velocity set to zero, 0.66 cm from a standing start.
- With no push: the drift is 1.8 cm forward (mean) and it grows with the start speed (correlation 0.63). The trunk is already 2.6 cm away at 0.3 s.
- Head contact starts at 0.34 s (median), in trials with a higher start speed (0.28 against 0.21 m/s). With zero start velocity 11 trials have it, from a standing start 0.

Check of the measurement:
- The limit counts drift from the reset. The baseline "stop then pick" counts from the time when the walker has stopped (`baselines.py`), so its 1.2 cm median does not include braking. The two numbers are not comparable.
- The walker alone, told to stop from the same states, moves 1.95 cm (median) and stays within 2 cm in 51% of the trials. It is not shown that any motion can meet 2 cm in 95% of mid-stride starts.
- The mouth payload is never applied. `mouth_payload_force` has weight 0.0, and mjlab does not call a term with weight 0 (`reward_manager.py`, `compute`). This is true in training and in the evaluator. It is not a cause of failure, but the pick is tested with an empty mouth.

Correction (2 changes in `training/tasks.py`, one run). Add the class next to `carry`:

```python
class hold_position:
    """exp(-(distance from the hand-off point / 2 cm)^2)."""

    def __init__(self, cfg, env):
        self.env = env
        self.start = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        # Runs after the reset events, so qpos already holds the hand-off pose.
        mask = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        mask[slice(None) if env_ids is None else env_ids] = True
        robot = self.env.scene["robot"]
        xy = self.env.sim.data.qpos[:, robot.indexing.free_joint_q_adr[:2]]
        self.start = torch.where(mask[:, None], xy, self.start)

    def __call__(self, env):
        xy = env.scene["robot"].data.root_link_pos_w[:, :2]
        return torch.exp(-(xy - self.start).square().sum(1) / 0.02**2)
```

and in `build()`, inside `if skill.endswith("_from_walk"):`, before `return cfg, rl`:

```python
        if skill == "pick_from_walk":
            cfg.rewards["return_upright"].params["std"] = 0.1
            cfg.rewards["hold_position"] = reward(hold_position, 2.0)
```

Sign and size, measured by adding the terms to the replay of c07 (no training): `hold_position` at the cycle end is 1.73 of 2.0 for 0-1 cm drift, 1.06 for 1-2 cm, 0.44 for 2-3 cm, 0.11 for 3-5 cm. The class ran in mjlab with resets.

- Resume from: `training/runs/c07-carry-pick-r1/v1/out/pick_from_walk/logs/rsl_rl/pick_from_walk/2026-12-22_02-50-21_ground_pick/model_1998.pt`
- Iterations: 1000 more (braking is a new behaviour; the tilt part alone needs less).
- Why a resume is possible: observation, action and network are the same. One reward parameter changes and one reward is added.
- Do not change the push interval: pushes are not the cause (11/160 training interval, 18/160 none).
- Not verified: the effect needs the training run. Cause B may stay above the limit (see the check of the measurement).

Without training: a trim of the gravity input (+0.15 on the forward axis after phase 0.55) takes the tilt failures from 96 to 5 and passes 50/160. With an ankle offset too: 79/160, but 4 lost (limit 0). Drift stays above the limit in 75-103 trials, so no trim is enough.

