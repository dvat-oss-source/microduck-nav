"""Experimental GroundPick control, independent of the certified pick contract."""
from __future__ import annotations

import math

import numpy as np

from . import policies
from .skills import default_contracts, pick_precondition, wrap


class Pickup:
    """One attempt. Call tick before each 50 Hz zero-command step after approach."""

    def __init__(self, sim, observe_xyz, pose_after_handoff, heading, target_body=None):
        self.sim = sim
        self.observe = observe_xyz
        self.pose_after_handoff = pose_after_handoff
        self.heading = heading
        self.geometry = default_contracts()
        self.gripper = getattr(sim, 'gripper', None)
        self.target_body = target_body
        if self.gripper:
            self.geometry['pick'].update(mouth_trunk_xy=[.080, .006], reach_radius=.020)
        self.last_progress = None
        self.boost = False
        self.state = 'approach'
        self.reason = None
        self.metrics = {}
        self.started_grip = False
        self.held = 0
        self.onset = None

    def validate(self):
        from .sim import GRIPPER_DYNAMICS_VERSION, TRAINING_DYNAMICS_VERSION
        expected = GRIPPER_DYNAMICS_VERSION if self.gripper else TRAINING_DYNAMICS_VERSION
        if self.sim.dynamics != 'training' or self.sim.provenance()['dynamics_version'] != expected:
            return 'pickup_dynamics_mismatch'
        try:
            entry = policies.verified_entry('pick', lock=self.sim._lock)
            walker = policies.verified_entry(self.sim.initial_policy_key, lock=self.sim._lock)
        except (OSError, KeyError, policies.PolicyLockError):
            return 'skill_policy_invalid'
        if (walker['kind'] != 'walk' or entry['kind'] != 'pick' or entry['command_mode'] != 'phase'
                or entry.get('period_s') != 4.0 or entry.get('end_phase') != 0.7):
            return 'pickup_policy_mismatch'
        if self.gripper:
            try:
                body = self.sim.model.body(self.target_body) if self.target_body else None
            except (KeyError, TypeError, ValueError):
                return 'pickup_target_invalid'
            if body is None or body.id in self.sim.robot_body_ids or body.id == 0:
                return 'pickup_target_invalid'
        if not callable(self.observe):
            return 'pickup_observer_required'

    def target(self):
        try:
            xyz = np.asarray(self.observe(), dtype=float)
        except (TypeError, ValueError, LookupError):
            return None
        return xyz.copy() if xyz.shape == (3,) and np.isfinite(xyz).all() else None

    def aligned(self, pose, target):
        if self.gripper and target is not None:
            _, (x, y) = pick_precondition(pose, target[:2], self.geometry)
            # The 92 mm open gap leaves 34 mm on each side of a centered cube.
            return (abs(x) <= .020 and abs(y) <= .028
                    and abs(wrap(pose[2] - self.heading)) <= math.radians(12))
        return (target is not None and np.isfinite(pose).all()
                and abs(wrap(pose[2] - self.heading)) <= math.radians(5)
                and pick_precondition(pose, target[:2], self.geometry)[0])

    def fail(self, reason):
        if self.sim.policy_key == 'pick':
            self.sim.force_switch(self.sim.initial_policy_key)
        if self.gripper and self.started_grip:
            self.gripper.release()
        self.state, self.reason = 'fail', reason
        return self.state

    def tick(self, pose, tilt):
        if self.state in ('done', 'fail'):
            return self.state
        if not np.isfinite(pose).all() or not np.isfinite(tilt) or tilt > math.radians(60):
            return self.fail('pickup_unsafe_pose')
        if self.state == 'approach':
            error = self.validate()
            if error:
                return self.fail(error)
            if self.gripper and self.gripper.closed:
                return self.fail('pickup_gripper_busy')
            if self.sim.policy_key != self.sim.initial_policy_key or not self.aligned(pose, self.target()):
                return self.fail('pickup_precondition')
            if not self.sim.switch_policy('pick'):
                return self.fail('handoff_timeout')
            # Settling advances the simulator. Recheck before the first pick action.
            try:
                start = self.pose_after_handoff()
                target = self.target()
                if not self.aligned(start, target):
                    return self.fail('pickup_handoff_precondition')
                self.xy = np.asarray(start[:2]).copy()
                self.z = float(target[2])
            except Exception:
                self.fail('pickup_handoff_observation')
                raise
            self.onset = len(self.sim.trace) - 1
            self.started = self.sim.t
            self.state = 'skill'
        elif self.state == 'skill':
            if self.gripper:
                self.started_grip = True
                self.gripper.close(self.sim.t - self.started)
            if self.sim.skill_done or self.sim.t - self.started >= 2.8:
                self.sim.force_switch(self.sim.initial_policy_key)
                self.settled_at = self.sim.t
                self.state = 'settle'
        elif self.state == 'settle':
            target = self.target()
            if target is None:
                return self.fail('pickup_target_lost')
            lift = float(target[2] - self.z)
            drift = float(np.linalg.norm(pose[:2] - self.xy))
            supported = self.gripper is None or self.gripper.holding(self.target_body)
            if self.gripper:
                self.metrics['both_pads'] = supported
            self.held = self.held + 1 if lift >= 0.02 and supported else 0
            self.metrics.update(lift_m=lift, drift_m=drift, held_steps=self.held,
                                tilt_deg=math.degrees(tilt))
            if self.sim.t - self.settled_at >= 1.0:
                if self.held < 10:
                    return self.fail('not_lifted')
                if drift >= 0.01:
                    return self.fail('drift')
                if tilt > math.radians(30):
                    return self.fail('not_upright')
                self.state = 'done'
        return self.state


def straight_run_in(pickup, pose, goal, gridmap):
    """Short final approach on a clear, straight corridor for the 10k walker."""
    from .skills import world_to_trunk
    dx, dy = world_to_trunk(pose, goal[:2])
    yaw = wrap(goal[2] - pose[2])
    if not (0.0 < dx <= .45 and abs(dy) < .05 and abs(yaw) < .3):
        return None
    if gridmap is None or any(gridmap.is_lethal(x, y)
                              for x, y in np.linspace(pose[:2], goal[:2], 50)):
        return None
    # Sub-0.15 m/s forward commands leave the 10k policy standing.
    if dx <= .020:
        return np.zeros(3)
    now = pickup.sim.t
    if pickup.last_progress is None or dx < pickup.last_progress[1] - .015:
        pickup.last_progress = now, dx
    if now - pickup.last_progress[0] > 1.2:
        pickup.boost = True
    return np.array([.24 if pickup.boost else .20, np.clip(1.5 * dy, -.04, .04), np.clip(2 * yaw, -.3, .3)])
