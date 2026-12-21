"""Experimental GroundPick control, independent of the certified pick contract."""
from __future__ import annotations

import math

import numpy as np

from . import policies
from .skills import default_contracts, pick_precondition, wrap


class Pickup:
    """One attempt. Call tick before each 50 Hz zero-command step after approach."""

    def __init__(self, sim, observe_xyz, pose_after_handoff, heading):
        self.sim = sim
        self.observe = observe_xyz
        self.pose_after_handoff = pose_after_handoff
        self.heading = heading
        self.geometry = default_contracts()
        self.state = 'approach'
        self.reason = None
        self.metrics = {}
        self.held = 0
        self.onset = None

    def validate(self):
        from .sim import TRAINING_DYNAMICS_VERSION
        if self.sim.dynamics != 'training' or self.sim.provenance()['dynamics_version'] != TRAINING_DYNAMICS_VERSION:
            return 'pickup_dynamics_mismatch'
        try:
            entry = policies.verified_entry('pick', lock=self.sim._lock)
            walker = policies.verified_entry(self.sim.initial_policy_key, lock=self.sim._lock)
        except (OSError, KeyError, policies.PolicyLockError):
            return 'skill_policy_invalid'
        if (walker['kind'] != 'walk' or entry['kind'] != 'pick' or entry['command_mode'] != 'phase'
                or entry.get('period_s') != 4.0 or entry.get('end_phase') != 0.7):
            return 'pickup_policy_mismatch'
        if not callable(self.observe):
            return 'pickup_observer_required'

    def target(self):
        try:
            xyz = np.asarray(self.observe(), dtype=float)
        except (TypeError, ValueError, LookupError):
            return None
        return xyz.copy() if xyz.shape == (3,) and np.isfinite(xyz).all() else None

    def aligned(self, pose, target):
        return (target is not None and np.isfinite(pose).all()
                and abs(wrap(pose[2] - self.heading)) <= math.radians(5)
                and pick_precondition(pose, target[:2], self.geometry)[0])

    def fail(self, reason):
        if self.sim.policy_key == 'pick':
            self.sim.force_switch(self.sim.initial_policy_key)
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
            self.held = self.held + 1 if lift >= 0.02 else 0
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
