"""Flat MuJoCo pickup attempt using a synthetic empty map and nominal motion primitives."""
import argparse
import json

import numpy as np

from nav.follower import RPPFollower
from nav.fsm import NavFSM
from nav.localization import Localizer
from nav.sim import Sim
from nav.testing_fixtures import SyntheticGridMap, make_synthetic_primitives


def trial(seed, distance):
    sim = Sim('flat', 'walk', ball=True, dynamics='training')
    sim.reset(seed, start_pose=(-distance, 0., 0.), extra={'ball_xy': (0.108, 0.)})
    for _ in range(50):
        gt, _ = sim.step(np.zeros(3))
    empty = np.zeros((100, 100), dtype=bool)
    grid = SyntheticGridMap(empty, empty, origin=(-1., -1.))
    grid.x0, grid.y0 = grid.origin
    grid.clearance.fill(1.)  # Uniform clearance in the empty flat scene.
    loc = Localizer(sim, 'gt', seed=seed)
    loc.reset(gt.pose2)
    fsm = NavFSM(sim, grid, make_synthetic_primitives(), RPPFollower(gridmap=grid), loc,
                 target_observer=sim.ball_pos, target_source='simulated ball XYZ')
    fsm.start(None, task='pickup', target_xy=sim.ball_pos()[:2], direction=0.)
    states = []
    try:
        for _ in range(1000):
            cmd, state = fsm.tick(gt)
            if not states or states[-1] != state:
                states.append(state)
            if state in ('fail', 'done'):
                break
            gt, _ = sim.step(cmd)
        else:
            fsm.pickup.fail('episode_timeout')
            fsm.reason = fsm.pickup.reason
            states.append('fail')
    finally:
        loc.close()
    return dict(seed=seed, approach_m=distance, states=states, reason=fsm.reason,
                final_pose=gt.pose2.tolist(), final_policy=sim.policy_key, **fsm.pickup.metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--distance', type=float, default=0.)
    args = parser.parse_args()
    print(json.dumps(trial(args.seed, args.distance), indent=2))
