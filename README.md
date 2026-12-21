# microduck-nav

Simulation-only navigation stack for a small bipedal robot (CPU MuJoCo + BAM): mapping, lattice planner, MPPI path follower, learned + fiducial odometry, skill FSM.

- `nav/` — runtime stack (planner, follower, mapping, localization, FSM)
- `tools/` — gates, benchmarks, rendering
- `tests/` — test suite
- `CONTRACTS.md` — interface spec; `policies.lock.json` — policy registry
- `reports/` — final reports

Large artifacts (seed sets, traces, models, videos under `data/` and `reports/`) are not included.

## Experimental pickup in simulation

This command runs the [Pollen GroundPick motion](https://huggingface.co/pollen-robotics/microduck-policies/blob/main/alpha_ground_pick.onnx) through the planner, follower, skill controller and walking handoff. The 14-joint model has a passive jaw. **Expect a reach and return, with a failed lift.** The policy has no grasp actuator. The simulator leaves the object free throughout the attempt. See [the earlier 80-box evaluation](reports/FINAL_REPORT.md#81-pick-actual-boxes-080).

### Run the flat scene

Use the Python 3.12 environment and upstream trees from [microduck-walk](https://github.com/dvat-oss-source/microduck-walk) after its setup script. Set `MICRODUCK_ROOT` to that checkout. The demo uses MuJoCo, NumPy, SciPy, ONNX Runtime, BAM and colorama. The two Pollen files below must match `policies.lock.json`. Run from this repository with the environment active.

```bash
export MICRODUCK_ROOT="$(cd ../microduck-walk && pwd)"
export PYTHONPATH="$MICRODUCK_ROOT/upstream/deps/bam:$PYTHONPATH"
mkdir -p data
hf download pollen-robotics/microduck-policies alpha_walking.onnx alpha_ground_pick.onnx --local-dir "$MICRODUCK_ROOT/upstream/policies"
python -m tools.pickup_demo --seed 0
```

This uses a synthetic empty map and nominal motion primitives with actual MuJoCo dynamics, a free ball and simulator XYZ observations. The default starts at the nominal reach pose. On seed 0, the walker resumed with 2.65 mm of drift and 0.81° tilt. The ball stayed down (`not_lifted`). With `--distance 0.4`, the observed ball moved more than 20 mm and the approach aborted. Longer approaches are experimental. The demo has a 20 s tick budget.

### Navigation and control API

For an existing training-dynamics simulator, pass a live `target_observer` to `NavFSM` that returns the same object's world (x, y, z) in meters. Start with `fsm.start(None, task="pickup", target_xy=xyz[:2], direction=yaw)`. The controller plans a pose 108 mm behind the object and requires alignment within 20 mm and 5° before and after the walker settles. It runs the phase policy for up to 2.8 s, then restores the initial walking policy. Success requires at least 20 mm of object lift over the final ten ticks of the one-second settling window, less than 10 mm of robot drift and final tilt at most 30°. Read `fsm.reason` and `fsm.pickup.metrics` for the outcome. The controller also works directly via `nav.pickup.Pickup.tick` for an already aligned robot.

For apartment experiments with the existing measured navigation artifacts, use `EpisodeRunner(mode="gt", dynamics="training", attempt_pickup=True)` on a normal `type="pick"` task. The runner logs pickup metrics and supplies simulator observations. There is no camera-based object tracker. The default benchmark still refuses unsupported pick contracts and uses the unchanged independent checker.
