# microduck-nav

Simulation-only navigation stack for a small bipedal robot (CPU MuJoCo + BAM): mapping, lattice planner, MPPI path follower, learned + fiducial odometry, skill FSM.

- `nav/` — runtime stack (planner, follower, mapping, localization, FSM)
- `tools/` — gates, benchmarks, rendering
- `tests/` — test suite
- `CONTRACTS.md` — interface spec; `policies.lock.json` — policy registry
- `reports/` — final reports

Large artifacts (seed sets, traces, models, videos under `data/` and `reports/`) are not included.

## Pickup with an optional simulated gripper

The demo combines the 10k walker, [Pollen GroundPick](https://huggingface.co/pollen-robotics/microduck-policies/blob/main/alpha_ground_pick.onnx) and two simulated slide servos on the beak. The policy still controls the original 14 joints. The fingers close during the low part of the reach and exert at most 2 N each. MuJoCo resolves friction and contact with a free 24 mm, 10 g cube. There is no attachment, scripted payload motion or external lifting force.

**The physical robot would need a gripper.** The stock passive jaw still fails the free-ball lift. The cube experiment uses a separate dynamics version. It does not establish pickup of the 70 mm, 50 g apartment boxes in the [existing benchmark](reports/FINAL_REPORT.md#81-pick-actual-boxes-080).

### Run the flat scene

Use a sibling [microduck-walk](https://github.com/dvat-oss-source/microduck-walk) checkout with its upstream assets and Python 3.12 environment. The simulator uses MuJoCo, NumPy, SciPy, ONNX Runtime, BAM and colorama. Install the Hugging Face CLI for the download step. The walking model in that checkout matches the nav lock's `atlantis_walk` hash. The copy below leaves existing files in place.

```bash
export MICRODUCK_ROOT="$(cd ../microduck-walk && pwd)"
export PYTHONPATH="$MICRODUCK_ROOT/upstream/deps/bam:$PYTHONPATH"
mkdir -p data "$MICRODUCK_ROOT/runs/finished_atlantis/walking"
cp -n "$MICRODUCK_ROOT/policies/walk_flat_10k.onnx" "$MICRODUCK_ROOT/runs/finished_atlantis/walking/policy.onnx"
hf download pollen-robotics/microduck-policies alpha_walking.onnx alpha_ground_pick.onnx --local-dir "$MICRODUCK_ROOT/upstream/policies"
python -m tools.pickup_demo --distance .4 --seed 10 --release
python -m tools.pickup_demo --passive
```

The demo uses a synthetic empty map, nominal motion primitives, simulator XYZ observations and a 20 s control budget. The optional `--release` opens the fingers after a successful hold and measures height one second later. Omit it to keep holding through the end of the trial.

| Approach | Successful lifts and releases | Lift range |
|---|---:|---:|
| 15 cm | 4/5 | 202–212 mm |
| 40 cm | 5/5 | 204–214 mm |

[Recorded trials](reports/gripper_trials.json) used seeds 10–14 at each distance after tuning on earlier seeds. The 15 cm trial with seed 10 stopped when alignment failed after settling. Each successful release returned the cube center to about 12 mm above the floor. These small, paired samples test the same straight path and object geometry.

### Navigation and control API

Construct `Sim("flat", "atlantis_walk", dynamics="training", gripper=True, block=True)`. Supply `target_body="payload"` and `target_observer=lambda: sim.data.body("payload").xpos.copy()` to `NavFSM`. Start with `fsm.start(None, task="pickup", target_xy=xyz[:2], direction=yaw)`. Positions are in meters and heading in radians. The observer must report the same object's current world coordinates.

The final approach aims for the measured beak position, 80 mm forward and 6 mm left. For the 10k walker a short straight approach checks the inflated map and increases speed if progress stalls. The controller checks alignment before and after settling, runs the 2.8 s motion, then restores walking. It requires both pads touching the target and at least 20 mm lift for the last ten ticks of the one-second hold, drift under 10 mm and final tilt at most 30°. Read `fsm.reason` and `fsm.pickup.metrics`. Use `sim.gripper.release()` to open the fingers and continue stepping.

The stock simulator and `EpisodeRunner(mode="gt", dynamics="training", attempt_pickup=True)` retain the passive jaw. The apartment runner requires the separate measured navigation artifacts. The normal benchmark still rejects unsupported pickup contracts. There is no camera-based object tracker.

## Additional control skills

[Hugging Face setup and results](HF_SKILLS.md) cover one-legged balance on either foot and experimental seated recovery for the stock simulator.
