# Models

All policies of this project. Simulation only. Nothing here was tested on a robot.
`manifest.json` has the size and SHA-256 of each file. `python -m tools.pack_models` makes this folder.

| folder | contents |
|---|---|
| `skills/TASK/VERSION.onnx` | Every exported version of the new policies: 65 observations, 15 actions (mouth-v1), normalizer included |
| `checkpoints/` | rsl_rl checkpoint of the best version of each task, to continue the training |
| `combined/` | The combined policy for walk, kick_from_walk and deep_squat: `student.pt` and 1 ONNX file for each skill |
| `locked/` | The files of `policies.lock.json` with the same paths. `upstream/` is from Pollen Robotics (Apache 2.0) |

## Which version to use

Results: [../training/FINAL_REPORT.md](../training/FINAL_REPORT.md).

| task | best version | accepted |
|---|---|---|
| kick_from_walk | c03_model_1998 | yes |
| deep_squat | c10_model_1998 | yes |
| turn_fast | pc_r4 | no: too much drift under pushes |
| bow_deep | pc_r4 | no: a foot lifts after a push |
| dance_steps | pc_r4 | no |
| pick_from_walk | pc_r3 | no |
| carry_walk | walkinit_model_9999 (the original walker) | no: it is better than the trained c10 |
| lie_down | c08_model_999 | no |
| grasp_v2, grasp_v3 | none works | no: paused until the mouth model is corrected |
| combined (3 skills) | combined/student.pt | no: 20 of 21 checks pass; 3 losses in the change from walk to kick (limit 2) |

## Use

```sh
export MICRODUCK_ROOT="$PWD/models/locked"   # the lock check passes with these files
```

The simulator also needs the robot model of https://github.com/pollen-robotics/microduck_rl in
`$MICRODUCK_ROOT/upstream/microduck_rl`. The robot meshes there have a non-commercial license. They are not copied here.
Load a mouth-v1 file by path with `Sim.load_policy(path)`, or by its lock key (`kick_from_walk`, `deep_squat`).
