# Optional Hugging Face skills

These simulation experiments run in the flat MuJoCo scene using the existing
`nav.sim.Sim` and BAM controller. They leave the default navigation registry,
lock and controller unchanged. Neither skill is enabled on hardware.

From the navigation checkout with the simulator dependencies and
`MICRODUCK_ROOT` configured as in the README, run

```bash
python -m tools.hf_skill_demo flamingo --download --support right
python -m tools.hf_skill_demo flamingo --support left --dynamics training
python -m tools.hf_skill_demo standup --download
python -m pytest -q tests/test_hf_skills.py
```

The first invocation of each skill requires `--download` and network access.
The loader checks SHA-256 against a pinned revision before loading ONNX,
caches models in ignored `data/hf_skills/`, and builds a temporary Sim lock.
Subsequent runs can be offline. Tests skip rollouts without cached models.
Pass `--seed N` to vary starting yaw, voltage and sag. The CLI prints JSON
and exits with code 1 if the trial fails.

## What the six-second trials measure

* [Flamingo Cycle](https://huggingface.co/RemiFabre/microduck-flamingo-cycle)
  (Apache-2.0). Choose the foot that stays down. At 50 Hz the first twist
  slot switches from 0 to 1 after one second and back to 0 after 2.5 more
  seconds. The second slot selects right (+1) or left (−1). The trial
  requires 0.5 continuous seconds with only the selected foot in contact,
  at least 4 cm of vertical separation between foot geom centers, no fall,
  and a return to standing.
* [Standup](https://huggingface.co/witcheer/microduck-standup)
  (Apache-2.0). Start from the simulator's seated pose with all command
  slots zero. Score recovery by the final standing hold. Other fall poses
  remain untested.

Both trials require both feet down, trunk height above the lower foot center
of at least 9 cm, and tilt below 0.175 radians throughout the final 0.5 s.

| Seed 0 trial | infer | training |
|---|---|---|
| Flamingo, right support | 1.22 s single support | 1.22 s single support |
| Flamingo, left support | 1.16 s single support | 1.28 s single support |
| Seated recovery | 4.76 s final stand | Failed, fell |

All four balance trials ended standing. The recovery failure under the
backlash and delay model makes this policy experimental. These are individual
simulator checks. They do not establish reliability across seeds or robots.

### Use with an existing walker

At a stationary boundary in the stock flat simulator, call the following after resetting the simulator and letting the walker settle.

```python
from nav.hf_skills import perform

result = perform(sim, "flamingo", support="left", download=True)
```

For a seated start, reset with `extra={"init": "sit"}` and call `perform(sim, "standup", download=True)` before walking. This recovery is limited to infer dynamics. Neither action runs automatically in navigation. Both advance the existing simulator for the cycle and restore the previous walker. They require the stock robot without the simulated gripper. The on-disk policy registry stays unchanged. The download flag can be omitted once the verified weights are cached.
