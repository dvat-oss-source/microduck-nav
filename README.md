# microduck-nav

Simulation-only navigation stack for a small bipedal robot (CPU MuJoCo + BAM): mapping, lattice planner, MPPI path follower, learned + fiducial odometry, skill FSM.

- `nav/` — runtime stack (planner, follower, mapping, localization, FSM)
- `tools/` — gates, benchmarks, rendering
- `tests/` — test suite
- `CONTRACTS.md` — interface spec; `policies.lock.json` — policy registry
- `reports/` — final reports
- `nav/actions/` — action library: heuristic behaviours, learned-skill wrappers, behaviour trees, task planner, executor ([docs/ACTIONS.md](docs/ACTIONS.md))
- `docs/NEW_POLICIES.md` — training plan for new policies
- `training/` — training harness: tasks and rewards (`tasks.py`), PC, Kaggle and Colab jobs, evaluation against fixed limits (`evaluate.py`, `marks.py`), distillation (`distill.py`). Status: [training/PROGRESS.md](training/PROGRESS.md), results: [training/FINAL_REPORT.md](training/FINAL_REPORT.md)
- `tools/nav_accept.py`, `tools/distill_accept.py`, `tools/measure_actions.py` — acceptance tests in `nav.sim` for policies, the combined policy and the heuristics
- `models/` — all trained policies ([models/README.md](models/README.md))

Large artifacts (seed sets, traces, models, videos under `data/` and `reports/`) are not included.
