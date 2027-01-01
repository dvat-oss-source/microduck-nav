# Kaggle pipeline interface (wave 0, fixed)

All paths are relative to the microduck-nav root unless absolute.

## Facts measured on the live account (2026-12-21 probe)
- `kaggle kernels push -p DIR --accelerator NvidiaTeslaT4 -t SECONDS` gives 2x Tesla T4, 15360 MiB each, driver 580.178.04 (CUDA 13.0).
- Kaggle host: Ubuntu 24.04, 4 CPUs, 31 GB RAM, system Python 3.13, `uv` at /usr/local/bin/uv, internet on, /kaggle/working is 20 GB.
- Weekly GPU quota: 30 h (refresh 2026-12-26). Session limit 12 h.
- Kaggle CLI 2.2.3 locally. Never print or upload ~/.kaggle/access_token.

## Kaggle resources (all private)
- Source dataset: `dylanvatanapradit/microduck-train-src`. Mounted in kernels at `/kaggle/input/microduck-train-src/`.
  Files (flat):
  - `microduck_rl.tar.gz`: `git archive` of ../microduck_rl at commit 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf (no prefix inside the tar).
  - `nav_training.tar.gz`: allowlisted files from microduck-nav, paths kept relative to the nav root: `training/__init__.py`, `training/*.py`, `training/kaggle/__init__.py`, `training/kaggle/job.py`, `training/README.md`.
  - `walk.npz`: copy of training/banks/walk.npz (SHA-256 07c2adf0a6c884ad2618c460b7cea37c5e62545341b551d2a7c505be623e7153).
  - `SOURCE.json`: {"sim_commit", "nav_head", "nav_tree_sha256" (sha256 of nav_training.tar.gz), "files": {name: sha256}}.
  Kaggle may auto-extract archives. job.py must accept either the .tar.gz file or an already-extracted directory with the same stem.
- Checkpoint dataset: `dylanvatanapradit/microduck-ckpts`. Mounted at `/kaggle/input/microduck-ckpts/`.
  Files (flat): `<task>__<run>__model_<N>.pt` plus `ckpts.json` = {"<task>__<run>__model_<N>.pt": {"task", "run", "iter", "sha256"}}.
- Demonstrations dataset: `dylanvatanapradit/microduck-demos`, mounted at `/kaggle/input/microduck-demos/`. Files: `demos.json` = {"order": [the 9 skills], "files": {"train/<skill>.npz": {"sha256", "frames"}, "heldout/<skill>.npz": {"sha256", "frames"}}}, plus `train/<skill>.npz` and `heldout/<skill>.npz` for walk, turn_fast, kick_from_walk, carry_walk, pick_from_walk, lie_down, deep_squat, bow_deep and dance_steps. Each NPZ has `skill` (the skill name), `obs` [N,65] and `action` [N,15]. grasp_v2 and grasp_v3 are not in the combined policy.
- Kernels: one kernel slug per chunk, `dylanvatanapradit/microduck-<label>` (example `microduck-preflight`, `microduck-c01-turn-fast-kick`). kernel_type "script", language "python", code_file "run.py", is_private true, enable_gpu true, enable_internet true.

## Job spec (JSON, embedded in run.py)
push code copies training/kaggle/job.py to run.py and replaces the single line `SPEC_JSON = None  # @SPEC@` with `SPEC_JSON = r'''<json>'''`.

```json
{
  "label": "c01-turn-fast-kick",
  "deadline_s": 41400,
  "plastic_gears": false,
  "preflight": true,
  "slots": [
    {"gpu": 0, "steps": [
      {"kind": "smoke", "task": "turn_fast", "num_envs": 64, "max_iterations": 5, "save_interval": 2},
      {"kind": "resume_test", "task": "turn_fast"},
      {"kind": "bench", "task": "turn_fast", "num_envs_list": [2048, 4096, 8192, 12288], "iterations": 3},
      {"kind": "train", "task": "turn_fast", "num_envs": 8192, "max_iterations": 1500, "save_interval": 50, "seed": 1,
       "resume": {"file": "turn_fast__RUN__model_100.pt"}, "extra_args": []}
    ]},
    {"gpu": 1, "steps": []}
  ]
}
```
- Step kind `distill` has no `task`: `{"kind": "distill", "epochs": N, "resume": null or {"file": "<name in the ckpt dataset>"}, "extra_args": []}`. It runs on the slot GPU in these steps:
  1. Reads demos.json and checks the sha256 of every listed file. It stops with an error on a mismatch, or when a skill in "order" has no train or heldout entry.
  2. If `resume` is set, copies that checkpoint to `out/multi_skill_distilled/model_distilled.pt` and adds `--resume`.
  3. Runs `python -m training.distill fit <DEMOS>/train out/multi_skill_distilled/model_distilled.pt --heldout <DEMOS>/heldout --epochs N --device cuda [--resume] [extra_args]` with cwd `out/multi_skill_distilled/`. Output goes to `logs/<slot>_<index>_distill.txt`.
  4. Reads `distill_report.json` from that folder and stores it in the step entry as `distill_report` in job_report.json.
  A spec with a distill step makes push add `dylanvatanapradit/microduck-demos` to the kernel sources.
- Slots run in parallel, one process tree per GPU, with CUDA_VISIBLE_DEVICES set to the slot GPU and no --gpu-ids flag (tyro cannot parse it; mjlab defaults to [0]). Steps in one slot run in order.
- "num_envs": "auto" in a train step means: use the largest bench size in the same slot that passed with peak VRAM <= 85 % of total, else 4096.
- Train command (cwd = /kaggle/working/out/<task>/):
  `python -m training.launch <task> --env.scene.num-envs N --agent.max-iterations M --agent.save-interval S --agent.logger tensorboard --agent.seed SEED [resume args] [extra_args]`
  PYTHONPATH must contain the extracted nav root. DUCK_BANK is the absolute path of walk.npz.
- Resume args: copy the checkpoint to `/kaggle/working/out/<task>/logs/rsl_rl/<task>/<run>/model_<N>.pt`, then add `--agent.resume True --agent.load-run <run> --agent.load-checkpoint model_<N>.pt`. rsl_rl max_iterations is ADDITIONAL to the loaded iteration (learn() runs start_it .. start_it+M).
- Deadline: the job stops every child process at deadline_s - 900 s after job start (SIGINT, then SIGKILL after 60 s). Each train step is also capped so the slot finishes before that time. Checkpoints already written stay in /kaggle/working/out.

## Outputs (/kaggle/working/out/)
- `job_report.json`: {"label", "spec", "source": SOURCE.json content, "env": {python, torch, torch_cuda, cuda_available, gpus:[{name,total_mib}], warp, mujoco, mujoco_warp, mjlab, rsl_rl}, "preflight": {...}, "steps": [ {"slot", "gpu", "kind", "task", "cmd", "exit_code", "wall_s", "stdout_file", "last_iteration", "steps_per_s" (median of rsl_rl "Steps per second: N"; iteration header " Learning iteration it/total ", absolute numbers, ANSI codes present), "peak_vram_mib", "checkpoints": [{"path", "iter", "sha256"}], "error"} ] }. Rewrite the file after every step so a killed job still leaves a report.
- `logs/<slot>_<index>_<kind>_<task>.txt`: full stdout+stderr of each step.
- `multi_skill_distilled/model_distilled.pt` (distill step): keys order, model, optimizer, epoch and rng, with no `iter`. fetch records it with `kind` "distill" and `epoch`, `iter` is null, and `loadable` is true when those keys exist. `distill_report.json` sits next to it.
- `<task>/logs/rsl_rl/<task>/<run>/`: native mjlab run dirs (model_*.pt, events.out.tfevents.*, params/).

## Local layout (git-ignored)
- `build/kaggle/`: staged dataset and kernel folders.
- `training/runs/<label>/v<version>/`: downloaded kernel outputs.
- `training/kaggle/manifest.json` (tracked): durable record of every submission. Schema: {"submissions": [{"label", "kernel", "version", "pushed_at", "spec", "src_dataset_version", "ckpt_dataset_version", "source": SOURCE.json, "status", "status_at", "local_dir", "checkpoints": [{"file", "task", "run", "iter", "sha256", "loadable"}]  (loadable = torch.load works and keys actor_state_dict, critic_state_dict, optimizer_state_dict, iter, infos.env_state.common_step_counter exist; obs normalizers are obs_normalizer.* keys inside actor/critic dicts), "notes"}], "datasets": {...}}.

## Demonstrations dataset commands (ops.py)
- `python -m training.kaggle.ops stage-demos TRAIN_DIR HELDOUT_DIR`: needs the simulator venv python (numpy). Both directories must hold a valid `<skill>.npz` for each of the 9 skills: key `skill` equal to the skill name, and `obs` [N,65] and `action` [N,15] float arrays with equal N >= 1 and all values finite. Other .npz files are ignored. Only the 18 valid files are copied to `build/kaggle/demos/{train,heldout}/`, with `demos.json` and `dataset-metadata.json` (private). If any file fails, nothing is copied.
- `python -m training.kaggle.ops upload-demos [-m MESSAGE]`: creates or versions the private dataset `dylanvatanapradit/microduck-demos`, the same way as upload-src and upload-ckpt. The manifest records it under `datasets.demos`.
- `push` of a spec with a distill step needs `datasets.demos` in the manifest, and the staged `build/kaggle/demos/demos.json` must equal the uploaded content. Otherwise it stops before the kaggle call. Submission records have `demos_dataset_version`.

## Relay from the GPU PC (2027-01-01)

The PC has no Kaggle login. On the Mac, `scratchpad/kag` runs the pipeline:

- `kag push WORKTREE SPEC`: trains the code in WORKTREE. SPEC is a PC path (absolute, or relative to WORKTREE). Use a new label for each push. The command takes a lock, uploads the source, pushes the kernel and returns when it is "running".
- `kag status LABEL`
- `kag fetch LABEL`: output goes to `/root/microduck/microduck-nav/training/runs/LABEL/v1` (the job files are in `out/`). It prints "source hash: MATCH" or "MISMATCH". Do not use the result of a MISMATCH.

Rules:
- `ops.py`, `job.py` and `manifest.json` come from /root/microduck/wt/kaggle. The training code (`training/*.py`, `walk.npz`, `rest.npz`) comes from WORKTREE. The simulator is /root/microduck/microduck_rl.
- To resume, give `"resume": {"path": "<.../run/model_N.pt>"}` (a PC path, absolute or relative to WORKTREE; optional "run"). The relay uploads the file.
- `distill` steps are not supported by the relay.
- The Kaggle CLI cannot cancel a kernel. Set a correct `deadline_s`. The job stops its training 900 s before this time.
- At most 2 GPU sessions run at the same time. Kaggle refuses the third push.

Slots can share a GPU. Optional slot fields: `"after": i` (start after slot i ends) and `"delay_s": n` (then wait n seconds). Start a second model on the same GPU 180 s after the first, because the setup has a RAM peak. Slots that train the same task write to `out/<task>_s<slot>/`. Each step reports `peak_vram_mib` (the whole GPU), `peak_ram_mib` and `ram_start_mib` (the whole host), `iteration_s`, `collection_s`, `learning_s` and `start_s`.


## VRAM benchmark (2027-01-01, `kag` label bench-t4-vram-0101, turn_fast, one T4 = 15360 MiB)

Spec: `training/kaggle/specs/bench-t4-vram.json`. The two T4 ran one after the other, so the RAM values are for one T4.

| Setup on one T4 | steps/s (total) | seconds for each update (each model) | peak VRAM | peak host RAM |
|---|---|---|---|---|
| 1 x 12288 | failed: CUDA out of memory after 1 iteration (that iteration: 15216) | 19.4 | 14887 MiB (96.9%) | 28425 MiB |
| 2 x 6144 | 18650 (9317 + 9335) | 15.8 | 12243 MiB (79.7%) | 5576 MiB |
| 1 x 6144 (the same slots, when alone) | 20348 | 7.25 | not measured | not measured |

Best VRAM fill: 2 x 6144 on each T4, second model 180 s after the first. Do not use 12288. Older runs: 1 x 4096 gave 20700 steps/s with 3819 MiB, 1 x 8192 gave 17900 steps/s with 8875 MiB.

Not measured: both T4 with 2 x 6144 at the same time (4 processes on 4 CPUs). The RAM values predict that the host RAM is sufficient.

