"""Export a checkpoint to ONNX and check that the ONNX matches the checkpoint actor.

    python -m training.verify_export TASK CKPT --out DIR [--mouth robot|policy]

The upstream export (training.export) runs in a subprocess and bakes the observation normalizer
into the graph. Its ONNX is copied to DIR/TASK.onnx. The checkpoint actor is rebuilt the way the
runner builds it (runner.load + eval-mode inference policy). Both run on the same 256
observations from 8 CPU envs. The result is written to DIR/TASK.verify.json.

Nothing here trains: learn() is never called. Exit status 0 only when every check passes.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BANK = ROOT / "training" / "banks" / "walk.npz"
N_ENVS = 8
N_OBS = 256
TOLERANCE = 1e-4
OBS_DIM = 65
ACTION_DIM = 15
EXPECTED_LAYOUT = "mouth-v1"
WRITTEN = re.compile(r"^Written (.+)$", re.MULTILINE)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_export(task, ckpt, mouth):
    """Run the upstream export in a subprocess and return the ONNX path it reports writing."""
    cmd = [sys.executable, "-m", "training.export", task, "--checkpoint-file", str(ckpt)]
    if mouth:
        cmd += ["--mouth", mouth]
    proc = subprocess.run(cmd, cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"training.export failed ({proc.returncode})\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
        )
    found = WRITTEN.findall(proc.stdout)
    if not found:
        raise RuntimeError("training.export printed no 'Written <path>' line")
    return Path(found[-1].strip())


def collect_observations(env):
    """Reset, then step with small random actions, until N_OBS observation rows are gathered."""
    import torch

    gen = torch.Generator().manual_seed(0)
    obs, _ = env.reset()
    rows = [obs["actor"].clone()]
    n_envs = obs["actor"].shape[0]
    while sum(r.shape[0] for r in rows) < N_OBS:
        action = (torch.rand(n_envs, ACTION_DIM, generator=gen) * 2 - 1) * 0.1
        obs, *_ = env.step(action)
        rows.append(obs["actor"].clone())
    x = torch.cat(rows)[:N_OBS]
    if not torch.isfinite(x).all():
        raise RuntimeError("non-finite observations from the env")
    return x


def load_runner_and_actor(task, env, ckpt):
    """Build the runner from the task agent config, load the checkpoint, return the inference actor."""
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(str(ckpt), map_location="cpu")
    actor = runner.get_inference_policy(device="cpu")
    actor.eval()
    return actor


def actor_weights_match(actor, raw):
    """Every actor_state_dict tensor in the file must equal the loaded actor's tensor."""
    import torch

    renamed = {"std": "distribution.std_param", "log_std": "distribution.log_std_param"}
    loaded = actor.state_dict()
    compared, bad = 0, []
    for key, value in raw["actor_state_dict"].items():
        name = renamed.get(key, key)
        if name in loaded and loaded[name].shape == value.shape:
            compared += 1
            if not torch.equal(loaded[name].cpu(), value.cpu()):
                bad.append(name)
    return compared > 0 and not bad, compared, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("ckpt")
    parser.add_argument("--out", required=True, help="directory for TASK.onnx and TASK.verify.json")
    parser.add_argument("--mouth", choices=["robot", "policy"], default=None)
    args = parser.parse_args()

    import torch
    import onnx
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv
    from .tasks import build, register

    os.environ["DUCK_BANK"] = str(DEFAULT_BANK)
    ckpt = Path(args.ckpt).resolve()
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint {ckpt} does not exist")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    onnx_path = out / f"{args.task}.onnx"
    # The upstream export always writes the same output.onnx, so parallel runs must take turns.
    with open(Path(tempfile.gettempdir()) / "microduck_export.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        export_path = run_export(args.task, ckpt, args.mouth)
        shutil.copy2(export_path, onnx_path)

    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    env_state = (raw.get("infos") or {}).get("env_state") or {}
    counter = env_state.get("common_step_counter")

    register()
    cfg, _ = build(args.task, play=True)
    cfg.scene.num_envs = N_ENVS
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        with torch.inference_mode():
            x = collect_observations(env)
            actor = load_runner_and_actor(args.task, env, ckpt)
            assert list(actor.obs_groups) == ["actor"], actor.obs_groups
            torch_out = actor({"actor": x}).detach().cpu().numpy()
        weights_ok, n_compared, bad_keys = actor_weights_match(actor, raw)
    finally:
        env.close()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    outp = session.get_outputs()[0]
    in_dims, out_dims = list(inp.shape), list(outp.shape)
    input_ok = len(in_dims) == 2 and in_dims[1] == OBS_DIM and (not isinstance(in_dims[0], int) or in_dims[0] == 1)
    output_ok = len(out_dims) == 2 and out_dims[1] == ACTION_DIM
    # The export is fixed to batch 1, so run row by row. This also works for a dynamic batch.
    onnx_out = np.concatenate(
        [session.run(None, {inp.name: x[i:i + 1].numpy()})[0] for i in range(N_OBS)]
    )
    finite_ok = bool(np.isfinite(onnx_out).all() and np.isfinite(torch_out).all())
    max_abs_diff = float(np.max(np.abs(onnx_out - torch_out)))

    model = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in model.metadata_props}
    layout_ok = meta.get("layout") == EXPECTED_LAYOUT
    task_ok = meta.get("task_id") == args.task
    ckpt_sha = sha256(ckpt)
    sha_ok = meta.get("checkpoint_sha256") == ckpt_sha
    mouth_ok = args.mouth is None or meta.get("mouth") == args.mouth

    checks = {
        "max_abs_diff_below_tolerance": max_abs_diff < TOLERANCE,
        "input_shape_B_65": input_ok,
        "output_shape_B_15": output_ok,
        "outputs_finite": finite_ok,
        "layout_mouth_v1": layout_ok,
        "task_id_matches": task_ok,
        "checkpoint_sha256_matches_metadata": sha_ok,
        "mouth_matches_flag": mouth_ok,
        "actor_weights_match_file": weights_ok,
    }
    passed = all(checks.values())

    record = {
        "checkpoint": str(ckpt),
        "sha256": ckpt_sha,
        "iter": raw.get("iter"),
        "common_step_counter": counter,
        "onnx": str(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "max_abs_diff": max_abs_diff,
        "metadata": meta,
        "pass": passed,
        "checks": checks,
        "onnx_input": {"name": inp.name, "shape": [str(d) for d in in_dims]},
        "onnx_output": {"name": outp.name, "shape": [str(d) for d in out_dims]},
        "n_obs": N_OBS,
        "actor_tensors_compared": n_compared,
        "actor_tensors_mismatched": bad_keys,
    }
    report = out / f"{args.task}.verify.json"
    report.write_text(json.dumps(record, indent=2) + "\n")
    print(f"max_abs_diff={max_abs_diff:.3e} pass={passed} -> {report}")
    if not passed:
        print("failed checks:", [k for k, v in checks.items() if not v])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
