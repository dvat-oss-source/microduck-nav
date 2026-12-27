"""Fetch a completed private training chunk, check provenance, export and evaluate locally.

Run from microduck-nav with the sibling simulator Python. This never submits jobs
or promotes a policy. Repeat with --offline to check already downloaded results.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

from . import ops


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(module, *args):
    subprocess.run([sys.executable, "-m", "training." + module, *map(str, args)],
                   cwd=ops.NAV_ROOT, check=True)


def final_checkpoint(sub, step):
    task = step["task"]
    require(step["exit_code"] == 0 and not step["error"], f"{task} failed: {step['error']}")
    outputs = [c for c in step["checkpoints"] if not c["input"]]
    require(outputs, f"{task}: no new checkpoints")
    last = max(outputs, key=lambda c: c["iter"])
    require(last["iter"] == step["last_iteration"], f"{task}: missing final save")
    name = "out/" + last["path"]
    saved = next(c for c in sub["checkpoints"] if c["file"] == name)
    require(saved["loadable"] and saved["task"] == task and saved["iter"] == last["iter"],
            f"{task}: invalid checkpoint record")
    root = (ops.NAV_ROOT / sub["local_dir"]).resolve()
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.parts[len(root.parts):][:2] == ("out", task),
            f"{task}: invalid output path")
    require(ops.sha256_file(path) == saved["sha256"] == last["sha256"],
            f"{task}: remote and local checkpoint hashes disagree")
    return path, saved


def evaluate(sub, step):
    ckpt, saved = final_checkpoint(sub, step)
    task = saved["task"]
    tag = sub["label"].split("-")[0]
    if sub["version"] != 1:
        tag += f"_v{sub['version']}"
    dest = ops.RUNS_DIR / "exports" / task / f"{tag}_{ckpt.stem}"
    model = dest / f"{task}.onnx"
    verification = dest / f"{task}.verify.json"
    if not verification.exists():
        require(not model.exists(), f"Inspect partial export {model}")
        run("verify_export", task, ckpt, "--out", dest)
    check = ops.read_json(verification)
    digest = ops.sha256_file(model)
    require(check["pass"] and check["sha256"] == saved["sha256"]
            and check["onnx_sha256"] == digest, f"{task}: export mismatch")
    report = ops.NAV_ROOT / "reports" / "eval" / f"{task}_{tag}.json"
    if not report.exists():
        run("evaluate", task, model, "--out", report)
    result = ops.read_json(report)
    require(result["onnx_sha256"] == digest and result["task"] == task
            and not result["training_seed_included"], f"{task}: evaluation mismatch")
    common = result["aggregate"]["common"]
    print(f"{task} {ckpt.name} parity {check['max_abs_diff']:.2g}, "
          f"falls {common['falls']}/{common['episodes']}, {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    os.environ["DUCK_BANK"] = str(ops.WALK_NPZ)
    if not args.offline:
        run("kaggle.ops", "status", args.label)
    sub = ops.latest_submission(ops.load_manifest(), args.label)
    require(sub and sub["status"] == "complete", f"{args.label} has not completed")
    if not sub["checkpoints"] and not args.offline:
        run("kaggle.ops", "fetch", args.label)
        sub = ops.latest_submission(ops.load_manifest(), args.label)
    job = ops.read_json(ops.NAV_ROOT / sub["local_dir"] / "out/job_report.json")
    require(job["label"] == args.label and job["spec"] == sub["spec"], "Wrong job output")
    require(job["env"]["cuda_available"] and [g["name"] for g in job["env"]["gpus"]]
            == ["Tesla T4", "Tesla T4"], "Unexpected accelerator allocation")
    steps = [s for s in job["steps"] if s["kind"] == "train"]
    expected = {(s["gpu"], t["task"]) for s in sub["spec"]["slots"]
                for t in s["steps"] if t["kind"] == "train"}
    require(len(steps) == 2 and {s["gpu"] for s in steps} == {0, 1}
            and {(s["gpu"], s["task"]) for s in steps} == expected, "Expected two training slots")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate, sub, step) for step in steps]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
