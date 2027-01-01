"""Runs on the Colab VM: time N trainings at once in the venv that job.py built.

Send this file through `colab exec` with one call added. Results go to out/bench/NAME.json.
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

LINES = {"sps": r"Steps per second:\s+(\d+)", "collect_s": r"Collection time:\s+([\d.]+)",
         "learn_s": r"Learning time:\s+([\d.]+)", "iter_s": r"Iteration time:\s+([\d.]+)"}


def meminfo():
    words = Path("/proc/meminfo").read_text().split()
    return {k: int(words[words.index(k + ":") + 1]) // 1024 for k in ("MemTotal", "MemAvailable")}


def smi(field):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])


def run(root, name, num_envs, copies=1, fast="110", iterations=8, task="turn_fast", timeout=420):
    """fast: the values of DUCK_PPO_FUSED, DUCK_PPO_COMPILE and DUCK_PPO_FP16."""
    root, out = Path(root), Path(root) / "out" / "bench"
    nav, cache = root / "work" / "nav", root / "work" / "cache"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(nav), MUJOCO_GL="egl",
               PYTHONUNBUFFERED="1", DUCK_BANK=str(root / "input" / "walk.npz"),
               WARP_CACHE_PATH=str(cache / "warp"), XDG_CACHE_HOME=str(cache / "xdg"),
               **{f"DUCK_PPO_{k}": v for k, v in zip(("FUSED", "COMPILE", "FP16"), fast)})
    env.pop("MPLBACKEND", None)
    out.mkdir(parents=True, exist_ok=True)
    start, before = time.time(), meminfo()
    low_ram, peak_vram, procs = [before["MemAvailable"]], [0], []
    for i in range(copies):
        cwd = root / "work" / "bench" / f"{name}_{i}"
        shutil.rmtree(cwd, ignore_errors=True)
        cwd.mkdir(parents=True)
        cmd = [str(root / "work/microduck_rl/.venv/bin/python"), "-m", "training.launch", task,
               "--env.scene.num-envs", str(num_envs), "--agent.max-iterations", str(iterations),
               "--agent.save-interval", str(iterations), "--agent.logger", "tensorboard",
               "--agent.seed", str(i + 1)]
        with open(out / f"{name}_{i}.txt", "w") as log:
            procs.append(subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs) and time.time() - start < timeout:
        low_ram[0] = min(low_ram[0], meminfo()["MemAvailable"])
        peak_vram[0] = max(peak_vram[0], smi("memory.used"))
        time.sleep(1)
    codes = []
    for p in procs:
        if p.poll() is None:
            p.kill()
        codes.append(p.wait())
    runs = []
    for i in range(copies):
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", (out / f"{name}_{i}.txt").read_text(errors="replace"))
        found = {k: [float(x) for x in re.findall(p, text)] for k, p in LINES.items()}
        # The first two updates hold the warm-up and the compile.
        row = {k: statistics.median(v[2:] or v) if v else None for k, v in found.items()}
        row.update(updates=len(found["sps"]), first_iter_s=(found["iter_s"] or [None])[0],
                   exit_code=codes[i], tail="" if codes[i] == 0 else text[-600:])
        runs.append(row)
    result = {"name": name, "task": task, "num_envs": num_envs, "copies": copies,
              "fused_compile_fp16": fast, "wall_s": round(time.time() - start, 1),
              "ram_total_mib": before["MemTotal"], "ram_free_before_mib": before["MemAvailable"],
              "ram_peak_used_mib": before["MemAvailable"] - low_ram[0],
              "vram_total_mib": smi("memory.total"), "vram_peak_mib": peak_vram[0],
              "sps_total": sum(r["sps"] or 0 for r in runs), "runs": runs}
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))
    print("BENCH " + json.dumps(result), flush=True)
