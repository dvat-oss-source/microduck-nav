"""Colab VM half of the relay. col sends this file through `colab exec` with one call added."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def start(root):
    root = Path(root)
    with tarfile.open(root / "bundle.tar") as bundle:
        bundle.extractall(root, filter="data")
    env = dict(os.environ, JOB_INPUT_SRC=str(root / "input"), JOB_CKPT_SRC=str(root / "ckpt"),
               JOB_OUT=str(root / "out"), JOB_WORK=str(root / "work"))
    env.pop("MPLBACKEND", None)  # the notebook backend does not exist in the training venv
    with open(root / "job.log", "ab") as log:
        # A new session: the job continues when the CLI disconnects.
        child = subprocess.Popen([sys.executable, str(root / "job.py"), str(root / "spec.json")],
                                 env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (root / "pid").write_text(str(child.pid))
    print("RELAY " + json.dumps({"pid": child.pid}))


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def report(root):
    root, out = Path(root), Path(root) / "out"
    running = alive(int((root / "pid").read_text()))
    try:
        job = json.loads((out / "job_report.json").read_text())
    except (FileNotFoundError, ValueError):
        job = {}
    state = job.get("status")
    if state not in ("done", "failed"):
        state = "running" if running else "failed"
    ended = state != "running"
    slots = job.get("slots")
    if state == "done" and any(s.get("error") for s in job.get("steps", [])):
        state = "failed"
    files = {}
    for path in sorted(out.rglob("*")):
        # While the job runs, skip a file that may be half written. Logs change all the time.
        if path.is_file() and (ended or path.suffix != ".txt" and time.time() - path.stat().st_mtime > 5):
            files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if ended:
        files["job.log"] = hashlib.sha256((root / "job.log").read_bytes()).hexdigest()
    tail = (root / "job.log").read_text(errors="replace")[-800:]
    print("RELAY " + json.dumps({"state": state, "slots": slots, "files": files, "tail": tail}))
