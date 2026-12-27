"""Mirror completed C12 checkpoint files from one Colab runtime to the Mac."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

SESSION = "microduck-c12"
CLI = str(Path.home() / ".local/bin/colab")
REMOTE = "/content/microduck-c12/out"
DEST = Path(__file__).resolve().parents[1] / "runs/colab-c12"
QUERY = r"""
from pathlib import Path
import hashlib, json, time, re
base = Path("/content/microduck-c12/out")
state = json.loads((base / "job_report.json").read_text())
files = {}
for item in base.rglob("model_*.pt"):
    if item.parent.name == "c09" or time.time() - item.stat().st_mtime < 5 and state["status"] != "done":
        continue
    files[str(item.relative_to(base))] = hashlib.sha256(item.read_bytes()).hexdigest()
logs = {}
for item in (base / "logs").glob("*.txt"):
    tail = item.read_text(errors="replace")[-12000:]
    progress = re.findall(r"Learning iteration\s+(\d+/\d+)",tail)
    logs[item.name] = progress[-1] if progress else tail[-120:]
    if state["status"] in ("done","failed"):
        files[str(item.relative_to(base))] = hashlib.sha256(item.read_bytes()).hexdigest()
print("MIRROR_JSON " + json.dumps([state, files, logs]))
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    result = subprocess.run([CLI, "exec", "-s", SESSION, "--timeout", "100"],
                            input=QUERY, text=True, capture_output=True, timeout=145, check=True)
    line = next(s for s in result.stdout.splitlines() if s.startswith("MIRROR_JSON "))
    state, files, logs = json.loads(line.removeprefix("MIRROR_JSON "))
    if state["spec"] != json.loads(Path(__file__).with_name("c12.json").read_text()):
        raise ValueError("Unexpected Colab run")
    print(time.ctime(), state["status"], state["slots"], logs, flush=True)
    for name, obj in [("job_report.json", state), ("progress.json", logs)]:
        tmp = DEST / (name + ".part")
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(DEST / name)
    for name, checksum in sorted(files.items(), key=lambda pair: int(Path(pair[0]).stem.split("_")[-1])
                                 if pair[0].endswith(".pt") else -1, reverse=True):
        path = DEST / name
        if not path.resolve().is_relative_to(DEST) or not re.fullmatch(r"[A-Za-z0-9_./-]+", name):
            raise ValueError("Invalid output path")
        if path.exists() and digest(path) == checksum:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        subprocess.run([CLI, "download", "-s", SESSION, REMOTE + "/" + name, str(tmp)],
                       check=True, timeout=180)
        if digest(tmp) != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
        tmp.replace(path)
        print("verified", name, checksum, flush=True)
    return state["status"] in ("done", "failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        until = time.time() + 5 * 3600
        failures = 0
        while time.time() < until:
            try:
                if collect() or not args.watch:
                    break
                failures = 0
            except (subprocess.SubprocessError, StopIteration, ValueError) as error:
                failures += 1
                if not args.watch or failures >= 5:
                    raise
                print(time.ctime(), type(error).__name__, "retry", failures, flush=True)
            time.sleep(180)
