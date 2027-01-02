"""PC-only training telemetry. Read each changed log and retain one small status file."""

import argparse
import ast
import fcntl
import json
import math
import os
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUEUE = HERE / "repair.queue"
STATE = HERE / "quarters.json"
STUDENT = "multi_skill_distilled"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HEADER = re.compile(r"Learning iteration\s+(\d+)\s*/\s*\d+")
STUDENT_ROW = re.compile(r"^(\d+)\s+(\S+)\s+(\{.*\})$")
METRICS = {
    "Mean reward", "Mean episode length", "Mean value loss", "Mean action std",
    "Episode_Reward/feet_grounded", "Episode_Reward/gesture", "Episode_Reward/anchor",
    "Episode_Reward/carry_tracking", "Episode_Reward/hold_position", "Episode_Reward/still",
    "Episode_Reward/head_impact_penalty", "Episode_Reward/net_yaw_exact",
}


def milestones(start: int, total: int, student: bool = False) -> list[int]:
    return [start + math.ceil(total * q / 4) - int(not student) for q in range(1, 5)]


def parse_log(text: str, student: bool = False) -> dict[int, dict[str, float]]:
    rows = {}
    iteration = None
    for line in ANSI.sub("", text.rpartition("\n")[0]).splitlines():
        if student:
            match = STUDENT_ROW.match(line.strip())
            if match:
                try:
                    errors = ast.literal_eval(match[3])
                    rows[int(match[1])] = dict(loss=float(match[2]), **{
                        k: float(v) for k, v in errors.items()
                    })
                except (ValueError, SyntaxError, TypeError, AttributeError):
                    continue
            continue
        header = HEADER.search(line)
        if header:
            iteration = int(header[1])
            continue
        name, sep, value = line.strip().partition(":")
        if iteration is not None and sep and (
            name in METRICS or name.startswith("Episode_Termination/")
        ):
            try:
                number = float(value.strip())
            except ValueError:
                continue
            rows.setdefault(iteration, {})[name] = number
    return rows


def summarize(rows, start, total, student):
    result = {}
    lo = start + int(student)
    for quarter, end in enumerate(milestones(start, total, student), 1):
        if end not in rows:
            lo = end + 1
            continue
        window = [rows[i] for i in range(lo, end + 1) if i in rows]
        values = {}
        alerts = []
        for key in sorted(set().union(*window)):
            samples = [r[key] for r in window if key in r]
            if not all(map(math.isfinite, samples)):
                alerts.append("nonfinite " + key)
            elif key.endswith("/nan_state") and max(samples) > 0:
                alerts.append("nan_state termination")
            else:
                values[key] = round(sum(samples) / len(samples), 7)
        if len(window) != end - lo + 1:
            alerts.append("missing iterations")
        result[str(quarter * 25)] = dict(index=end, mean=values, alerts=alerts)
        lo = end + 1
    return result


def read_status(cache):
    jobs = {}
    prefix = HERE.parents[1].name + "_"
    for line in QUEUE.read_text().splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[2] != "train":
            continue
        task = fields[3]
        student = task == STUDENT
        if student:
            start, total = 200, 30  # wide_r4, repair.sh --epochs 230
            out = ROOT / "distill" / (prefix + task)
            log = out / "fit.log"
        else:
            start, total = map(int, fields[-2:])
            out = ROOT / "runs" / (prefix + task)
            log = out / "train.log"
        if not log.exists():
            jobs[task] = {"phase": "preparing" if out.exists() else "queued"}
            continue
        stat = log.stat()
        signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if cache.get(task, (None,))[0] != signature:
            raw = log.read_text(errors="replace")
            # Only complete log lines count. A write may be in progress.
            rows = parse_log(raw, student)
            latest = max(rows, default=start - int(not student))
            count = latest - start + int(not student)
            anomaly = bool(re.search(r"Traceback \(most recent call last\)|CUDA out of memory|(?:^|[:\s])(?:nan|[+-]?inf)(?=[,}\s]|$)",
                                     raw, re.IGNORECASE))
            cache[task] = signature, dict(
                completed=count, total=total, percent=round(100 * count / total, 1),
                quarters=summarize(rows, start, total, student), inspect_log=anomaly,
            )
        job = dict(cache[task][1])
        done = (out / ("distill_report.json" if student else "trained")).exists()
        job["phase"] = "trained" if done else (
            "check stall or failure" if time.time() - stat.st_mtime > 600 else "training"
        )
        if (out / "eval.log").exists():
            job["evaluation"] = str(out / "eval.log")
        jobs[task] = job
    qlog = Path(str(QUEUE) + ".log")
    lines = qlog.read_text(errors="replace").splitlines() if qlog.exists() else []
    return dict(jobs=jobs, queue=lines[-3:], errors=[
        s for s in lines if "END exit=" in s and not s.endswith("exit=0")
    ])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--status", action="store_true")
    args = cli.parse_args()
    cache = {}
    if args.status:
        print(json.dumps(read_status(cache), indent=2))
        return
    with (HERE / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        while True:
            status = read_status(cache)
            if status != previous:
                tmp = STATE.with_suffix(".tmp")
                tmp.write_text(json.dumps(status, indent=2) + "\n")
                os.replace(tmp, STATE)
                previous = status
            if status["queue"] and "QUEUE FINISHED" in status["queue"][-1]:
                break
            time.sleep(15)


if __name__ == "__main__":
    main()
