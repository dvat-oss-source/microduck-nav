"""Measure training speed for 1 to 3 parallel training processes on one GPU.

    python -m training.pc.bench --label NAME --out DIR --iters 100 --warmup 20 \\
        --model task=turn_fast,envs=4096,seed=1,fused=0,fp16=0,compile=0 [--model ...]

Results go to DIR/NAME/: result.json, samples.csv, model<i>.log, curve_<i>.csv and
one working directory model<i>/ per model. DIR/gpu_hours.csv gets one line per run.
Exit code: 0 the setup is ok, 1 it was rejected or failed, 2 it did not start.
This script does not take the GPU lock. Standard library only.
"""

import argparse
import collections
import csv
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback

NAV_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PYTHON = "/root/microduck/microduck_rl/.venv/bin/python"

STEPS_PER_ENV = 24
ENDLESS = 1_000_000  # --agent.max-iterations and save interval when the harness does the stopping
DEFAULT_SAVE_INTERVAL = 50
SWITCHES = {"fused": "DUCK_PPO_FUSED", "fp16": "DUCK_PPO_FP16", "compile": "DUCK_PPO_COMPILE"}

VRAM_REJECT_FREE_MIB = 512
RAM_STOP_AVAILABLE_MIB = 300
SHARED_GROWTH_LIMIT_MIB = 200
SWAP_GROWTH_LIMIT_MIB = 500
VRAM_STABLE_MIB = 50
SMI_MAX_FAILURES = 10

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
END_RE = re.compile(r"^\s*ETA:")
FIELD_RES = {
    "total_steps": re.compile(r"^\s*Total steps:\s*(\d+)"),
    "collect_s": re.compile(r"^\s*Collection time:\s*([\d.]+)s"),
    "learn_s": re.compile(r"^\s*Learning time:\s*([\d.]+)s"),
    "iter_s": re.compile(r"^\s*Iteration time:\s*([\d.]+)s"),
    "reward": re.compile(r"^\s*Mean reward:\s*(\S+)"),
    "ep_len": re.compile(r"^\s*Mean episode length:\s*(\S+)"),
}
NONFINITE_RE = re.compile(
    r"^\s*(Mean reward|Mean [\w ]+ loss|Mean action std|Episode_Reward/[^:]+):\s*[-+]?(nan|inf)\s*$", re.I)
OOM_RE = re.compile(r"out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|"
                    r"Failed to allocate .* on device 'cuda", re.I)

SMI_FIELDS = ("vram_used_mib", "vram_free_mib", "gpu_util_pct", "temp_c", "power_w", "clock_mhz")
SMI_QUERY = "memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm"

# Kills the process groups it was told about if the harness dies without cleaning up
# (SIGKILL, kernel OOM killer): its stdin then closes.
WATCHDOG_SRC = """
import os, signal, sys
for name in ("SIGINT", "SIGTERM", "SIGHUP"):
    signal.signal(getattr(signal, name), signal.SIG_IGN)
groups = []
for line in sys.stdin:
    if line.strip() == "done":
        sys.exit(0)
    groups.append(int(line))
for pgid in groups:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
"""


class StartError(Exception):
    """The run must not start."""


def find_tool(name, fallback):
    if os.sep in name:
        return name if os.path.exists(name) else None
    return shutil.which(name) or (fallback if os.path.exists(fallback) else None)


def parse_model(text):
    model = {"seed": 1, "fused": 0, "fp16": 0, "compile": 0}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or key not in ("task", "envs", "seed", *SWITCHES):
            raise argparse.ArgumentTypeError("bad --model item %r" % item)
        try:
            model[key] = value.strip() if key == "task" else int(value)
        except ValueError:
            raise argparse.ArgumentTypeError("--model %s needs an integer, got %r" % (key, value))
    if not model.get("task") or model.get("envs", 0) < 1:
        raise argparse.ArgumentTypeError("--model needs task= and envs=")
    if any(model[k] not in (0, 1) for k in SWITCHES):
        raise argparse.ArgumentTypeError("fused, fp16 and compile must be 0 or 1")
    return model


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python -m training.pc.bench", description=__doc__.splitlines()[0])
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--model", type=parse_model, action="append", required=True)
    p.add_argument("--python", default=DEFAULT_PYTHON)
    p.add_argument("--train-to-end", action="store_true")
    p.add_argument("--save-interval", type=int)
    p.add_argument("--baseline-limit-mib", type=int, default=1500)
    p.add_argument("--max-seconds", type=float, default=2400)
    p.add_argument("--budget-hours", type=float, default=5)
    p.add_argument("--min-free-mib", type=int, default=VRAM_REJECT_FREE_MIB,
                   help="reject below this free VRAM; below half of it, stop")
    p.add_argument("--nvidia-smi", default="nvidia-smi")
    p.add_argument("--powershell", default="powershell.exe", help="'none' turns shared memory sampling off")
    p.add_argument("--meminfo", default="/proc/meminfo")
    p.add_argument("--sample-s", type=float, default=1.0)
    p.add_argument("--settle-iters", type=int, default=5)
    p.add_argument("--settle-s", type=float, default=20.0)
    p.add_argument("--grace-s", type=float, default=30.0)
    p.add_argument("--shared-wait-s", type=float, default=20.0)
    args = p.parse_args(argv)
    if len(args.model) > 3:
        p.error("at most 3 --model values")
    if not 1 <= args.warmup < args.iters:
        p.error("need 1 <= --warmup < --iters")
    return args


def train_command(args, model):
    if args.train_to_end:
        iters = args.iters
        save = args.save_interval or DEFAULT_SAVE_INTERVAL
    else:
        iters = ENDLESS
        save = ENDLESS if len(args.model) > 1 else (args.save_interval or ENDLESS)
    return [args.python, "-m", "training.launch", model["task"],
            "--env.scene.num-envs", str(model["envs"]),
            "--agent.max-iterations", str(iters),
            "--agent.save-interval", str(save),
            "--agent.logger", "tensorboard",
            "--agent.seed", str(model["seed"])]


def train_env(model):
    env = {
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONPATH": NAV_ROOT,
        "DUCK_BANK": os.path.join(NAV_ROOT, "training", "banks", "walk.npz"),
        "MUJOCO_GL": "egl",
        "PYTHONUNBUFFERED": "1",
    }
    env.update({name: str(model[key]) for key, name in SWITCHES.items()})
    return env


def finite_or_none(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class LogParser:
    """Turns the rsl_rl console blocks into one record per completed iteration."""

    def __init__(self):
        self.records = []
        self.current = None
        self.nan_line = None
        self.oom_line = None

    def feed(self, line, now):
        line = ANSI_RE.sub("", line).rstrip("\r\n")
        if self.oom_line is None and OOM_RE.search(line):
            self.oom_line = line.strip()[:300]
        if self.nan_line is None and NONFINITE_RE.match(line):
            self.nan_line = line.strip()[:300]
        head = ITER_RE.search(line)
        if head:
            self.close()
            self.current = {"iteration": int(head.group(1)), "t": now}
        elif self.current is not None:
            if END_RE.match(line):
                self.close()
                return
            for key, regex in FIELD_RES.items():
                match = regex.match(line)
                if match and key not in self.current:
                    self.current[key] = finite_or_none(match.group(1))

    def close(self):
        if self.current is not None:
            self.records.append(self.current)
            self.current = None


def window_stats(records, envs, start, end):
    """Speed of one model from the iterations it completed inside [start, end].

    The first completion in the window is the time anchor, so the rate covers
    only whole iterations.
    """
    inside = [r for r in records if start <= r["t"] <= end]
    counted = inside[1:]
    seconds = inside[-1]["t"] - inside[0]["t"] if counted else 0.0

    def median(key):
        values = [r[key] for r in counted if r.get(key) is not None]
        return statistics.median(values) if values else None

    return {
        "iterations": len(counted),
        "seconds": seconds,
        "steps_per_s": len(counted) * envs * STEPS_PER_ENV / seconds if seconds > 0 else None,
        "median_collection_s": median("collect_s"),
        "median_learning_s": median("learn_s"),
        "median_iteration_s": median("iter_s"),
    }


def measurement_window(last_records, warmup, iters):
    """(start, end) times from the last-started model's completed iterations."""
    start = last_records[warmup - 1]["t"] if len(last_records) >= warmup else None
    end = last_records[iters - 1]["t"] if len(last_records) >= iters else None
    return start, end


class Child:
    def __init__(self, index, model, cmd, run_dir, watchdog):
        self.index = index
        self.model = model
        self.cmd = cmd
        self.env = train_env(model)
        self.cwd = os.path.join(run_dir, "model%d" % index)
        self.log_path = os.path.join(run_dir, "model%d.log" % index)
        self.watchdog = watchdog
        self.parser = LogParser()
        self.proc = None
        self.reader = None
        self.peak_rss_mib = None
        self.started_at = None
        self.exit_code = None  # as seen while running, not after our stop

    def start(self, clock):
        os.makedirs(self.cwd, exist_ok=True)
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=dict(os.environ, **self.env),
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.watchdog.add(self.proc.pid)
        self.started_at = clock()
        self.reader = threading.Thread(target=self._read, args=(clock,), daemon=True)
        self.reader.start()

    def _read(self, clock):
        with open(self.log_path, "wb") as log:
            for raw in iter(self.proc.stdout.readline, b""):
                now = clock()
                log.write(raw)
                log.flush()
                self.parser.feed(raw.decode("utf-8", errors="replace"), now)
        self.parser.close()


def signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):  # macOS: EPERM for a group of zombies
        pass


def group_alive(pid):
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def stop_children(children, grace_s):
    live = [c for c in children if c.proc is not None]
    for child in live:
        signal_group(child.proc.pid, signal.SIGINT)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        # poll() first: it reaps the leader, or the group would look alive for ever.
        if all(c.proc.poll() is not None and not group_alive(c.proc.pid) for c in live):
            break
        time.sleep(0.1)
    for child in live:
        signal_group(child.proc.pid, signal.SIGKILL)
    for child in live:
        child.proc.wait()
        child.reader.join(timeout=10)
        if not child.reader.is_alive():
            child.proc.stdout.close()


class Watchdog:
    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-I", "-S", "-c", WATCHDOG_SRC],
                                     stdin=subprocess.PIPE, start_new_session=True)

    def _send(self, text):
        try:
            self.proc.stdin.write(text.encode() + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def add(self, pgid):
        self._send(str(pgid))

    def disarm(self):
        self._send("done")
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


class SharedMemory:
    """One long-running PowerShell that prints the Windows shared GPU memory use."""

    def __init__(self, path, max_seconds, watchdog):
        self.value_mib = None
        self.proc = None
        exe = None if path == "none" else find_tool(
            path, "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
        if exe is None:
            return
        # -MaxSamples ends the Windows process even if killing the WSL side does not.
        script = ("Get-Counter -Counter '\\GPU Adapter Memory(*)\\Shared Usage' -SampleInterval 1 "
                  "-MaxSamples %d | ForEach-Object { $s = ($_.CounterSamples | Measure-Object "
                  "-Property CookedValue -Sum).Sum; [Console]::Out.WriteLine('SHARED ' + [int64]$s); "
                  "[Console]::Out.Flush() }" % (int(max_seconds) + 120))
        try:
            self.proc = subprocess.Popen([exe, "-NoProfile", "-NonInteractive", "-Command", script],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            return
        watchdog.add(self.proc.pid)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for raw in iter(self.proc.stdout.readline, b""):
            parts = raw.split()
            if len(parts) == 2 and parts[0] == b"SHARED" and parts[1].isdigit():
                self.value_mib = int(parts[1]) / (1 << 20)
        self.value_mib = None

    def stop(self):
        if self.proc is not None:
            signal_group(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
            self.reader.join(timeout=5)
            if not self.reader.is_alive():
                self.proc.stdout.close()


def query_gpu(nvidia_smi):
    try:
        done = subprocess.run([nvidia_smi, "--query-gpu=" + SMI_QUERY, "--format=csv,noheader,nounits",
                               "-i", "0"], capture_output=True, text=True, timeout=10, check=True)
        values = [finite_or_none(v) for v in done.stdout.strip().splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    if len(values) != len(SMI_FIELDS) or values[0] is None or values[1] is None:
        return None
    return dict(zip(SMI_FIELDS, values))


def query_ram(meminfo):
    try:
        with open(meminfo) as handle:
            kib = {line.split(":")[0]: int(line.split()[1]) for line in handle if len(line.split()) > 1}
        return {
            "ram_used_mib": (kib["MemTotal"] - kib["MemAvailable"]) / 1024,
            "ram_available_mib": kib["MemAvailable"] / 1024,
            "swap_used_mib": (kib["SwapTotal"] - kib["SwapFree"]) / 1024,
            "swap_free_mib": kib["SwapFree"] / 1024,
        }
    except (OSError, KeyError, ValueError):
        return dict.fromkeys(("ram_used_mib", "ram_available_mib", "swap_used_mib", "swap_free_mib"))


def process_table():
    """[(process group, resident KiB)] from /proc, or from ps where there is no /proc."""
    if os.path.isdir("/proc/self"):
        page_kib = os.sysconf("SC_PAGE_SIZE") / 1024
        rows = []
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/stat" % name) as handle:
                    fields = handle.read().rsplit(")", 1)[1].split()
                rows.append((int(fields[2]), int(fields[21]) * page_kib))
            except (OSError, IndexError, ValueError):
                continue
        return rows
    try:
        out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True, timeout=10).stdout
        return [(int(a), float(b)) for a, b in (line.split() for line in out.splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def tree_rss_mib(children):
    total = collections.Counter()
    for pgrp, kib in process_table():
        total[pgrp] += kib
    return [total[c.proc.pid] / 1024 if c.proc is not None and c.proc.pid in total else None
            for c in children]


def budget_used_s(path):
    if not os.path.exists(path):
        return 0.0
    with open(path, newline="") as handle:
        try:
            return sum(float(row["seconds"]) for row in csv.DictReader(handle))
        except (KeyError, TypeError, ValueError):
            raise StartError("cannot read the seconds column of %s" % path)


def append_gpu_hours(path, label, start, end):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["label", "start", "end", "seconds"])
        stamp = lambda t: time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))
        writer.writerow([label, stamp(start), stamp(end), "%.1f" % (end - start)])


class Bench:
    def __init__(self, args, run_dir):
        self.args = args
        self.run_dir = run_dir
        self.reasons = []
        self.stopped_by = None
        self.signal_name = None
        self.children = []
        self.peaks = {}
        self.vram_free_min = None
        self.baseline = {"vram_used_mib": None, "shared_mib": None, "swap_used_mib": None}
        self.shared_seen = False
        self.window_swap_mib = None  # swap use when the measurement window starts
        self.smi_failures = 0
        self.gpu_started = None  # wall time of the first training process
        self._wall0 = time.time()
        self._mono0 = time.monotonic()

    def clock(self):
        return self._wall0 + (time.monotonic() - self._mono0)

    def reject(self, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)
            print("[bench] rejected: " + reason, flush=True)

    def on_signal(self, number, _frame):
        self.signal_name = signal.Signals(number).name

    # ---- run

    def run(self):
        args = self.args
        smi = find_tool(args.nvidia_smi, "/usr/lib/wsl/lib/nvidia-smi")
        first = query_gpu(smi) if smi else None
        if first is None:
            raise StartError("nvidia-smi query failed (%s)" % args.nvidia_smi)
        self.baseline["vram_used_mib"] = first["vram_used_mib"]
        if first["vram_used_mib"] > args.baseline_limit_mib:
            raise StartError("GPU already uses %d MiB, the limit is %d MiB"
                             % (first["vram_used_mib"], args.baseline_limit_mib))
        watchdog = Watchdog()
        shared = None
        try:
            shared = SharedMemory(args.powershell, args.max_seconds, watchdog)
            self._wait_for_shared(shared)
            self.baseline["shared_mib"] = shared.value_mib
            self.baseline["swap_used_mib"] = query_ram(args.meminfo)["swap_used_mib"]
            self.children = [Child(i, m, train_command(args, m), self.run_dir, watchdog)
                             for i, m in enumerate(args.model)]
            self._loop(smi, shared)
        finally:
            try:
                stop_children(self.children, args.grace_s)
                if shared is not None:
                    shared.stop()
            finally:
                watchdog.disarm()
        # Lines that were still in the pipe when the processes stopped.
        self._check_logs()

    def _wait_for_shared(self, shared):
        deadline = time.monotonic() + self.args.shared_wait_s
        while (shared.proc is not None and shared.value_mib is None and shared.proc.poll() is None
               and time.monotonic() < deadline and not self.signal_name):
            time.sleep(0.05)

    def _check_logs(self):
        for child in self.children:
            if child.parser.oom_line:
                self.reject("model %d: CUDA out of memory: %s" % (child.index, child.parser.oom_line))
            if child.parser.nan_line:
                self.reject("model %d: non-finite value in the log: %s" % (child.index, child.parser.nan_line))

    def _loop(self, smi, shared):
        args = self.args
        vram_history = collections.deque()
        columns = ["time", "elapsed_s", "vram_used_mib", "vram_free_mib", "gpu_util_pct", "temp_c",
                   "power_w", "clock_mhz", "ram_used_mib", "ram_available_mib", "swap_used_mib",
                   "shared_mib"] + ["rss_model%d_mib" % i for i in range(len(args.model))]
        started = 0
        with open(os.path.join(self.run_dir, "samples.csv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, columns, extrasaction="ignore")
            writer.writeheader()
            while True:
                tick = time.monotonic()
                if self.signal_name:
                    self.stopped_by = "signal"
                    self.reject("stopped by " + self.signal_name)
                    return
                if tick - self._mono0 > args.max_seconds:
                    self.stopped_by = "max_seconds"
                    self.reject("--max-seconds %g is over" % args.max_seconds)
                    return
                if started == 0:
                    self.gpu_started = self.clock()
                    self.children[0].start(self.clock)
                    started = 1

                sample = self._sample(smi, shared, started)
                writer.writerow(sample)
                handle.flush()
                if self._check_limits(sample) or self._check_processes():
                    return

                if sample["vram_used_mib"] is not None:
                    vram_history.append((tick, sample["vram_used_mib"]))
                if started < len(self.children) and self._settled(self.children[started - 1], vram_history, tick):
                    self.children[started].start(self.clock)
                    started += 1
                    vram_history.clear()

                if self._finished(started):
                    return
                time.sleep(max(0.0, args.sample_s - (time.monotonic() - tick)))

    def _sample(self, smi, shared, started):
        gpu = query_gpu(smi)
        self.smi_failures = 0 if gpu else self.smi_failures + 1
        gpu = gpu or dict.fromkeys(SMI_FIELDS)
        now = self.clock()
        sample = {"time": "%.3f" % now, "elapsed_s": round(time.monotonic() - self._mono0, 1)}
        sample.update(gpu)
        sample.update(query_ram(self.args.meminfo))
        sample["shared_mib"] = shared.value_mib
        for child, rss in zip(self.children[:started], tree_rss_mib(self.children[:started])):
            sample["rss_model%d_mib" % child.index] = rss
            if rss is not None:
                child.peak_rss_mib = max(child.peak_rss_mib or 0.0, rss)
        for key in ("vram_used_mib", "gpu_util_pct", "temp_c", "power_w", "clock_mhz",
                    "ram_used_mib", "swap_used_mib", "shared_mib"):
            if sample[key] is not None:
                self.peaks[key] = max(self.peaks.get(key, sample[key]), sample[key])
        free = sample["vram_free_mib"]
        if free is not None:
            self.vram_free_min = free if self.vram_free_min is None else min(self.vram_free_min, free)
        return sample

    def _check_limits(self, sample):
        """Record rejections. True means every process must stop now."""
        free = sample["vram_free_mib"]
        available = sample["ram_available_mib"]
        if available is not None:
            available += sample["swap_free_mib"]  # setup needs a short host RAM peak
        swap, shared = sample["swap_used_mib"], sample["shared_mib"]
        minimum = self.args.min_free_mib
        if free is not None and free < minimum:
            self.reject("free VRAM below %d MiB" % minimum)
        if swap is not None and self.children and len(self.children[-1].parser.records) >= self.args.warmup:
            if self.window_swap_mib is None:
                self.window_swap_mib = swap
            if swap - self.window_swap_mib > SWAP_GROWTH_LIMIT_MIB:
                self.reject("swap grew more than %d MiB in the window" % SWAP_GROWTH_LIMIT_MIB)
        if shared is not None and self.baseline["shared_mib"] is not None:
            if shared - self.baseline["shared_mib"] > SHARED_GROWTH_LIMIT_MIB:
                self.reject("shared GPU memory grew more than %d MiB" % SHARED_GROWTH_LIMIT_MIB)
        if free is not None and free < minimum // 2:
            self.stopped_by = "vram_critical"
            self.reject("stopped: free VRAM below %d MiB" % (minimum // 2))
        elif available is not None and available < RAM_STOP_AVAILABLE_MIB:
            self.stopped_by = "ram_critical"
            self.reject("stopped: available RAM and swap below %d MiB" % RAM_STOP_AVAILABLE_MIB)
        elif self.smi_failures >= SMI_MAX_FAILURES:
            self.stopped_by = "nvidia_smi"
            self.reject("stopped: nvidia-smi failed %d times in a row, VRAM is not watched" % SMI_MAX_FAILURES)
        return self.stopped_by is not None

    def _check_processes(self):
        """True means the run cannot go on."""
        self._check_logs()
        if any(c.parser.oom_line for c in self.children):
            self.stopped_by = "oom"
            return True
        for child in self.children:
            if child.proc is None or child.exit_code is not None or child.proc.poll() is None:
                continue
            child.exit_code = child.proc.returncode
            child.reader.join(timeout=5)  # read its last blocks before judging
            done = len(child.parser.records)
            if self.args.train_to_end and child.exit_code == 0 and done >= self.args.iters:
                continue
            # An exit after the window has ended does not count against the setup.
            last = self.children[-1]
            if not self.args.train_to_end and len(last.parser.records) >= self.args.iters:
                continue
            self._check_logs()
            self.stopped_by = "process_exit"
            self.reject("model %d exited with code %s before the window ended (%d iterations done)"
                        % (child.index, child.exit_code, done))
            return True
        return False

    def _settled(self, child, history, now):
        args = self.args
        if len(child.parser.records) < args.settle_iters:
            return False
        while len(history) > 1 and history[1][0] <= now - args.settle_s:
            history.popleft()
        if not history or now - history[0][0] < args.settle_s:
            return False
        values = [v for _, v in history]
        return max(values) - min(values) < VRAM_STABLE_MIB

    def _finished(self, started):
        if started < len(self.children):
            return False
        if self.args.train_to_end:
            return all(c.exit_code is not None for c in self.children)
        return len(self.children[-1].parser.records) >= self.args.iters

    # ---- results

    def results(self):
        args = self.args
        start = end = None
        if self.children and self.children[-1].proc is not None:
            start, end = measurement_window(self.children[-1].parser.records, args.warmup, args.iters)
        models = []
        for child, model in zip(self.children or [None] * len(args.model), args.model):
            entry = {"task": model["task"], "envs": model["envs"], "seed": model["seed"],
                     "switches": {name: str(model[key]) for key, name in SWITCHES.items()},
                     "command": train_command(args, model), "env": train_env(model)}
            entry["shell_command"] = " ".join(shlex.quote(c) for c in entry["command"])
            if child is not None:
                records = child.parser.records
                entry.update(cwd=child.cwd, log=child.log_path, started_at=child.started_at,
                             iterations_completed=len(records), exit_code_while_running=child.exit_code,
                             final_exit_code=None if child.proc is None else child.proc.returncode,
                             peak_rss_mib=child.peak_rss_mib)
                if start is not None and end is not None:
                    entry["window"] = window_stats(records, model["envs"], start, end)
                    if entry["window"]["steps_per_s"] is None:
                        self.reject("model %d: fewer than 2 iterations in the window" % child.index)
                self._write_curve(child)
            models.append(entry)
        if (start is None or end is None) and not self.reasons:
            self.reject("the measurement window did not complete")
        rates = [m.get("window", {}).get("steps_per_s") for m in models]
        total = sum(rates) if all(r is not None for r in rates) else None
        early = []
        if args.train_to_end and start is not None and end is not None:
            early = [c.index for c in self.children[:-1]
                     if c.parser.records and c.parser.records[-1]["t"] < end]
        peaks = dict(self.peaks)
        peaks["vram_free_min_mib"] = self.vram_free_min
        for key, name in (("swap_used_mib", "swap_growth_mib"), ("shared_mib", "shared_growth_mib")):
            peaks[name] = (peaks[key] - self.baseline[key]
                           if key in peaks and self.baseline[key] is not None else None)
        peaks.setdefault("shared_mib", None)
        return {
            "models": models,
            "total_steps_per_s": total,
            "window": {"start": start, "end": end,
                       "seconds": None if start is None or end is None else end - start,
                       "warmup": args.warmup, "iters": args.iters,
                       # train-to-end only: these finished first, so the others ran with less load.
                       "models_finished_inside_window": early},
            "baseline": self.baseline,
            "peak": peaks,
            "stopped_by": self.stopped_by,
        }

    def _write_curve(self, child):
        with open(os.path.join(self.run_dir, "curve_%d.csv" % child.index), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["iteration", "total_steps", "time", "reward", "episode_length"])
            for r in child.parser.records:
                total = r.get("total_steps")
                if total is None:
                    total = (r["iteration"] + 1) * child.model["envs"] * STEPS_PER_ENV
                writer.writerow([r["iteration"], int(total), "%.3f" % r["t"], r.get("reward"), r.get("ep_len")])


def write_json(path, data):
    with open(path + ".tmp", "w") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(path + ".tmp", path)


def main(argv=None):
    args = parse_args(argv)
    out = os.path.abspath(args.out)
    run_dir = os.path.join(out, args.label)
    result_path = os.path.join(run_dir, "result.json")
    if os.path.exists(result_path):
        print("[bench] %s exists. Use a new --label." % result_path, file=sys.stderr)
        return 2
    os.makedirs(run_dir, exist_ok=True)
    args.python = os.path.abspath(args.python) if os.sep in args.python else args.python

    bench = Bench(args, run_dir)
    hours = os.path.join(out, "gpu_hours.csv")
    previous = {}
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous[number] = signal.signal(number, bench.on_signal)
    error = None
    code = 1
    try:
        try:
            used = budget_used_s(hours)
            if used + args.max_seconds > args.budget_hours * 3600:
                raise StartError("budget: %.0f s used + %.0f s for this run is above %.2f h"
                                 % (used, args.max_seconds, args.budget_hours))
            bench.run()
        except StartError as exc:
            error = str(exc)
            code = 2
            bench.reject(error)
        except Exception:
            error = traceback.format_exc()
            bench.reject("harness error: " + error.strip().splitlines()[-1])
        try:
            data = bench.results()
        except Exception:
            data = {}
            error = traceback.format_exc()
            bench.reject("harness error in the results: " + error.strip().splitlines()[-1])
        end = bench.clock()
        data.update({
            "label": args.label,
            "ok": not bench.reasons,
            "reason": "; ".join(bench.reasons) or None,
            "reasons": bench.reasons,
            "error": error,
            "argv": sys.argv[1:] if argv is None else list(argv),
            "train_to_end": args.train_to_end,
            "started_at": bench._wall0,
            "ended_at": end,
            "wall_s": end - bench._wall0,
        })
        try:
            write_json(result_path, data)
        finally:
            if bench.gpu_started is not None:
                append_gpu_hours(hours, args.label, bench._wall0, end)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    if not bench.reasons:
        code = 0
    print("[bench] %s: ok=%s total_steps_per_s=%s %s"
          % (args.label, data["ok"], data.get("total_steps_per_s"), result_path), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
