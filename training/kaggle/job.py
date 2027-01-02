"""MicroDuck remote job runner for Kaggle (pushed as run.py).

Interface: training/kaggle/SPEC.md. Only the standard library is imported at
top level. Training runs in child processes that use the simulator venv built
from the pinned uv.lock, one process per GPU.

Spec: the embedded JSON value, or the file in sys.argv[1] when the embedded
value is None (local dry runs). Local overrides: JOB_INPUT_SRC, JOB_CKPT_SRC,
JOB_DEMOS_SRC, JOB_OUT, JOB_WORK, JOB_VENV_PY, and JOB_SKIP_SETUP=1 to skip the uv steps.
"""

import hashlib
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
import tarfile
import threading
import time
import traceback

SPEC_JSON = None  # @SPEC@

DEADLINE_MARGIN_S = 900
KILL_GRACE_S = 60
SAMPLE_INTERVAL_S = 5.0
VRAM_FRACTION = 0.85
MIN_STEP_S = 120
AUTO_FALLBACK_ENVS = 4096
SMOKE_ENVS = 64
DISTILL_NAME = "multi_skill_distilled"  # output folder of the distill step
DISTILL_CKPT = "model_distilled.pt"  # fetch globs model_*.pt

T0 = time.time()
def _find_mount(default, marker):
    """Kaggle has mounted datasets at /kaggle/input/<slug> and at deeper paths; find the folder holding marker."""
    if os.path.exists(os.path.join(default, marker)) or not os.path.isdir("/kaggle/input"):
        return default
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        if dirpath.count(os.sep) > 6:
            dirnames[:] = []
            continue
        if marker in filenames and os.path.basename(dirpath).startswith(os.path.basename(default)):
            return dirpath
    return default


INPUT_SRC = os.path.abspath(os.environ.get("JOB_INPUT_SRC") or _find_mount("/kaggle/input/microduck-train-src", "SOURCE.json"))
CKPT_SRC = os.path.abspath(os.environ.get("JOB_CKPT_SRC") or _find_mount("/kaggle/input/microduck-ckpts", "ckpts.json"))
DEMOS_SRC = os.path.abspath(os.environ.get("JOB_DEMOS_SRC") or _find_mount("/kaggle/input/microduck-demos", "demos.json"))
OUT = os.path.abspath(os.environ.get("JOB_OUT", "/kaggle/working/out"))
WORK = os.path.abspath(os.environ.get("JOB_WORK", "/tmp/job"))
SKIP_SETUP = os.environ.get("JOB_SKIP_SETUP", "") == "1"
SIM_ROOT = os.path.join(WORK, "microduck_rl")
NAV_ROOT = os.path.join(WORK, "nav")
VENV_PY = os.environ.get("JOB_VENV_PY") or os.path.join(SIM_ROOT, ".venv", "bin", "python")
DUCK_BANK = os.path.join(INPUT_SRC, "walk.npz")
PROBE_PATH = os.path.join(WORK, "probe_env.py")
PREFLIGHT_PATH = os.path.join(WORK, "preflight.py")
CHECK_PATH = os.path.join(WORK, "check_resume.py")
UV = shutil.which("uv") or "/usr/local/bin/uv"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
SPS_RE = re.compile(r"Steps per second:\s+(\d+)")
MODEL_RE = re.compile(r"model_(\d+)\.pt")


PROBE_SRC = r'''
import importlib.metadata as md
import json
import sys

out = {"python": sys.version.split()[0]}
for key, dist in (("warp", "warp-lang"), ("mujoco", "mujoco"), ("mujoco_warp", "mujoco-warp"),
                  ("mjlab", "mjlab"), ("rsl_rl", "rsl-rl-lib")):
    try:
        out[key] = md.version(dist)
    except Exception:
        out[key] = None
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    out["torch_error"] = repr(exc)
print("ENV_JSON", flush=True)
print(json.dumps(out), flush=True)
'''


PREFLIGHT_SRC = r'''
import json
import os
import sys
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
import torch

RESULT = {"tasks": {}, "errors": []}


def emit(code):
    print("PREFLIGHT_JSON", flush=True)
    print(json.dumps(RESULT), flush=True)
    sys.exit(code)


RESULT["torch"] = torch.__version__
RESULT["torch_cuda"] = torch.version.cuda
RESULT["cuda_available"] = bool(torch.cuda.is_available())
if not RESULT["cuda_available"]:
    RESULT["errors"].append("torch.cuda.is_available() is False")
    emit(2)
RESULT["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
free_b, total_b = torch.cuda.mem_get_info(0)
RESULT["free_mib"] = free_b // (1 << 20)
RESULT["total_mib"] = total_b // (1 << 20)

try:
    import warp as wp
    wp.init()
    RESULT["warp_cuda_devices"] = [str(d) for d in wp.get_cuda_devices()]
except Exception:
    RESULT["errors"].append("warp: " + traceback.format_exc()[-1500:])

try:
    from training.tasks import build
    from mjlab.envs import ManagerBasedRlEnv
except Exception:
    RESULT["errors"].append("import: " + traceback.format_exc()[-3000:])
    emit(3)

for task in sys.argv[1:]:
    record = {"ok": False}
    env = None
    try:
        cfg, _ = build(task)
        cfg.scene.num_envs = 64
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        obs, _ = env.reset()
        actor = obs["actor"]
        record["actor_shape"] = list(actor.shape)
        record["device"] = str(actor.device)
        assert tuple(actor.shape) == (64, 65), "actor obs shape %s" % (tuple(actor.shape),)
        assert actor.device.type == "cuda", "actor obs on %s" % actor.device
        assert env.action_manager.total_action_dim == 15, "action dim"
        pos = env.scene["robot"].data.root_link_pos_w
        assert pos.device.type == "cuda", "robot data on %s" % pos.device
        for _ in range(20):
            actions = torch.rand(64, 15, device=actor.device) * 2.0 - 1.0
            obs, rew, *_ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all(), "non-finite actor obs"
            assert torch.isfinite(rew).all(), "non-finite reward"
        record["steps"] = 20
        record["ok"] = True
    except Exception:
        record["error"] = traceback.format_exc()[-3000:]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    RESULT["tasks"][task] = record

RESULT["ok"] = all(r["ok"] for r in RESULT["tasks"].values())
emit(0 if RESULT["ok"] else 1)
'''


CHECK_SRC = r'''
import json
import sys

import torch

NAMES = ("count", "mean", "var")


def values(tensor):
    return tensor.detach().cpu().flatten().tolist()


def summarize(data):
    infos = data.get("infos") or {}
    env_state = infos.get("env_state") or {}
    actor = data.get("actor_state_dict") or {}
    optimizer = data.get("optimizer_state_dict") or {}
    steps = []
    for state in (optimizer.get("state") or {}).values():
        step = state.get("step")
        if step is not None:
            steps.append(float(step.item() if torch.is_tensor(step) else step))
    normalizer = {}
    for name in NAMES:
        key = "obs_normalizer." + name
        if key in actor:
            tensor = actor[key]
            normalizer[name] = {"present": True, "shape": list(tensor.shape), "values": values(tensor)}
        else:
            normalizer[name] = {"present": False}
    return {
        "iter": data.get("iter"),
        "common_step_counter": env_state.get("common_step_counter"),
        "optimizer_state_present": bool(optimizer),
        "adam_params_with_state": len(steps),
        "adam_step_min": min(steps) if steps else None,
        "adam_step_max": max(steps) if steps else None,
        "actor_normalizer_keys": sorted(k for k in actor if "normalizer" in k),
        "normalizer": normalizer,
    }


def main():
    first = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    second = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    changed = {}
    for name in NAMES:
        key = "obs_normalizer." + name
        a = (first.get("actor_state_dict") or {}).get(key)
        b = (second.get("actor_state_dict") or {}).get(key)
        if a is None or b is None:
            changed[name] = None
        else:
            changed[name] = bool(a.shape != b.shape or not torch.equal(a, b))
    out = {"first": summarize(first), "second": summarize(second), "normalizer_changed": changed}
    print("RESUME_CHECK_JSON", flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
'''


class JobError(Exception):
    pass


REPORT_LOCK = threading.Lock()
REPORT = {
    "label": None,
    "spec": None,
    "source": None,
    "inputs": None,
    "env": {},
    "preflight": {},
    "steps": [],
    "slots": {},
    "status": "starting",
    "error": None,
    "paths": None,
    "started_at": T0,
    "updated_at": None,
}
STOP_AT = None


def log(message):
    print("[job %7.1fs] %s" % (time.time() - T0, message), flush=True)


def remaining():
    return STOP_AT - time.time()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path):
    return os.path.relpath(os.path.abspath(path), OUT)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_locked():
    REPORT["updated_at"] = time.time()
    ensure_dir(OUT)
    tmp = os.path.join(OUT, "job_report.json.tmp")
    with open(tmp, "w") as handle:
        handle.write(json.dumps(clean(REPORT), indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, os.path.join(OUT, "job_report.json"))


def write_report():
    with REPORT_LOCK:
        _write_locked()


def add_step(entry):
    with REPORT_LOCK:
        REPORT["steps"].append(entry)
        _write_locked()


def steps_recorded(slot_index):
    with REPORT_LOCK:
        return sum(1 for s in REPORT["steps"] if s.get("slot") == slot_index)


def set_slot(slot_index, **fields):
    with REPORT_LOCK:
        REPORT["slots"].setdefault(str(slot_index), {}).update(fields)
        _write_locked()


def set_status(status, error=None):
    with REPORT_LOCK:
        REPORT["status"] = status
        REPORT["error"] = error
        _write_locked()


def shell_join(cmd):
    return " ".join(shlex.quote(str(c)) for c in cmd)


def read_log(path):
    with open(path, "rb") as handle:
        text = handle.read().decode("utf-8", errors="replace")
    return ANSI_RE.sub("", text)


def parse_iterations(text):
    return [(int(a), int(b)) for a, b in ITER_RE.findall(text)]


def parse_sps(text):
    return [float(v) for v in SPS_RE.findall(text)]


def median_seconds(text, name):
    values = [float(v) for v in re.findall(name + r" time:\s+([\d.]+)s", text)]
    return statistics.median(values) if values else None


def host_used_mib():
    try:
        with open("/proc/meminfo") as handle:
            info = dict(line.split(":", 1) for line in handle)
        return (int(info["MemTotal"].split()[0]) - int(info["MemAvailable"].split()[0])) // 1024
    except Exception:
        return None


def parse_marker_json(text, marker):
    lines = [line.strip() for line in ANSI_RE.sub("", text).splitlines()]
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx] == marker:
            for nxt in lines[idx + 1:]:
                if nxt:
                    return json.loads(nxt)
            break
    raise JobError("no %s line followed by JSON in output" % marker)


def smi(field, gpu=None):
    cmd = ["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"]
    if gpu is not None:
        cmd += ["-i", str(gpu)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
    return done.stdout


def gpu_total_mib(gpu):
    try:
        return int(smi("memory.total", gpu).strip().splitlines()[0])
    except Exception:
        return None


class VramSampler(threading.Thread):
    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu = gpu
        self.peak = None
        self.peak_ram = None  # whole host, so it includes the other slots
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.sample()
            self._halt.wait(SAMPLE_INTERVAL_S)

    def sample(self):
        ram = host_used_mib()
        if ram is not None and (self.peak_ram is None or ram > self.peak_ram):
            self.peak_ram = ram
        try:
            used = int(smi("memory.used", self.gpu).strip().splitlines()[0])
        except Exception:
            return
        if self.peak is None or used > self.peak:
            self.peak = used

    def stop(self):
        self._halt.set()
        self.join(timeout=30)
        self.sample()


def _killpg(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def terminate(proc):
    _killpg(proc, signal.SIGINT)
    try:
        code = proc.wait(timeout=KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        _killpg(proc, signal.SIGKILL)
        code = proc.wait()
    _killpg(proc, signal.SIGKILL)
    return code


def run_child(cmd, cwd, env, log_path, gpu):
    ensure_dir(cwd)
    ensure_dir(os.path.dirname(log_path))
    sampler = VramSampler(gpu)
    ram_start = host_used_mib()
    sampler.start()
    started = time.time()
    timed_out = False
    code = None
    try:
        with open(log_path, "wb") as handle:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=max(1.0, remaining()))
            except subprocess.TimeoutExpired:
                timed_out = True
                log("stopping pid %d at the job deadline" % proc.pid)
                code = terminate(proc)
    finally:
        sampler.stop()
    return {
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": round(time.time() - started, 1),
        "peak_vram_mib": sampler.peak,
        "peak_ram_mib": sampler.peak_ram,
        "ram_start_mib": ram_start,
        "start_s": round(started - T0, 1),
        "text": read_log(log_path),
        "log": log_path,
    }


def cache_env():
    base = os.path.join(WORK, "cache")
    paths = {
        "UV_CACHE_DIR": os.path.join(base, "uv"),
        "XDG_CACHE_HOME": os.path.join(base, "xdg"),
        "WARP_CACHE_PATH": os.path.join(base, "warp"),
        "MPLCONFIGDIR": os.path.join(base, "mpl"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(base, "inductor"),
    }
    for path in paths.values():
        ensure_dir(path)
    env = dict(paths)
    env["UV_LINK_MODE"] = "copy"
    return env


def base_env():
    env = dict(os.environ)
    env.update(cache_env())
    return env


def child_env(gpu, plastic_gears):
    env = base_env()
    env.pop("MICRODUCK_PLASTIC_GEARS", None)
    if plastic_gears:
        env["MICRODUCK_PLASTIC_GEARS"] = "1"
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONPATH": NAV_ROOT,
        "DUCK_BANK": DUCK_BANK,
        "MUJOCO_GL": "egl",
        "PYTHONUNBUFFERED": "1",
    })
    return env


def run_setup(cmd, cwd, name):
    path = os.path.join(OUT, "logs", name)
    ensure_dir(os.path.dirname(path))
    log("setup: " + shell_join(cmd))
    with open(path, "wb") as handle:
        done = subprocess.run(cmd, cwd=cwd, env=base_env(), stdout=handle,
                              stderr=subprocess.STDOUT, timeout=max(1.0, remaining()))
    if done.returncode != 0:
        raise JobError("%s exited %d (see logs/%s)" % (shell_join(cmd), done.returncode, name))


def verify_inputs():
    source_path = os.path.join(INPUT_SRC, "SOURCE.json")
    if not os.path.isfile(source_path):
        raise JobError("missing %s" % source_path)
    with open(source_path) as handle:
        source = json.load(handle)
    files = source.get("files") or {}
    if "walk.npz" not in files:
        raise JobError("SOURCE.json has no sha256 entry for walk.npz")
    checks = {}
    for name, want in sorted(files.items()):
        path = os.path.join(INPUT_SRC, name)
        if os.path.isfile(path):
            got = sha256_file(path)
            if got != want:
                raise JobError("sha256 mismatch for %s: got %s, SOURCE.json has %s" % (name, got, want))
            checks[name] = "sha256 ok"
        elif name.endswith(".tar.gz") and os.path.isdir(os.path.join(INPUT_SRC, name[:-len(".tar.gz")])):
            checks[name] = "already extracted by the platform (not hashed)"
        else:
            raise JobError("missing input %s" % name)
    nav_archive = os.path.join(INPUT_SRC, "nav_training.tar.gz")
    if source.get("nav_tree_sha256") and os.path.isfile(nav_archive):
        got = sha256_file(nav_archive)
        if got != source["nav_tree_sha256"]:
            raise JobError("nav_training.tar.gz sha256 %s != nav_tree_sha256" % got)
    return source, checks


def materialize(stem, dst):
    archive = os.path.join(INPUT_SRC, stem + ".tar.gz")
    folder = os.path.join(INPUT_SRC, stem)
    if os.path.isfile(archive):
        os.makedirs(dst)
        with tarfile.open(archive, "r:gz") as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dst, filter="data")
            else:
                tar.extractall(dst)
        return "archive"
    if os.path.isdir(folder):
        shutil.copytree(folder, dst)
        return "directory"
    raise JobError("missing %s.tar.gz or %s/" % (stem, stem))


def stage_sources():
    for path in (SIM_ROOT, NAV_ROOT):
        shutil.rmtree(path, ignore_errors=True)
    ensure_dir(WORK)
    modes = {
        "microduck_rl": materialize("microduck_rl", SIM_ROOT),
        "nav_training": materialize("nav_training", NAV_ROOT),
    }
    for need in (os.path.join(SIM_ROOT, "pyproject.toml"), os.path.join(SIM_ROOT, "uv.lock"),
                 os.path.join(NAV_ROOT, "training", "__init__.py")):
        if not os.path.isfile(need):
            raise JobError("staged source lacks %s" % need)
    return modes


def write_helper_scripts():
    for path, src in ((PROBE_PATH, PROBE_SRC), (PREFLIGHT_PATH, PREFLIGHT_SRC), (CHECK_PATH, CHECK_SRC)):
        with open(path, "w") as handle:
            handle.write(src.lstrip("\n"))


def probe_env():
    env = {"job_python": sys.version.split()[0]}
    try:
        gpus = []
        for line in smi("name,memory.total").strip().splitlines():
            name, total = [part.strip() for part in line.rsplit(",", 1)]
            gpus.append({"name": name, "total_mib": int(total)})
        env["gpus"] = gpus
    except Exception as exc:
        env["gpus"] = []
        env["gpus_error"] = repr(exc)
    if SKIP_SETUP or not os.path.isfile(VENV_PY):
        env["probe"] = "skipped (no simulator venv)"
        return env
    try:
        done = subprocess.run([VENV_PY, PROBE_PATH], cwd=WORK, env=base_env(), capture_output=True,
                              text=True, timeout=max(60.0, remaining()))
        env.update(parse_marker_json(done.stdout, "ENV_JSON"))
    except Exception as exc:
        env["probe_error"] = "%s: %s" % (type(exc).__name__, exc)
    return env


def run_preflight(slot_index, gpu, tasks, plastic):
    rec = {"gpu": gpu, "tasks": tasks, "ok": False, "exit_code": None, "error": None, "stdout_file": None}
    if not os.path.isfile(VENV_PY):
        rec["error"] = "no simulator venv"
    else:
        log_path = os.path.join(OUT, "logs", "preflight_gpu%d_s%d.txt" % (gpu, slot_index))
        res = run_child([VENV_PY, PREFLIGHT_PATH] + tasks, ensure_dir(os.path.join(WORK, "preflight_gpu%d_s%d" % (gpu, slot_index))),
                        child_env(gpu, plastic), log_path, gpu)
        rec["exit_code"] = res["exit_code"]
        rec["wall_s"] = res["wall_s"]
        rec["stdout_file"] = rel(log_path)
        try:
            result = parse_marker_json(res["text"], "PREFLIGHT_JSON")
            rec["result"] = result
            task_results = result.get("tasks") or {}
            failing = [t for t in tasks if not (task_results.get(t) or {}).get("ok")]
            if res["timed_out"]:
                rec["error"] = "preflight stopped at the job deadline"
            elif res["exit_code"] != 0:
                rec["error"] = "preflight exit code %s" % res["exit_code"]
            elif failing:
                rec["error"] = "preflight tasks failed: " + ", ".join(failing)
        except (JobError, ValueError) as exc:
            rec["error"] = "no preflight result: %s" % exc
    rec["ok"] = rec["error"] is None
    with REPORT_LOCK:
        REPORT["preflight"]["gpu%d" % gpu] = rec
        _write_locked()
    return rec["ok"], rec["error"]


def train_cmd(task, num_envs, max_iterations, save_interval, seed, resume_args=(), extra=()):
    return [VENV_PY, "-m", "training.launch", task,
            "--env.scene.num-envs", str(int(num_envs)),
            "--agent.max-iterations", str(int(max_iterations)),
            "--agent.save-interval", str(int(save_interval)),
            "--agent.logger", "tensorboard",
            "--agent.seed", str(int(seed)),
            *resume_args, *extra]  # no --gpu-ids: tyro 1.x cannot parse it; CUDA_VISIBLE_DEVICES pins the slot GPU and mjlab defaults to [0]


def resume_args_for(run, ckpt):
    return ["--agent.resume", "True",
            "--agent.load-run", "^%s$" % re.escape(run),
            "--agent.load-checkpoint", "^%s$" % re.escape(ckpt)]


def parse_ckpt_name(task, name):
    prefix = task + "__"
    if not name.startswith(prefix):
        raise JobError("resume file %s does not start with %s" % (name, prefix))
    rest = name[len(prefix):]
    if "__" not in rest:
        raise JobError("resume file %s is not <task>__<run>__model_<N>.pt" % name)
    run, ckpt = rest.rsplit("__", 1)
    if not run or not MODEL_RE.fullmatch(ckpt):
        raise JobError("resume file %s is not <task>__<run>__model_<N>.pt" % name)
    return run, ckpt


def stage_resume(task, cwd, src, run, ckpt):
    if not os.path.isfile(src):
        raise JobError("resume checkpoint not found: %s" % src)
    dst = os.path.join(ensure_dir(os.path.join(cwd, "logs", "rsl_rl", task, run)), ckpt)
    copied = True
    if os.path.exists(dst) and os.path.samefile(src, dst):
        copied = False
    else:
        shutil.copy2(src, dst)
    info = {"run": run, "checkpoint": ckpt, "source": os.path.basename(src), "copied": copied, "path": rel(dst)}
    return info, dst


def newest_run(run_root):
    runs = sorted(d for d in os.listdir(run_root)
                  if os.path.isdir(os.path.join(run_root, d)) and d != "wandb_checkpoints")
    if not runs:
        raise JobError("no run directory in %s" % run_root)
    return runs[-1]


def newest_checkpoint(run_dir):
    found = []
    for name in os.listdir(run_dir):
        match = MODEL_RE.fullmatch(name)
        if match:
            found.append((int(match.group(1)), name))
    if not found:
        raise JobError("no model_<N>.pt in %s" % run_dir)
    return max(found)


def list_checkpoints(cwd, input_paths=()):
    if not os.path.isdir(cwd):
        return []
    inputs = {os.path.abspath(p) for p in input_paths}
    found = []
    for root, _, names in os.walk(cwd):
        for name in names:
            match = MODEL_RE.fullmatch(name)
            if not match:
                continue
            path = os.path.abspath(os.path.join(root, name))
            found.append({"path": rel(path), "iter": int(match.group(1)),
                          "sha256": sha256_file(path), "input": path in inputs})
    return sorted(found, key=lambda c: c["path"])


def failure_reason(res, iters):
    if res["timed_out"]:
        return "stopped at the job deadline"
    if res["exit_code"] != 0:
        return "exit code %s" % res["exit_code"]
    if not iters:
        return "no 'Learning iteration' line in stdout"
    return None


def make_entry(sc, kind, task, index, cmd, res, error, ckpts, extra=None):
    iters = parse_iterations(res["text"])
    sps = parse_sps(res["text"])
    entry = {
        "slot": sc.slot,
        "gpu": sc.gpu,
        "kind": kind,
        "task": task,
        "step_index": index,
        "cmd": cmd,
        "exit_code": res["exit_code"],
        "wall_s": res["wall_s"],
        "stdout_file": rel(res["log"]),
        "last_iteration": iters[-1][0] if iters else None,
        "steps_per_s": statistics.median(sps) if sps else None,
        "peak_vram_mib": res["peak_vram_mib"],
        "peak_ram_mib": res.get("peak_ram_mib"),
        "ram_start_mib": res.get("ram_start_mib"),
        "start_s": res.get("start_s"),
        "iteration_s": median_seconds(res["text"], "Iteration"),
        "collection_s": median_seconds(res["text"], "Collection"),
        "learning_s": median_seconds(res["text"], "Learning"),
        "checkpoints": ckpts,
        "error": error,
    }
    if extra:
        entry.update(extra)
    return entry


def run_step(sc, kind, task, index, cwd, cmd, log_name, with_ckpts=True, input_paths=(), extra=None):
    log_path = os.path.join(OUT, "logs", log_name)
    res = run_child(cmd, cwd, child_env(sc.gpu, sc.plastic), log_path, sc.gpu)
    error = failure_reason(res, parse_iterations(res["text"]))
    ckpts = list_checkpoints(cwd, input_paths) if with_ckpts else []
    return make_entry(sc, kind, task, index, shell_join(cmd), res, error, ckpts, extra)


def dir_suffix(slots, index):
    """Slots that train the same task need their own output folders."""
    tasks = lambda slot: {s.get("task") for s in slot.get("steps") or [] if s.get("task")}
    mine = tasks(slots[index])
    shared = any(mine & tasks(other) for i, other in enumerate(slots) if i != index)
    return "_s%d" % index if shared else ""


class SlotCtx:
    def __init__(self, slot, gpu, plastic, suffix=""):
        self.suffix = suffix
        self.slot = slot
        self.gpu = gpu
        self.plastic = plastic
        self.bench = {}
        self.total_mib = gpu_total_mib(gpu)

    def auto_num_envs(self):
        passed = sorted(n for n, rec in self.bench.items() if rec["passed"])
        if passed:
            return passed[-1], "largest bench size in this slot that passed"
        return AUTO_FALLBACK_ENVS, "no bench size in this slot passed; fallback"


def do_smoke(sc, step, index):
    task = step["task"]
    cwd = os.path.join(OUT, "smoke", task + sc.suffix)
    cmd = train_cmd(task, step.get("num_envs", SMOKE_ENVS), step.get("max_iterations", 5),
                    step.get("save_interval", 2), step.get("seed", 1))
    entry = run_step(sc, "smoke", task, index, cwd, cmd, "%d_%d_smoke_%s.txt" % (sc.slot, index, task))
    add_step(entry)
    return entry["error"]


def do_bench(sc, step, index):
    task = step["task"]
    iterations = int(step["iterations"])
    seed = int(step.get("seed", 1))
    error = None
    for raw in step["num_envs_list"]:
        n = int(raw)
        cwd = os.path.join(WORK, "bench", "s%d_%d_%s_n%d" % (sc.slot, index, task, n))
        shutil.rmtree(cwd, ignore_errors=True)
        cmd = train_cmd(task, n, iterations, iterations, seed)
        log_path = os.path.join(OUT, "logs", "%d_%d_bench_%s_n%d.txt" % (sc.slot, index, task, n))
        res = run_child(cmd, cwd, child_env(sc.gpu, sc.plastic), log_path, sc.gpu)
        shutil.rmtree(cwd, ignore_errors=True)
        err = failure_reason(res, parse_iterations(res["text"]))
        peak = res["peak_vram_mib"]
        limit = VRAM_FRACTION * sc.total_mib if sc.total_mib else None
        passed = err is None and peak is not None and limit is not None and peak <= limit
        sc.bench[n] = {"passed": passed, "peak_vram_mib": peak, "total_mib": sc.total_mib}
        entry = make_entry(sc, "bench", task, index, shell_join(cmd), res, err, [],
                           {"num_envs": n, "iterations": iterations, "passed": passed,
                            "vram_limit_mib": limit})
        add_step(entry)
        if err:
            error = "num_envs %d: %s" % (n, err)
            break
    return error


def do_resume_test(sc, step, index):
    task = step["task"]
    seed = int(step.get("seed", 1))
    base = os.path.join(OUT, "resume_test", task + sc.suffix)
    shutil.rmtree(base, ignore_errors=True)
    run_root = os.path.join(base, "logs", "rsl_rl", task)
    env = child_env(sc.gpu, sc.plastic)
    tag = "%d_%d_resume_test_%s" % (sc.slot, index, task)

    cmd1 = train_cmd(task, SMOKE_ENVS, 5, 2, seed)
    log1 = os.path.join(OUT, "logs", tag + "_smoke.txt")
    res1 = run_child(cmd1, base, env, log1, sc.gpu)
    err = failure_reason(res1, parse_iterations(res1["text"]))
    if err:
        entry = make_entry(sc, "resume_test", task, index, shell_join(cmd1), res1,
                           "smoke phase: " + err, list_checkpoints(base), {"resume_check": None})
        add_step(entry)
        return entry["error"]

    run1 = newest_run(run_root)
    n1, ckpt1 = newest_checkpoint(os.path.join(run_root, run1))
    src1 = os.path.join(run_root, run1, ckpt1)
    stage_resume(task, base, src1, run1, ckpt1)  # already in place: copy skipped

    cmd2 = train_cmd(task, SMOKE_ENVS, 3, 2, seed, resume_args_for(run1, ckpt1))
    log2 = os.path.join(OUT, "logs", tag + "_resume.txt")
    res2 = run_child(cmd2, base, env, log2, sc.gpu)
    iters2 = parse_iterations(res2["text"])
    first_logged = iters2[0][0] if iters2 else None
    error = failure_reason(res2, iters2)
    check = {
        "loaded_iter": n1,
        "checkpoint": rel(src1),
        "first_logged_iteration": first_logged,
        "first_logged_matches_loaded_iter": first_logged == n1,
        "resumed_run": None,
        "resumed_checkpoint": None,
        "check": None,
        "check_error": None,
    }
    if error is None:
        run2 = newest_run(run_root)
        if run2 == run1:
            error = "resumed process created no new run directory"
        else:
            _, ckpt2 = newest_checkpoint(os.path.join(run_root, run2))
            src2 = os.path.join(run_root, run2, ckpt2)
            check["resumed_run"] = run2
            check["resumed_checkpoint"] = rel(src2)
            res3 = run_child([VENV_PY, CHECK_PATH, src1, src2], base, env,
                             os.path.join(OUT, "logs", tag + "_check.txt"), sc.gpu)
            try:
                data = parse_marker_json(res3["text"], "RESUME_CHECK_JSON")
                check["check"] = data
                if res3["exit_code"] != 0:
                    check["check_error"] = "check exit code %s" % res3["exit_code"]
                elif (data.get("first") or {}).get("iter") != n1:
                    check["check_error"] = "loaded checkpoint reports iter != %d" % n1
            except (JobError, ValueError) as exc:
                check["check_error"] = "check output: %s" % exc
    if error is None and not check["first_logged_matches_loaded_iter"]:
        error = "first logged iteration %s != loaded iteration %d" % (first_logged, n1)
    if error is None:
        error = check["check_error"]
    peaks = [v for v in (res1["peak_vram_mib"], res2["peak_vram_mib"]) if v is not None]
    entry = make_entry(sc, "resume_test", task, index, shell_join(cmd2), res2, error,
                       list_checkpoints(base),
                       {"resume_check": check, "smoke_stdout_file": rel(log1),
                        "smoke_exit_code": res1["exit_code"],
                        "peak_vram_mib": max(peaks) if peaks else None})
    add_step(entry)
    return error


def do_train(sc, step, index):
    task = step["task"]
    raw_envs = step["num_envs"]
    if raw_envs == "auto":
        num_envs, why = sc.auto_num_envs()
    else:
        num_envs, why = int(raw_envs), "explicit"
    iterations = int(step["max_iterations"])
    save_interval = int(step["save_interval"])
    seed = int(step.get("seed", 1))
    extra_args = [str(a) for a in (step.get("extra_args") or [])]
    cwd = os.path.join(OUT, task + sc.suffix)
    resume_info = None
    resume_args = []
    input_paths = []
    if step.get("resume"):
        fname = step["resume"]["file"]
        run, ckpt = parse_ckpt_name(task, fname)
        resume_info, dst = stage_resume(task, cwd, os.path.join(CKPT_SRC, fname), run, ckpt)
        input_paths.append(dst)
        resume_args = resume_args_for(run, ckpt)
    cmd = train_cmd(task, num_envs, iterations, save_interval, seed, resume_args, extra_args)
    entry = run_step(sc, "train", task, index, cwd, cmd, "%d_%d_train_%s.txt" % (sc.slot, index, task),
                     input_paths=input_paths,
                     extra={"num_envs": num_envs, "num_envs_spec": raw_envs, "num_envs_reason": why,
                            "max_iterations": iterations, "save_interval": save_interval,
                            "seed": seed, "resume": resume_info})
    add_step(entry)
    return entry["error"]


def verify_demos():
    """Check demos.json and the sha256 of every demonstration file it lists."""
    index_path = os.path.join(DEMOS_SRC, "demos.json")
    if not os.path.isfile(index_path):
        raise JobError("missing %s" % index_path)
    with open(index_path) as handle:
        index = json.load(handle)
    order = index.get("order")
    files = index.get("files")
    if not isinstance(order, list) or not order or not isinstance(files, dict):
        raise JobError("demos.json needs a non-empty order list and a files object")
    needed = ["%s/%s.npz" % (split, skill) for skill in order for split in ("train", "heldout")]
    absent = [name for name in needed if name not in files]
    if absent:
        raise JobError("demos.json has no entry for %s" % ", ".join(absent))
    checks = {}
    for name, meta in sorted(files.items()):
        want = meta.get("sha256") if isinstance(meta, dict) else None
        if not isinstance(want, str):
            raise JobError("demos.json has no sha256 for %s" % name)
        path = os.path.join(DEMOS_SRC, name)
        if not os.path.isfile(path):
            raise JobError("missing demonstration file %s" % name)
        got = sha256_file(path)
        if got != want:
            raise JobError("sha256 mismatch for %s: got %s, demos.json has %s" % (name, got, want))
        checks[name] = "sha256 ok"
    return checks


def do_distill(sc, step, index):
    epochs = int(step["epochs"])
    if epochs < 1:
        raise JobError("distill epochs must be >= 1")
    extra_args = [str(a) for a in (step.get("extra_args") or [])]
    demo_checks = verify_demos()
    cwd = ensure_dir(os.path.join(OUT, DISTILL_NAME))
    ckpt = os.path.join(cwd, DISTILL_CKPT)
    resume_info = None
    resume_args = []
    if step.get("resume"):
        fname = step["resume"]["file"]
        src = os.path.join(CKPT_SRC, fname)
        if not os.path.isfile(src):
            raise JobError("resume checkpoint not found: %s" % src)
        shutil.copy2(src, ckpt)
        resume_info = {"source": fname, "path": rel(ckpt)}
        resume_args = ["--resume"]
    cmd = [VENV_PY, "-m", "training.distill", "fit",
           os.path.join(DEMOS_SRC, "train"), ckpt,
           "--heldout", os.path.join(DEMOS_SRC, "heldout"),
           "--epochs", str(epochs), "--device", "cuda", *resume_args, *extra_args]
    log_path = os.path.join(OUT, "logs", "%d_%d_distill.txt" % (sc.slot, index))
    res = run_child(cmd, cwd, child_env(sc.gpu, sc.plastic), log_path, sc.gpu)
    report_path = os.path.join(cwd, "distill_report.json")
    report = None
    error = None
    if res["timed_out"]:
        error = "stopped at the job deadline"
    elif res["exit_code"] != 0:
        error = "exit code %s" % res["exit_code"]
    elif not os.path.isfile(ckpt):
        error = "fit wrote no %s" % DISTILL_CKPT
    elif not os.path.isfile(report_path):
        error = "fit wrote no distill_report.json"
    else:
        try:
            with open(report_path) as handle:
                report = json.load(handle)
        except ValueError as exc:
            error = "distill_report.json: %s" % exc
    ckpts = []
    if os.path.isfile(ckpt):
        ckpts.append({"path": rel(ckpt), "iter": None, "sha256": sha256_file(ckpt), "input": False})
    entry = make_entry(sc, "distill", DISTILL_NAME, index, shell_join(cmd), res, error, ckpts,
                       {"epochs": epochs, "demos_files_verified": len(demo_checks),
                        "resume": resume_info, "distill_report": report})
    add_step(entry)
    return error


HANDLERS = {"smoke": do_smoke, "resume_test": do_resume_test, "bench": do_bench, "train": do_train,
            "distill": do_distill}


def run_preflight_tasks(steps):
    tasks = []
    for step in steps:
        task = step.get("task")
        if step.get("kind") == "distill":
            continue  # the distill step has no task: it is not a simulator env
        if task and task not in tasks:
            tasks.append(task)
    return tasks


def skip_entry(slot_index, gpu, kind, task, index, error):
    return {"slot": slot_index, "gpu": gpu, "kind": kind, "task": task, "step_index": index,
            "cmd": None, "exit_code": None, "wall_s": 0.0, "stdout_file": None,
            "last_iteration": None, "steps_per_s": None, "peak_vram_mib": None,
            "checkpoints": [], "error": error}


def run_slot(slot_index, slot, spec):
    gpu = int(slot["gpu"])
    steps = slot.get("steps") or []
    set_slot(slot_index, gpu=gpu, status="running", error=None)
    if not steps:
        set_slot(slot_index, status="empty")
        return
    sc = SlotCtx(slot_index, gpu, bool(spec.get("plastic_gears", False)),
                 dir_suffix(spec.get("slots") or [slot], slot_index if spec.get("slots") else 0))
    if spec.get("preflight"):
        ok, error = run_preflight(slot_index, gpu, run_preflight_tasks(steps), sc.plastic)
        if not ok:
            set_slot(slot_index, status="preflight failed", error=error)
            return
    for index, step in enumerate(steps):
        kind = step.get("kind")
        task = step.get("task")
        if remaining() < MIN_STEP_S:
            add_step(skip_entry(slot_index, gpu, kind, task, index, "not started: job deadline budget exhausted"))
            set_slot(slot_index, status="deadline", error="job deadline budget exhausted")
            return
        before = steps_recorded(slot_index)
        try:
            if kind not in HANDLERS:
                raise JobError("unknown step kind %r" % (kind,))
            error = HANDLERS[kind](sc, step, index)
        except Exception as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
            if steps_recorded(slot_index) == before:
                add_step(skip_entry(slot_index, gpu, kind, task, index, error))
        if error:
            # Preflight surveys can continue across unrelated tasks. A training
            # slot must stop if its smoke test fails.
            if kind == "bench" or (kind == "smoke" and spec.get("preflight")
                                   and not any(s["kind"] == "train" for s in steps[index+1:])):
                continue
            set_slot(slot_index, status="stopped", error="step %d (%s): %s" % (index, kind, error))
            return
    set_slot(slot_index, status="done")


def run_slot_guarded(slot_index, slot, spec, finished):
    """Run one slot: after slot "after" has finished, then "delay_s" seconds later."""
    try:
        if slot.get("after") is not None:
            finished[slot["after"]].wait()
        time.sleep(max(0.0, min(float(slot.get("delay_s") or 0), remaining())))
        run_slot(slot_index, slot, spec)
    except Exception:
        set_slot(slot_index, status="error", error=traceback.format_exc())
    finally:
        finished[slot_index].set()


def load_spec():
    if SPEC_JSON is not None:
        return json.loads(SPEC_JSON)
    if len(sys.argv) < 2:
        raise JobError("no embedded spec and no spec path given")
    with open(sys.argv[1]) as handle:
        return json.load(handle)


def validate_spec(spec):
    if not isinstance(spec.get("label"), str) or not spec["label"]:
        raise JobError("spec.label must be a non-empty string")
    if not isinstance(spec.get("deadline_s"), (int, float)):
        raise JobError("spec.deadline_s must be a number")
    slots = spec.get("slots")
    if not isinstance(slots, list) or not slots:
        raise JobError("spec.slots must be a non-empty list")
    for i, slot in enumerate(slots):
        gpu = slot.get("gpu")
        if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
            raise JobError("slot %d: gpu must be a non-negative integer" % i)
        after = slot.get("after")  # two slots may share a GPU
        if after is not None and (not isinstance(after, int) or not 0 <= after < i):
            raise JobError("slot %d: after must be the index of an earlier slot" % i)
        for j, step in enumerate(slot.get("steps") or []):
            kind = step.get("kind")
            if kind not in HANDLERS:
                raise JobError("slot %d step %d: unknown kind %r" % (i, j, kind))
            if kind == "distill" and (not isinstance(step.get("epochs"), int) or step["epochs"] < 1):
                raise JobError("slot %d step %d: distill needs integer epochs >= 1" % (i, j))
            if kind != "distill" and not step.get("task"):
                raise JobError("slot %d step %d: task missing" % (i, j))
            if kind == "bench" and not (step.get("num_envs_list") and step.get("iterations")):
                raise JobError("slot %d step %d: bench needs num_envs_list and iterations" % (i, j))
            if kind == "train" and any(step.get(k) is None for k in ("num_envs", "max_iterations", "save_interval")):
                raise JobError("slot %d step %d: train needs num_envs, max_iterations, save_interval" % (i, j))


def main():
    global STOP_AT
    spec = load_spec()
    validate_spec(spec)
    STOP_AT = T0 + float(spec["deadline_s"]) - DEADLINE_MARGIN_S
    ensure_dir(WORK)
    ensure_dir(OUT)
    ensure_dir(os.path.join(OUT, "logs"))
    with REPORT_LOCK:
        REPORT["label"] = spec["label"]
        REPORT["spec"] = spec
        REPORT["paths"] = {
            "input_src": INPUT_SRC, "ckpt_src": CKPT_SRC, "out": OUT, "work": WORK,
            "venv_python": VENV_PY, "duck_bank": DUCK_BANK, "skip_setup": SKIP_SETUP,
        }
    write_report()
    log("label %s; children stop %.0f s from now" % (spec["label"], remaining()))
    try:
        source, checks = verify_inputs()
        with REPORT_LOCK:
            REPORT["source"] = source
            REPORT["inputs"] = {"sha256": checks}
        staged = stage_sources()
        with REPORT_LOCK:
            REPORT["inputs"]["staged"] = staged
            _write_locked()
        write_helper_scripts()
        if SKIP_SETUP:
            log("JOB_SKIP_SETUP=1: uv steps skipped")
        else:
            run_setup([UV, "python", "install", "3.12"], WORK, "setup_uv_python.txt")
            run_setup([UV, "sync", "--frozen", "--python", "3.12"], SIM_ROOT, "setup_uv_sync.txt")
            if not os.path.isfile(VENV_PY):
                raise JobError("simulator venv python missing: %s" % VENV_PY)
        env_rec = probe_env()
        with REPORT_LOCK:
            REPORT["env"] = env_rec
            _write_locked()
    except Exception:
        set_status("failed", traceback.format_exc())
        log("setup failed; no steps were run")
        sys.exit(1)

    set_status("running")
    finished = [threading.Event() for _ in spec["slots"]]
    threads = [threading.Thread(target=run_slot_guarded, args=(i, slot, spec, finished), name="slot%d" % i)
               for i, slot in enumerate(spec["slots"])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    set_status("done")
    log("finished; report at %s" % os.path.join(OUT, "job_report.json"))


if __name__ == "__main__":
    main()
