"""Local Kaggle operations for the MicroDuck training pipeline.

Interface and layout: training/kaggle/SPEC.md. Run from anywhere:

    python -m training.kaggle.ops <command> [args]

Commands: stage-src, upload-src, stage-ckpt, upload-ckpt, stage-demos, upload-demos, push, status, fetch, logs.
Only the standard library is imported at load time; torch is imported by fetch.
All Kaggle resources are created private. The access token is never read here.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

NAV_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = NAV_ROOT / "training" / "kaggle"
# The relay (scratchpad/kag) runs this file from one worktree and trains the code of another.
SRC_ROOT = Path(os.environ.get("MICRODUCK_SRC_ROOT") or NAV_ROOT).resolve()
RUNS_DIR = Path(os.environ.get("MICRODUCK_RUNS_DIR") or NAV_ROOT / "training" / "runs")
BUILD_DIR = NAV_ROOT / "build" / "kaggle"
SRC_DIR = BUILD_DIR / "src"
CKPT_DIR = BUILD_DIR / "ckpts"
DEMOS_DIR = BUILD_DIR / "demos"
KERNELS_DIR = BUILD_DIR / "kernels"
LOGS_DIR = BUILD_DIR / "logs"
LOCK_PATH = BUILD_DIR / ".manifest.lock"
MANIFEST_PATH = KAGGLE_DIR / "manifest.json"
JOB_PATH = KAGGLE_DIR / "job.py"
WALK_NPZ = SRC_ROOT / "training" / "banks" / "walk.npz"

SIM_ROOT = Path(os.environ.get("MICRODUCK_RL_ROOT") or NAV_ROOT.parent / "microduck_rl")
SIM_COMMIT = "5cb94acc14fdaeca0e0e2b20e076b18761db0aaf"
WALK_SHA256 = "07c2adf0a6c884ad2618c460b7cea37c5e62545341b551d2a7c505be623e7153"

OWNER = "dylanvatanapradit"
ACCELERATOR = "NvidiaTeslaT4"
SESSION_LIMIT_S = 43200  # 12 h Kaggle session limit (SPEC.md)
SPEC_LINE = "SPEC_JSON = None  # @SPEC@"
NAV_ALLOW_FILES = (
    "training/__init__.py",
    "training/kaggle/__init__.py",
    "training/kaggle/job.py",
    "training/README.md",
    "training/banks/rest.npz",  # lie_down start states
)
SRC_FILES = ("microduck_rl.tar.gz", "nav_training.tar.gz", "walk.npz")
STEP_KINDS = {"smoke", "resume_test", "bench", "train", "distill"}
TERMINAL = {"complete", "error", "cancel_acknowledged"}
OUTDATED_WARNING = "Warning: Looks like you're using an outdated"
# rsl_rl 5.x checkpoint keys (SPEC.md / coordinator correction)
REQUIRED_CKPT_KEYS = ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter")
# training/distill.py save(): no "iter" key
DISTILL_CKPT_KEYS = ("order", "model", "optimizer", "epoch", "rng")
# the combined policy: walk plus 8 skills (grasp_v2 and grasp_v3 are left out)
DEMO_SKILLS = ("walk", "turn_fast", "kick_from_walk", "carry_walk", "pick_from_walk",
               "lie_down", "deep_squat", "bow_deep", "dance_steps")

DATASETS = {
    "src": {
        "dir": SRC_DIR,
        "id": f"{OWNER}/microduck-train-src",
        "title": "microduck-train-src",
        "description": "Private source snapshot for MicroDuck training kernels.",
        "index": "SOURCE.json",
    },
    "ckpt": {
        "dir": CKPT_DIR,
        "id": f"{OWNER}/microduck-ckpts",
        "title": "microduck-ckpts",
        "description": "Private checkpoints for resuming MicroDuck training.",
        "index": "ckpts.json",
    },
    "demos": {
        "dir": DEMOS_DIR,
        "id": f"{OWNER}/microduck-demos",
        "title": "microduck-demos",
        "description": "Private demonstrations for the MicroDuck distillation fit.",
        "index": "demos.json",
    },
}

STAGE_CMD = {
    "src": "stage-src",
    "ckpt": "stage-ckpt",
    "demos": "stage-demos TRAIN_DIR HELDOUT_DIR",
}


# ---------------------------------------------------------------- helpers

def die(msg: str) -> None:
    raise SystemExit(f"ops: error: {msg}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    """Path relative to the nav root when inside it, else the absolute path."""
    try:
        return path.relative_to(NAV_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write to a temp file in the same directory, fsync, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_json_loose(text: str) -> Any:
    """kaggle may print text before the JSON payload; decode the first object."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in output")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def kaggle(*args: str, check: bool = True, echo: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if echo:
        keep = [
            ln for ln in (res.stdout + res.stderr).splitlines()
            if not ln.startswith(OUTDATED_WARNING)
        ]
        if keep:
            print("\n".join(keep))
    if check and res.returncode != 0:
        die(f"kaggle {' '.join(args[:2])} failed with exit {res.returncode}")
    return res


def git(*args: str) -> str:
    res = subprocess.run(["git", "-C", str(SIM_ROOT), *args], capture_output=True, text=True)
    if res.returncode != 0:
        die(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def nav_head() -> str | None:
    res = subprocess.run(["git", "-C", str(SRC_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else None


def make_tar_gz(members: list[tuple[str, Path]]) -> bytes:
    """Deterministic .tar.gz (fixed mtime, owner and mode) so equal input gives equal bytes."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arcname, path in members:
                data = path.read_bytes()
                info = tarfile.TarInfo(arcname)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def nav_allowlist() -> list[str]:
    names = set(NAV_ALLOW_FILES)
    names.update(p.relative_to(SRC_ROOT).as_posix() for p in (SRC_ROOT / "training").glob("*.py"))
    names_sorted = sorted(names)
    missing = [n for n in names_sorted if not (SRC_ROOT / n).is_file()]
    if missing:
        die(f"allowlisted nav files missing: {missing}")
    return names_sorted


# ---------------------------------------------------------------- manifest

def load_manifest() -> dict:
    m = read_json(MANIFEST_PATH) if MANIFEST_PATH.exists() else {}
    m.setdefault("submissions", [])
    m.setdefault("datasets", {})
    return m


def save_manifest(m: dict) -> None:
    write_json(MANIFEST_PATH, m)


@contextlib.contextmanager
def manifest_lock() -> Iterator[None]:
    """Serialise manifest read-modify-write across concurrent agents."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def latest_submission(m: dict, label: str) -> dict | None:
    for sub in reversed(m["submissions"]):
        if sub["label"] == label:
            return sub
    return None


# ---------------------------------------------------------------- source dataset

def write_dataset_metadata(directory: Path, key: str) -> None:
    ds = DATASETS[key]
    write_json(directory / "dataset-metadata.json", {
        "id": ds["id"],
        "title": ds["title"],
        "description": ds["description"],
        "licenses": [{"name": "other"}],  # private; upstream code keeps its own licenses
        "isPrivate": True,
    })


def cmd_stage_src(_: argparse.Namespace) -> None:
    head = git("rev-parse", "HEAD").strip()
    if head != SIM_COMMIT:
        die(f"simulator HEAD {head} differs from pinned {SIM_COMMIT}")
    dirty = git("status", "--porcelain", "--", "src").strip()
    if dirty:
        die("simulator worktree has changes under src/; commit or stash first:\n" + dirty)
    if not WALK_NPZ.is_file() or sha256_file(WALK_NPZ) != WALK_SHA256:
        die(f"{rel(WALK_NPZ)} is missing or its sha256 differs from {WALK_SHA256}")

    nav_files = nav_allowlist()
    if SRC_DIR.exists():
        shutil.rmtree(SRC_DIR)
    SRC_DIR.mkdir(parents=True)

    archive = subprocess.run(
        ["git", "-C", str(SIM_ROOT), "archive", "--format=tar.gz", SIM_COMMIT],
        capture_output=True,
    )
    if archive.returncode != 0:
        die(f"git archive failed: {archive.stderr.decode(errors='replace').strip()}")
    (SRC_DIR / "microduck_rl.tar.gz").write_bytes(archive.stdout)

    (SRC_DIR / "nav_training.tar.gz").write_bytes(
        make_tar_gz([(n, SRC_ROOT / n) for n in nav_files]))
    shutil.copyfile(WALK_NPZ, SRC_DIR / "walk.npz")

    files = {n: sha256_file(SRC_DIR / n) for n in SRC_FILES}
    if files["walk.npz"] != WALK_SHA256:
        die("staged walk.npz hash mismatch")
    source = {
        "sim_commit": SIM_COMMIT,
        "nav_head": nav_head(),
        "nav_tree_sha256": files["nav_training.tar.gz"],
        "files": files,
    }
    write_json(SRC_DIR / "SOURCE.json", source)
    write_dataset_metadata(SRC_DIR, "src")

    print(f"staged {rel(SRC_DIR)}/")
    for n in SRC_FILES:
        print(f"  {n}  {sha256_file(SRC_DIR / n)}")
    print(f"  nav allowlist ({len(nav_files)} files): " + ", ".join(nav_files))
    print(f"  SOURCE.json: sim_commit={SIM_COMMIT} nav_head={source['nav_head']}")


def dataset_version(ds_id: str) -> int | None:
    res = kaggle("datasets", "status", ds_id, "--format", "json", check=False, echo=False)
    if res.returncode != 0:
        return None
    try:
        return int(parse_json_loose(res.stdout)["current_version_number"])
    except (ValueError, KeyError, TypeError):
        return None


def fingerprint(key: str, content: dict) -> Any:
    if key == "src":
        return {"sim_commit": content["sim_commit"],
                "nav_tree_sha256": content["nav_tree_sha256"],
                "files": content["files"]}
    return content


def cmd_upload(key: str, message: str | None) -> None:
    ds = DATASETS[key]
    d = ds["dir"]
    index_path = d / ds["index"]
    if not index_path.is_file() or not (d / "dataset-metadata.json").is_file():
        die(f"{rel(d)} is not staged; run {STAGE_CMD[key]} first")
    content = read_json(index_path)

    with manifest_lock():
        m = load_manifest()
        last = m["datasets"].get(key)
        if last and fingerprint(key, last["content"]) == fingerprint(key, content):
            print(f"{ds['id']}: staged content equals last upload (version {last.get('version')}); skipped")
            return
        if last is not None:
            exists = True
        else:
            exists = kaggle("datasets", "status", ds["id"], "--format", "json",
                            check=False, echo=False).returncode == 0
        # Kaggle skips subdirectories by default. Both demonstration splits are required.
        extra = ("--dir-mode", "zip") if key == "demos" else ()
        if exists:
            if message is None:
                if key == "src":
                    message = f"sim {content['sim_commit'][:12]} nav {content['nav_tree_sha256'][:12]}"
                elif key == "demos":
                    message = f"{len(content['files'])} demo files"
                else:
                    message = f"{len(content)} checkpoints"
            kaggle("datasets", "version", "-p", str(d), "-m", message, *extra)
        else:
            message = None
            kaggle("datasets", "create", "-p", str(d), *extra)
        version = dataset_version(ds["id"])
        if version is None:
            print(f"warning: could not read current version of {ds['id']}; recorded as null")
        m["datasets"][key] = {
            "id": ds["id"],
            "version": version,
            "uploaded_at": now_iso(),
            "message": message,
            "content": content,
        }
        save_manifest(m)
        print(f"{ds['id']}: uploaded (version {version}), recorded in manifest")


# ---------------------------------------------------------------- checkpoint dataset

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def cmd_stage_ckpt(args: argparse.Namespace) -> None:
    for label, value in (("task", args.task), ("run", args.run)):
        if not NAME_RE.fullmatch(value) or "__" in value:
            die(f"--{label} {value!r}: use letters, digits, '.', '_' or '-', no '__'")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    index_path = CKPT_DIR / "ckpts.json"
    index: dict[str, Any] = read_json(index_path) if index_path.exists() else {}

    for src_arg in args.files:
        src = Path(src_arg).expanduser().resolve()
        m = re.fullmatch(r"model_(\d+)\.pt", src.name)
        if not src.is_file() or not m:
            die(f"{src_arg}: expected an existing file named model_<N>.pt")
        it = int(m.group(1))
        name = f"{args.task}__{args.run}__model_{it}.pt"
        digest = sha256_file(src)
        dest = CKPT_DIR / name
        if dest.exists():
            if sha256_file(dest) != digest:
                die(f"{name} is already staged with different content")
        else:
            shutil.copyfile(src, dest)
            if sha256_file(dest) != digest:
                die(f"copy of {name} does not match its source hash")
        index[name] = {"task": args.task, "run": args.run, "iter": it, "sha256": digest}
        print(f"staged {name}  {digest}")

    index = {k: v for k, v in index.items() if (CKPT_DIR / k).is_file()}
    write_json(index_path, index)
    write_dataset_metadata(CKPT_DIR, "ckpt")
    print(f"{rel(CKPT_DIR)}/ now holds {len(index)} checkpoints")


# ---------------------------------------------------------------- demonstrations dataset

def demo_problem(path: Path, skill: str, np: Any) -> tuple[int | None, str | None]:
    """Return (frames, None) for a valid demonstration NPZ, else (None, reason)."""
    if not path.is_file():
        return None, "file not found"
    try:
        with np.load(path, allow_pickle=False) as npz:
            missing = [k for k in ("skill", "obs", "action") if k not in npz.files]
            if missing:
                return None, f"missing keys {missing}"
            label, obs, act = npz["skill"], npz["obs"], npz["action"]
    except Exception as exc:  # noqa: BLE001 - any read failure rejects the file
        return None, f"not a readable NPZ: {exc}"
    if label.shape != () or str(label) != skill:
        return None, f"skill key is {str(label)!r}, expected {skill!r}"
    if obs.ndim != 2 or obs.shape[1] != 65:
        return None, f"obs has shape {obs.shape}, expected [N, 65]"
    if act.ndim != 2 or act.shape[1] != 15:
        return None, f"action has shape {act.shape}, expected [N, 15]"
    if obs.shape[0] != act.shape[0] or obs.shape[0] < 1:
        return None, f"obs and action need the same N >= 1, got {obs.shape[0]} and {act.shape[0]}"
    if not (np.issubdtype(obs.dtype, np.floating) and np.issubdtype(act.dtype, np.floating)):
        return None, f"obs and action must be float arrays, got {obs.dtype} and {act.dtype}"
    if not (np.isfinite(obs).all() and np.isfinite(act).all()):
        return None, "obs or action has non-finite values"
    return int(obs.shape[0]), None


def cmd_stage_demos(args: argparse.Namespace) -> None:
    try:
        import numpy as np
    except ImportError:
        die("stage-demos needs numpy; run with the simulator venv "
            "(../microduck_rl/.venv/bin/python)")
    dirs = {"train": Path(args.train_dir).expanduser().resolve(),
            "heldout": Path(args.heldout_dir).expanduser().resolve()}
    problems: list[str] = []
    found: dict[str, tuple[Path, int]] = {}
    extras: dict[str, list[str]] = {}
    for split, folder in dirs.items():
        if not folder.is_dir():
            problems.append(f"{split}: {folder} is not a directory")
            continue
        extras[split] = sorted(p.name for p in folder.glob("*.npz") if p.stem not in DEMO_SKILLS)
        for skill in DEMO_SKILLS:
            src = folder / f"{skill}.npz"
            frames, problem = demo_problem(src, skill, np)
            if problem:
                problems.append(f"{split}/{skill}.npz: {problem}")
            else:
                found[f"{split}/{skill}.npz"] = (src, frames)
    if problems:
        die("demonstrations rejected, nothing staged:\n  " + "\n  ".join(problems))

    if DEMOS_DIR.exists():
        shutil.rmtree(DEMOS_DIR)
    files: dict[str, dict[str, Any]] = {}
    for key, (src, frames) in found.items():
        dst = DEMOS_DIR / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        files[key] = {"sha256": sha256_file(dst), "frames": frames}
    write_json(DEMOS_DIR / "demos.json", {"order": list(DEMO_SKILLS), "files": files})
    write_dataset_metadata(DEMOS_DIR, "demos")

    total = sum(meta["frames"] for meta in files.values())
    print(f"staged {rel(DEMOS_DIR)}/: {len(files)} files, {total} frames")
    for key, meta in files.items():
        print(f"  {key}  frames={meta['frames']}  {meta['sha256']}")
    for split, names in extras.items():
        if names:
            print(f"  ignored in {split}/ (not one of the 9 skills): {', '.join(names)}")


# ---------------------------------------------------------------- push

def validate_spec(spec: Any) -> None:
    if not isinstance(spec, dict):
        die("spec must be a JSON object")
    label = spec.get("label")
    if not isinstance(label, str) or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?", label):
        die(f"invalid label {label!r}: lowercase letters, digits, hyphens, max 40 chars")
    if not isinstance(spec.get("deadline_s"), int) or spec["deadline_s"] <= 0:
        die("deadline_s must be a positive integer")
    slots = spec.get("slots")
    if not isinstance(slots, list) or not slots:
        die("slots must be a non-empty list")
    for slot in slots:
        if not isinstance(slot, dict) or not isinstance(slot.get("gpu"), int) \
                or not isinstance(slot.get("steps"), list):
            die("each slot needs an integer gpu and a steps list")
        for step in slot["steps"]:
            if not isinstance(step, dict) or step.get("kind") not in STEP_KINDS:
                die(f"step kind must be one of {sorted(STEP_KINDS)}: {step!r}")
            resume = step.get("resume")
            if resume and not (isinstance(resume, dict) and isinstance(resume.get("file"), str)):
                die(f"resume must be {{'file': ...}}: {resume!r}")
            if step["kind"] == "distill" and not (isinstance(step.get("epochs"), int) and step["epochs"] >= 1):
                die(f"distill step needs an integer epochs >= 1: {step!r}")


def spec_has_distill(spec: dict) -> bool:
    return any(step.get("kind") == "distill" for slot in spec["slots"] for step in slot["steps"])


def spec_needs_ckpt(spec: dict) -> bool:
    return any(step.get("resume") for slot in spec["slots"] for step in slot["steps"])


def build_kernel_dir(spec: dict) -> Path:
    """Write build/kaggle/kernels/<label>/{run.py,kernel-metadata.json}."""
    if not JOB_PATH.is_file():
        die(f"{rel(JOB_PATH)} does not exist yet; it is written by another agent")
    lines = JOB_PATH.read_text(encoding="utf-8").split("\n")
    hits = [i for i, line in enumerate(lines) if line.rstrip() == SPEC_LINE]
    if len(hits) != 1:
        die(f"job.py must contain the line {SPEC_LINE!r} exactly once (found {len(hits)})")
    spec_json = json.dumps(spec, indent=2, ensure_ascii=True)
    if "'''" in spec_json or spec_json.endswith(("'", "\\")):
        die("spec JSON cannot be embedded in a raw triple-quoted string")
    lines[hits[0]] = f"SPEC_JSON = r'''{spec_json}'''"

    label = spec["label"]
    kdir = KERNELS_DIR / label
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    atomic_write_text(kdir / "run.py", "\n".join(lines))

    sources = [DATASETS["src"]["id"]]
    if spec_needs_ckpt(spec):
        sources.append(DATASETS["ckpt"]["id"])
    if spec_has_distill(spec):
        sources.append(DATASETS["demos"]["id"])
    write_json(kdir / "kernel-metadata.json", {
        "id": f"{OWNER}/microduck-{label}",
        "title": f"microduck-{label}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": [],
    })
    return kdir


def cmd_push(args: argparse.Namespace) -> None:
    spec_path = Path(args.spec).expanduser().resolve()
    spec = read_json(spec_path)
    validate_spec(spec)
    label = spec["label"]
    kernel = f"{OWNER}/microduck-{label}"
    timeout = args.timeout if args.timeout is not None else spec["deadline_s"]
    if not 0 < timeout <= SESSION_LIMIT_S:
        die(f"timeout {timeout} must be in (0, {SESSION_LIMIT_S}]")
    needs_ckpt = spec_needs_ckpt(spec)
    needs_demos = spec_has_distill(spec)

    if args.dry_run:
        kdir = build_kernel_dir(spec)
        print(f"dry run: {rel(kdir)}/ written (no kaggle call, manifest untouched)")
        print(f"would run: kaggle kernels push -p {rel(kdir)} --accelerator {ACCELERATOR} -t {timeout}")
        print(f"kernel {kernel}; dataset_sources: {read_json(kdir / 'kernel-metadata.json')['dataset_sources']}")
        return

    with manifest_lock():
        m = load_manifest()
        busy = [s for s in m["submissions"]
                if s["label"] == label and s.get("status") in ("running", "queued")]
        if busy:
            die(f"label {label} already has a submission with status {busy[-1]['status']}")

        src_rec = m["datasets"].get("src")
        if not src_rec:
            die("datasets.src is not in the manifest; run upload-src first")
        staged_src_path = SRC_DIR / "SOURCE.json"
        if not staged_src_path.is_file():
            die("build/kaggle/src is not staged; run stage-src first")
        if fingerprint("src", read_json(staged_src_path)) != fingerprint("src", src_rec["content"]):
            die("staged src differs from the uploaded src dataset; run upload-src first")

        ckpt_rec = None
        if needs_ckpt:
            ckpt_rec = m["datasets"].get("ckpt")
            if not ckpt_rec:
                die("spec resumes from a checkpoint but datasets.ckpt is not in the manifest; "
                    "run stage-ckpt and upload-ckpt first")
            for slot in spec["slots"]:
                for step in slot["steps"]:
                    if step.get("resume") and step["resume"]["file"] not in ckpt_rec["content"]:
                        die(f"resume file {step['resume']['file']} is not in the uploaded ckpt index")

        demos_rec = None
        if needs_demos:
            demos_rec = m["datasets"].get("demos")
            if not demos_rec:
                die("spec has a distill step but datasets.demos is not in the manifest; "
                    "run stage-demos TRAIN_DIR HELDOUT_DIR and upload-demos first")
            staged_demos = DEMOS_DIR / "demos.json"
            if not staged_demos.is_file():
                die("build/kaggle/demos is not staged; run stage-demos first")
            if fingerprint("demos", read_json(staged_demos)) != fingerprint("demos", demos_rec["content"]):
                die("staged demos differ from the uploaded demos dataset; run upload-demos first")

        kdir = build_kernel_dir(spec)
        res = kaggle("kernels", "push", "-p", str(kdir),
                     "--accelerator", ACCELERATOR, "-t", str(timeout))
        output = res.stdout + res.stderr
        if re.search(r"push error", output, re.I):
            die("kaggle refused the push; nothing recorded in the manifest")
        ver_match = re.search(r"[Vv]ersion\s+(\d+)", output)
        version = int(ver_match.group(1)) if ver_match else None
        url_match = re.search(r"https://\S+", output)
        notes = []
        if url_match:
            notes.append(url_match.group(0).rstrip(".,"))
        if version is None:
            notes.append("kaggle push output had no version number; set it before fetch")

        record = {
            "label": label,
            "kernel": kernel,
            "version": version,
            "pushed_at": now_iso(),
            "spec": spec,
            "src_dataset_version": src_rec.get("version"),
            "ckpt_dataset_version": ckpt_rec.get("version") if ckpt_rec else None,
            "demos_dataset_version": demos_rec.get("version") if demos_rec else None,
            "source": src_rec["content"],
            "status": "queued",
            "status_at": now_iso(),
            "local_dir": rel(RUNS_DIR / label / f"v{version}") if version is not None else None,
            "checkpoints": [],
            "notes": "; ".join(notes),
        }
        m["submissions"].append(record)
        save_manifest(m)
    print(f"pushed {kernel} version {version}; recorded as queued in manifest")


# ---------------------------------------------------------------- status / fetch / logs

def parse_kernel_status(text: str) -> str | None:
    m = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)"?', text)
    return m.group(1).lower() if m else None


def cmd_status(args: argparse.Namespace) -> None:
    m = load_manifest()
    if args.label:
        labels = [args.label]
    else:
        labels = sorted({s["label"] for s in m["submissions"]})
    if not labels:
        print("no submissions in manifest")
        return
    for label in labels:
        sub = latest_submission(m, label)
        if sub is None:
            die(f"no submission labelled {label}")
        if not args.label and sub.get("status") in TERMINAL:
            continue
        res = kaggle("kernels", "status", sub["kernel"], check=False, echo=False)
        text = res.stdout + res.stderr
        status = parse_kernel_status(text)
        if res.returncode != 0 or status is None:
            print(f"{label}: status query failed: {text.strip()[:300]}")
            continue
        with manifest_lock():
            m2 = load_manifest()
            sub2 = latest_submission(m2, label)
            sub2["status"] = status
            sub2["status_at"] = now_iso()
            save_manifest(m2)
        print(f"{label}: {status}")


def inspect_checkpoint(path: Path, root: Path, torch: Any) -> dict:
    parts = path.relative_to(root).parts
    name_m = re.fullmatch(r"model_(\d+)\.pt", path.name)
    task, run = None, path.parent.name
    if "rsl_rl" in parts:
        i = parts.index("rsl_rl")
        if len(parts) >= i + 4:
            task, run = parts[i + 1], parts[i + 2]
    entry: dict[str, Any] = {
        "file": path.relative_to(root).as_posix(),
        "task": task,
        "run": run,
        "iter": int(name_m.group(1)) if name_m else None,
        "sha256": sha256_file(path),
        "loadable": False,
    }
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict):
            entry["error"] = f"checkpoint is {type(ck).__name__}, not a dict"
        else:
            # training/distill.py checkpoints have "order" and no "iter"
            distill = "order" in ck and "iter" not in ck
            entry["kind"] = "distill" if distill else "rsl_rl"
            required = DISTILL_CKPT_KEYS if distill else REQUIRED_CKPT_KEYS
            missing = [k for k in required if k not in ck]
            entry["loadable"] = not missing
            if distill and "epoch" in ck:
                entry["epoch"] = int(ck["epoch"])
            if "iter" in ck:
                entry["iter"] = int(ck["iter"])
            infos = ck.get("infos")
            env_state = infos.get("env_state") if isinstance(infos, dict) else None
            if isinstance(env_state, dict) and "common_step_counter" in env_state:
                entry["common_step_counter"] = int(env_state["common_step_counter"])
            if missing:
                entry["error"] = f"missing keys: {missing}"
        del ck
    except Exception as exc:  # noqa: BLE001 - record any load failure
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def cmd_fetch(args: argparse.Namespace) -> None:
    try:
        import torch
    except ImportError:
        die("fetch needs torch; run with the simulator venv "
            "(../microduck_rl/.venv/bin/python)")
    m = load_manifest()
    sub = latest_submission(m, args.label)
    if sub is None:
        die(f"no submission labelled {args.label}")
    version = sub.get("version")
    if version is None:
        die("submission has no recorded version; cannot fetch a specific version")

    out = RUNS_DIR / args.label / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    if not args.downloaded:
        kaggle("kernels", "output", f"{sub['kernel']}/{version}", "-p", str(out), "-o")

    ckpts = [inspect_checkpoint(p, out, torch) for p in sorted(out.rglob("model_*.pt"))]
    bad = [c["file"] for c in ckpts if not c["loadable"]]

    report_path = next((p for p in (out / "out" / "job_report.json", out / "job_report.json")
                        if p.is_file()), out / "job_report.json")
    if report_path.is_file():
        report = read_json(report_path)
        want = (sub.get("source") or {}).get("nav_tree_sha256")
        got = (report.get("source") or {}).get("nav_tree_sha256")
        print(f"source hash: {'MATCH' if want == got else 'MISMATCH'} (pushed {want}, ran {got})")
        for st in report.get("steps", []):
            print(f"  {st.get('slot')}/{st.get('kind')}/{st.get('task')}: exit={st.get('exit_code')} "
                  f"last_iter={st.get('last_iteration')} steps/s={st.get('steps_per_s')} "
                  f"iteration_s={st.get('iteration_s')} peak_vram_mib={st.get('peak_vram_mib')} "
                  f"peak_ram_mib={st.get('peak_ram_mib')} error={st.get('error')}")

    with manifest_lock():
        m2 = load_manifest()
        sub2 = latest_submission(m2, args.label)
        sub2["local_dir"] = rel(out)
        sub2["checkpoints"] = ckpts
        save_manifest(m2)
    print(f"fetched {rel(out)}/: {len(ckpts)} checkpoints, "
          f"{len(ckpts) - len(bad)} loadable" + (f", not loadable: {bad}" if bad else ""))


def cmd_logs(args: argparse.Namespace) -> None:
    m = load_manifest()
    sub = latest_submission(m, args.label)
    if sub is None:
        die(f"no submission labelled {args.label}")
    version = sub.get("version")
    if version is None:
        die("submission has no recorded version")
    out = LOGS_DIR / args.label / f"v{version}"
    kaggle("kernels", "output", f"{sub['kernel']}/{version}", "-p", str(out), "-o",
           "--file-pattern", r".*\.log$", check=False, echo=False)
    logs = sorted(out.glob("*.log")) if out.is_dir() else []
    if not logs:
        print(f"no kernel .log in output of {sub['kernel']}/{version} (kernel may still be queued)")
        return
    for log in logs:
        chunks: list[str] = []
        for raw in log.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
            try:
                rec = json.loads(raw)
                chunks.append(str(rec.get("data", "")) if isinstance(rec, dict) else raw)
            except json.JSONDecodeError:
                chunks.append(raw)
        lines = "".join(chunks).splitlines()
        print(f"== {rel(log)} (last {args.lines} of {len(lines)} lines)")
        for line in lines[-args.lines:]:
            print(line)


# ---------------------------------------------------------------- relay (no Kaggle login on this PC)

def cmd_relay_stage(args: argparse.Namespace) -> None:
    """Stage the source, checkpoints and kernel folder that the relay uploads."""
    spec = read_json(Path(args.spec))
    validate_spec(spec)
    label = spec["label"]
    if latest_submission(load_manifest(), label) or (RUNS_DIR / label).exists():
        die(f"label {label} is used; choose a new one")
    if spec_has_distill(spec):
        die("the relay does not upload demonstrations; distill steps are not supported")
    if not 0 < spec["deadline_s"] <= SESSION_LIMIT_S:
        die(f"deadline_s must be in (0, {SESSION_LIMIT_S}]")
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR)
    # "resume": {"path": ".../<run>/model_N.pt"} stages that file from this PC
    for slot in spec["slots"]:
        for step in slot["steps"]:
            path = (step.get("resume") or {}).get("path")
            if not path:
                if step.get("resume"):
                    die('the relay needs "resume": {"path": ".../model_N.pt"}')
                continue
            src = (SRC_ROOT / path).resolve()
            run = step["resume"].get("run") or src.parent.name
            cmd_stage_ckpt(argparse.Namespace(files=[str(src)], task=step["task"], run=run))
            step["resume"] = {"file": f"{step['task']}__{run}__{src.name}"}
    cmd_stage_src(args)
    build_kernel_dir(spec)
    write_json(KERNELS_DIR / f"{label}.spec.json", spec)
    print("RELAY_JSON " + json.dumps({"label": label, "deadline_s": spec["deadline_s"],
                                      "ckpts": spec_needs_ckpt(spec)}))


def cmd_relay_record(args: argparse.Namespace) -> None:
    spec = read_json(KERNELS_DIR / f"{args.label}.spec.json")
    source = read_json(SRC_DIR / "SOURCE.json")
    with manifest_lock():
        m = load_manifest()
        m["datasets"]["src"] = {"id": DATASETS["src"]["id"], "version": args.src_version,
                                "uploaded_at": now_iso(), "message": None, "content": source}
        m["submissions"].append({
            "label": args.label, "kernel": f"{OWNER}/microduck-{args.label}",
            "version": args.version, "pushed_at": now_iso(), "spec": spec,
            "src_dataset_version": args.src_version, "ckpt_dataset_version": args.ckpt_version,
            "demos_dataset_version": None, "source": source, "source_root": str(SRC_ROOT),
            "status": "queued", "status_at": now_iso(),
            "local_dir": str(RUNS_DIR / args.label / f"v{args.version}"),
            "checkpoints": [], "notes": "pushed by the relay",
        })
        save_manifest(m)


def cmd_relay_status(args: argparse.Namespace) -> None:
    with manifest_lock():
        m = load_manifest()
        sub = latest_submission(m, args.label)
        if sub is None:
            die(f"no submission labelled {args.label}")
        if args.status:
            sub["status"] = args.status
            sub["status_at"] = now_iso()
            save_manifest(m)
    print("RELAY_JSON " + json.dumps({"kernel": sub["kernel"], "version": sub["version"]}))


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m training.kaggle.ops", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage-src", help="build build/kaggle/src from the pinned sim commit and nav allowlist")
    u = sub.add_parser("upload-src", help="create or version the private src dataset")
    u.add_argument("-m", "--message", default=None)
    c = sub.add_parser("stage-ckpt", help="copy checkpoints into build/kaggle/ckpts with flat names")
    c.add_argument("files", nargs="+", metavar="FILE")
    c.add_argument("--task", required=True)
    c.add_argument("--run", required=True)
    uc = sub.add_parser("upload-ckpt", help="create or version the private ckpt dataset")
    uc.add_argument("-m", "--message", default=None)
    sd = sub.add_parser("stage-demos", help="check demonstrations and copy them to build/kaggle/demos")
    sd.add_argument("train_dir", metavar="TRAIN_DIR")
    sd.add_argument("heldout_dir", metavar="HELDOUT_DIR")
    ud = sub.add_parser("upload-demos", help="create or version the private demos dataset")
    ud.add_argument("-m", "--message", default=None)
    pu = sub.add_parser("push", help="build a kernel from a job spec and push it to Kaggle")
    pu.add_argument("spec", metavar="SPEC.json")
    pu.add_argument("--timeout", type=int, default=None, help="kernel time limit in seconds")
    pu.add_argument("--dry-run", action="store_true", help="build the kernel folder only")
    st = sub.add_parser("status", help="refresh kernel status in the manifest")
    st.add_argument("label", nargs="?")
    f = sub.add_parser("fetch", help="download a kernel's output and inspect its checkpoints")
    f.add_argument("label")
    f.add_argument("--downloaded", action="store_true", help="the output is already in place")
    rs = sub.add_parser("relay-stage", help="relay: stage source, checkpoints and kernel folder")
    rs.add_argument("spec", metavar="SPEC.json")
    rr = sub.add_parser("relay-record", help="relay: record a pushed kernel")
    rr.add_argument("label")
    rr.add_argument("--version", type=int, required=True)
    rr.add_argument("--src-version", type=int, default=None)
    rr.add_argument("--ckpt-version", type=int, default=None)
    rt = sub.add_parser("relay-status", help="relay: look up or set a kernel status")
    rt.add_argument("label")
    rt.add_argument("status", nargs="?")
    lg = sub.add_parser("logs", help="print the tail of a kernel's log")
    lg.add_argument("label")
    lg.add_argument("--lines", type=int, default=60)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handlers = {
        "stage-src": cmd_stage_src,
        "upload-src": lambda a: cmd_upload("src", a.message),
        "stage-ckpt": cmd_stage_ckpt,
        "upload-ckpt": lambda a: cmd_upload("ckpt", a.message),
        "stage-demos": cmd_stage_demos,
        "upload-demos": lambda a: cmd_upload("demos", a.message),
        "push": cmd_push,
        "relay-stage": cmd_relay_stage,
        "relay-record": cmd_relay_record,
        "relay-status": cmd_relay_status,
        "status": cmd_status,
        "fetch": cmd_fetch,
        "logs": cmd_logs,
    }
    handlers[args.cmd](args)


if __name__ == "__main__":
    main()
