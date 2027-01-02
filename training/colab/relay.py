"""PC half of the Colab relay (the Mac half is scratchpad/col).

pack WORKTREE SPEC OUT: one archive with the inputs that training/kaggle/job.py reads.
"""
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from training.kaggle import job, ops

# Large inputs that job.py does not take from the source archives.
BANKS = ("training/banks/rest.npz",)  # lie_down
CKPT_DIR = "build/kaggle/ckpts"
SIM = Path("/root/microduck/microduck_rl")
MAIN = Path("/root/microduck/microduck-nav")


def check_spec(spec):
    job.validate_spec(spec)
    if [s["gpu"] for s in spec["slots"]] != [0]:
        raise ValueError("Colab has one GPU: give one slot with gpu 0")
    steps = spec["slots"][0].get("steps") or []
    if any(s["kind"] == "distill" for s in steps):
        raise ValueError("distill steps are not supported")
    return [s["resume"]["file"] for s in steps if s.get("resume")]


def find_ckpt(root, name):
    for base in (root, MAIN):
        path = base / CKPT_DIR / name
        if Path(name).name == name and path.is_file():
            return path
    raise ValueError(f"resume checkpoint {name} not found in {CKPT_DIR}")


def pack(root, spec, out):
    root = Path(root).resolve()
    resumes = check_spec(spec)
    names = sorted({"training/kaggle/__init__.py", "training/kaggle/job.py", *BANKS,
                    *(str(p.relative_to(root)) for p in (root / "training").glob("*.py"))})
    sim = subprocess.run(["git", "-C", str(SIM), "archive", "--format=tar.gz", ops.SIM_COMMIT],
                         capture_output=True, check=True).stdout
    inputs = {
        "microduck_rl.tar.gz": sim,
        "nav_training.tar.gz": ops.make_tar_gz([(n, root / n) for n in names]),
        "walk.npz": (root / "training/banks/walk.npz").read_bytes(),
    }
    files = {n: job.hashlib.sha256(d).hexdigest() for n, d in inputs.items()}
    source = {"sim_commit": ops.SIM_COMMIT, "files": files,
              "nav_tree_sha256": files["nav_training.tar.gz"]}
    inputs["SOURCE.json"] = json.dumps(source).encode()
    members = {f"input/{n}": d for n, d in inputs.items()}
    members.update({f"ckpt/{n}": find_ckpt(root, n).read_bytes() for n in resumes})
    members["job.py"] = (root / "training/kaggle/job.py").read_bytes()
    members["spec.json"] = json.dumps(spec).encode()
    with tarfile.open(out, "w") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    command, worktree, spec_path, out = sys.argv[1:]
    assert command == "pack"
    pack(worktree, json.loads(Path(spec_path).read_text()), out)
