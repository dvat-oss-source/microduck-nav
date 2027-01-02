"""Prepare the private C12 Colab input archive locally. No network access."""
import json
import tarfile
from pathlib import Path

from training.kaggle import job, ops


def prepare():
    root = Path(__file__).resolve().parent
    spec = ops.read_json(ops.KAGGLE_DIR / "specs/c12-bow-r2-lie-support.json")
    bow, lie = spec["slots"]
    name = bow["steps"][0]["resume"]["file"]
    bow["steps"] = [dict(lie["steps"][0], task="bow_deep"), *bow["steps"], *lie["steps"]]
    spec.update(label="colab-c12-bow-lie", slots=[bow], deadline_s=18000, preflight=True)
    job.validate_spec(spec)
    out = root / "c12.json"
    out.write_text(json.dumps(spec, indent=2) + "\n")
    src = ops.SRC_DIR
    data = ops.load_manifest()["datasets"]
    source = ops.read_json(src / "SOURCE.json")
    if source != data["src"]["content"] or source["sim_commit"] != ops.SIM_COMMIT:
        raise ValueError("Unexpected simulator or training source version")
    for f in ops.SRC_FILES:
        if ops.sha256_file(src / f) != source["files"][f]:
            raise ValueError(f"Unexpected content for {f}")
    checkpoint = ops.CKPT_DIR / name
    if ops.sha256_file(checkpoint) != data["ckpt"]["content"][name]["sha256"]:
        raise ValueError("Bow checkpoint hash mismatch")
    archive = ops.NAV_ROOT / "build/colab/c12.tar"
    archive.parent.mkdir(parents=True, exist_ok=True)
    files = [src / "SOURCE.json", *(src / k for k in ops.SRC_FILES), checkpoint, ops.JOB_PATH, out]
    with tarfile.open(archive, "w") as bundle:
        for f in files:
            if f.is_symlink() or not f.is_file():
                raise ValueError(f"Expected regular file {f}")
            bundle.add(f, arcname=f.name, recursive=False)
    print(archive, ops.sha256_file(archive))


if __name__ == "__main__":
    prepare()
