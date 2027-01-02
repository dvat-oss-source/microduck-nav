"""Copy the policies of this project into models/, which git tracks, and write models/manifest.json.

    MICRODUCK_ROOT=... python -m tools.pack_models [--student DIR]

models/skills/TASK/VERSION.onnx   every exported version of each new 65/15 policy
models/checkpoints/TASK_VERSION.pt  the checkpoint to resume the best version of each task from
models/combined/                  the combined policy: checkpoint and one ONNX for each skill
models/locked/                    the files of policies.lock.json, with the same relative paths, so
                                  that MICRODUCK_ROOT=models/locked passes the lock check
Files are copied byte for byte. The SHA-256 values match the ones in the reports.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from nav import policies as pol

NAV = Path(__file__).resolve().parents[1]
OUT = NAV / "models"
RUNS = NAV / "training" / "runs"
CHECKPOINTS = dict(
    turn_fast_pc_r4="pc/turn_r4/model_4495.pt", bow_deep_pc_r4="pc/bow_r4/model_3496.pt",
    dance_steps_pc_r4="pc/dance_r4/model_2996.pt", pick_from_walk_pc_r3="pc/pick_r3/model_3696.pt",
    kick_from_walk_c03="c03-*/v1/out/kick_from_walk/logs/**/2026*/model_1998.pt",
    deep_squat_c10="c10-*/v1/out/deep_squat/logs/**/2026*/model_1998.pt",
    carry_walk_c10="c10-*/v1/out/carry_walk/logs/**/2026*/model_10998.pt",
    lie_down_c08="c08-*/v1/out/lie_down/logs/**/2026*/model_999.pt",
    lie_down_c12="colab-c12/lie_down/logs/**/2026*/model_999.pt",
    grasp_v2_c06="c06-*/v1/out/grasp_v2/logs/**/2026*/model_999.pt",
    grasp_v3_c06="c06-*/v1/out/grasp_v3/logs/**/2026*/model_850.pt",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", type=Path, help="folder with student.pt and accept/onnx/*.onnx")
    args = parser.parse_args()
    rows = []

    def add(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        rows.append(dict(file=str(dst.relative_to(OUT)), bytes=dst.stat().st_size,
                         sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))

    for src in sorted((RUNS / "exports").glob("*/*/*.onnx")):
        add(src, OUT / "skills" / src.parts[-3] / f"{src.parts[-2]}.onnx")
    for name, pattern in CHECKPOINTS.items():
        found = sorted(RUNS.glob(pattern))
        if len(found) != 1:
            raise SystemExit(f"{name}: {len(found)} files match {pattern}")
        add(found[0], OUT / "checkpoints" / f"{name}.pt")
    for entry in pol.load_lock().values():
        if isinstance(entry, dict) and "path" in entry:
            add(pol.resolve(entry), OUT / "locked" / entry["path"])
    if args.student:
        add(args.student / "student.pt", OUT / "combined" / "student.pt")
        for src in sorted((args.student / "accept" / "onnx").glob("*.onnx")):
            add(src, OUT / "combined" / src.name)
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(len(rows), "files,", round(sum(r["bytes"] for r in rows) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
