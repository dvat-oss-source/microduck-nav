"""Check all development reports before spending the reserved seeds on a pilot."""

import hashlib
import json
import sys
from pathlib import Path


def ready(directory: Path, task: str, *, final: bool = False) -> bool:
    digest = hashlib.sha256((directory / f"{task}.onnx").read_bytes()).hexdigest()
    export = json.loads((directory / f"{task}.verify.json").read_text())
    if export["pass"] is not True or export["onnx_sha256"] != digest:
        return False
    if final:
        directory = directory / "final"
    first = 4000 if final else 1000
    reports = [json.loads((directory / "mjlab.json").read_text())]
    for mode in ("training", "infer"):
        paths = list((directory / "nav").glob(f"{task}_*_{mode}.json"))
        if len(paths) != 1:
            return False
        report = json.loads(paths[0].read_text())
        if report["kind"] != "policy" or report["dynamics"] != mode:
            return False
        reports.append(report)
    return all(
        r["task"] == task and r["onnx_sha256"] == digest
        and r["seeds"] == list(range(first, first + 10))
        and r["acceptance"]["pass"] is True
        for r in reports
    )


def needs_retry(screen: Path) -> bool:
    """Stop only when even a perfect remaining batch cannot pass."""
    a = json.loads(screen.read_text())["acceptance"]
    return (a["lost"] > a["max_lost"]
            or a["trials"] - a["passes"] > a["trials_required"] - a["min_passes"])


if __name__ == "__main__":
    if sys.argv[1] == "--screen":
        print("retry" if needs_retry(Path(sys.argv[2])) else "continue")
    else:
        print("ready" if ready(Path(sys.argv[1]), sys.argv[2], final="--final" in sys.argv[3:]) else "failed")
