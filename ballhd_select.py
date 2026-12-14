"""Freeze the higher-recall completed model before any external evaluation."""

import hashlib
import json
from statistics import median

from ballhd_data import DEV, ROOT, TRAIN, WINDOWS


def metrics(name):
    data = json.loads((ROOT / (name + ".dev.json")).read_text())
    if [k for k, *_ in data] != [
        i for _ in DEV for w in WINDOWS for i in range(w, w + 16)
    ]:
        raise ValueError("Incomplete evaluation grid")
    errors = [err for _, _, _, err in data if err is not None]
    return {
        "labeled": len(errors),
        "unlabeled": len(data) - len(errors),
        "measurements_without_label": sum(
            p > 0 and err is None for _, _, p, err in data
        ),
        "missing": sum(p == 0 and err is not None for _, _, p, err in data),
        "within_8": sum(e <= 8 for e in errors),
        "within_16": sum(e <= 16 for e in errors),
        "within_32": sum(e <= 32 for e in errors),
        "median_ms": median(dt for _, dt, _, _ in data),
    }


if __name__ == "__main__":
    report = {name: metrics(name) for name in ("regular", "tiny")}
    winner = max(
        report, key=lambda k: (report[k]["within_32"], -report[k]["median_ms"])
    )
    source = (ROOT / (winner + ".onnx")).read_bytes()
    selection = {
        "candidates": report,
        "train": TRAIN,
        "dev": DEV,
        "selected": winner,
        "sha256": hashlib.sha256(source).hexdigest(),
    }
    with (ROOT / "model.onnx").open("xb") as out:
        out.write(source)
    (ROOT / "selection.json").write_text(json.dumps(selection, indent=1))
    print(json.dumps(selection, indent=1))
