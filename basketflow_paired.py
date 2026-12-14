"""Report the frozen development winner independently of the first logistic challenger."""

import json

import numpy as np

from basketflow_data import ROOT, annotation, digest, labels, save, sets
from basketflow_fit import COMMIT, FROZEN, report, verify
from basketflow_patch_fit import LOCK


def paired():
    for lock in (FROZEN, LOCK, COMMIT):
        verify(lock)
    p = json.loads((ROOT / "predictions.json").read_text())
    winner = json.loads((ROOT / "patch_dev.json").read_text())["winner"]
    results = {"selection": winner, "ms": {}, "cases": {}, "labels": {}}
    for split in ("orlando", "other"):
        names = sets()[split]
        truth = labels(names)
        changes = {}
        for n in names:
            if annotation(n) not in results["labels"]:
                results["labels"][annotation(n)] = digest(ROOT / annotation(n))
            matrix = {
                key: report({n: pred[n]["p"]}, truth, p["shapes"])
                for key, pred in p["models"].items()
            }
            delta = matrix[winner].get("hits", 0) - matrix["baseline"].get("hits", 0)
            changes[n] = {"delta": delta, "events": matrix}
        results["cases"][split] = changes
        print(
            split,
            sum(c["delta"] == 1 for c in changes.values()),
            sum(c["delta"] == -1 for c in changes.values()),
        )
    for key, pred in p["models"].items():
        results["ms"][key] = np.percentile(
            [q["ms"] for q in pred.values()], [50, 95]
        ).tolist()
    save(ROOT / "paired.json", results)


if __name__ == "__main__":
    paired()
