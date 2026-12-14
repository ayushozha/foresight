"""Unknown frames are never used as negatives."""

import json
from pathlib import Path

import numpy as np

from rematch import OUT, ROOT
from sprint_eval import score


def summarize(games, version):
    records = [g["scores"][version] for g in games]
    detected = sum(r["found"] for r in records)
    total = sum(r["visible"] for r in records)
    wrong = sum(r["wrong"] - r["absentFalse"] for r in records)
    result = dict(
        visible=total,
        found=detected,
        wrong=wrong,
        missing=total - detected - wrong,
        ms=np.percentile(
            [q["ms"] for g in games for q in g["rows"][version]], [50, 95]
        ).tolist(),
    )
    for h in ("1", "3", "6"):
        group = [r["errors"][h] for r in records]
        known = [e for r in group for e in r["knownHistory"]]
        linear = [e for g in games for e in g["linear"][h]]
        assert len(linear) == len(known)
        result[h] = dict(
            linear_hits=sum(e <= 32 for e in linear),
            linear_mean=float(np.mean(linear)) if linear else None,
            hits=sum(r["hits"] for r in group),
            n=sum(r["eligible"] for r in group),
            known=sum(e <= 32 for e in known),
            starts=len(known),
            mean=float(np.mean(known)) if known else None,
        )
    return result


def evaluate():
    a, b = [
        json.loads((OUT / p).read_text()) for p in ("locked.json", "additional.json")
    ]
    assert a["freeze"] == b["freeze"]
    games = a["games"]
    games.update(b["games"])
    del games["189"]  # Pre-existing tracking overlay in evaluated frames
    measure(a, "rematch_labels.json", "report.json")
    fresh = json.loads((OUT / "fresh.json").read_text())
    del fresh["games"]["259"]  # NBA 2K footage
    assert not {r["sha"] for r in games.values()} & {
        r["sha"] for r in fresh["games"].values()
    }
    measure(
        json.loads((OUT / "reviewed.json").read_text()),
        "rematch_labels.json",
        "review.json",
    )
    measure(fresh, "fresh_labels.json", "validation.json")


def measure(a, label_path, output):
    games = a["games"]
    labels = json.loads(Path(label_path).read_text())
    assert games.keys() == labels.keys()
    assert len(set(g["sha"] for g in games.values())) == len(games)
    models = [
        json.loads(p.read_text()) for p in (ROOT / "joint.json", OUT / "motion.json")
    ]
    for i, g in games.items():
        g["labels384"] = labels[i]
        pts = np.array([p or [-1, -1] for p in labels[i]]) * 4 / 3
        g["linear"] = {}
        for h in (1, 3, 6):
            g["linear"][str(h)] = [
                float(
                    np.linalg.norm(pts[t] + h * (pts[t] - pts[t - 2]) / 2 - pts[t + h])
                    * 2.5
                )
                for t in range(2, len(pts) - h)
                if pts[[t - 2, t - 1, t, t + h]].min() >= 0
            ]
        g["scores"] = [
            score(rows, pts, m) for rows, m in zip(g["rows"], models, strict=True)
        ]
        print(i, [r["found"] for r in g["scores"]], g["scores"][0]["visible"])
    a["summary"] = {}
    for sport in ["soccer", "basketball", "tennis", "all"]:
        sel = [g for g in games.values() if sport in ("all", g["sport"])]
        a["summary"][sport] = [summarize(sel, v) for v in (0, 1)]
        print(sport, *a["summary"][sport])
    (OUT / output).write_text(json.dumps(a, indent=1))


if __name__ == "__main__":
    evaluate()
