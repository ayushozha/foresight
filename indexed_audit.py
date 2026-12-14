"""Supplementary cricket test using the already-frozen detector and scorer."""

import json
from collections import Counter
from pathlib import Path

import cricket_hd_labeled as data
from livehd import Stream
from livehd_audit import LOCK, ROOT, digest, manifest, measure, save
from motionhd import VARIANTS

OUT = ROOT / "run-indexed"
PRED = OUT / "predictions.jsonl"


def freeze():
    assert manifest() == json.loads(LOCK.read_text())
    files = [LOCK, data.MANIFEST, Path(__file__), Path(data.__file__)]
    for row in data.plan()["windows"]:
        files += data.inputs(row)
    return {str(f): digest(f) for f in files}


def run():
    OUT.mkdir(exist_ok=True)
    selected = data.plan()
    inputs = OUT / "inputs.json"
    if not inputs.exists():
        save(inputs, freeze())
    assert freeze() == json.loads(inputs.read_text())
    committed = OUT / "commit.json"
    if not committed.exists():
        chunks = []
        for row in selected["windows"]:
            path = OUT / (row["key"] + ".json")
            if not path.exists():
                engine = Stream(row["fps"])
                items = []
                for frame in data.frames(row):
                    r = engine.step(frame)
                    items.append(
                        dict(
                            ball=r["ball"],
                            variants=r["forecast"]["variants"] if r["forecast"] else {},
                            score=r["score"],
                            state=r["state"],
                        )
                    )
                assert len(items) == row["count"]
                save(path, dict(key=row["key"], rows=items, freeze=digest(LOCK)))
            chunks.append(path.read_text())
            print("Committed", row["key"], flush=True)
        assert freeze() == json.loads(inputs.read_text())
        with PRED.open("x") as f:
            f.write("\n".join(chunks) + "\n")
        save(committed, dict(inputs=digest(inputs), predictions=digest(PRED)))
    assert json.loads(committed.read_text()) == dict(
        inputs=digest(inputs), predictions=digest(PRED)
    )
    total = Counter()
    stats = []
    for row, line in zip(
        selected["windows"], PRED.read_text().splitlines(), strict=True
    ):
        d = json.loads(line)
        assert d["key"] == row["key"] and d["freeze"] == digest(LOCK)
        counts = measure(
            d["rows"],
            data.truth(row),
            row["fps"],
            selected["threshold"],
            data.targets(row),
        )
        total.update(counts)
        stats.append(dict(key=row["key"], counts=counts))
    save(OUT / "scores.json", stats)
    save(
        OUT / "report.json",
        dict(
            sports={"indexed": total},
            games={},
            variants=VARIANTS,
            horizons=selected["horizons"],
            reference=selected["origin"],
            predictions=digest(PRED),
        ),
    )


if __name__ == "__main__":
    run()
