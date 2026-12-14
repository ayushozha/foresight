"""Recheck the original football sequences. No fresh holdout claim."""

import json
from collections import Counter

from broadcast_stream import BroadcastStream
from livehd_audit import (
    LOCK,
    ROOT,
    digest,
    frames,
    manifest,
    measure,
    save,
    sources,
    truth,
    windows,
)


def run():
    result = ROOT / "broadcast"
    result.mkdir(exist_ok=True)
    old = ROOT / "run-football"
    model = ROOT.parent / "ballnext/freeze.json"
    assert manifest() == json.loads(LOCK.read_text())
    for path, checksum in json.loads(model.read_text())["sha256"].items():
        assert digest(path) == checksum, path
    assert sources("football") == json.loads((old / "inputs.json").read_text())
    lock = {
        p: digest(p) for p in map(str, [LOCK, model, __file__, "broadcast_stream.py"])
    }
    if not (result / "lock.json").exists():
        save(result / "lock.json", lock)
    assert lock == json.loads((result / "lock.json").read_text())
    samples = windows("football")
    for r in samples:
        path = result / (r["key"] + ".json")
        if path.exists():
            continue
        stream = BroadcastStream(r["fps"])
        rows = []
        for frame in frames(r):
            o = stream.step(frame)
            rows.append(
                dict(
                    ball=o["ball"],
                    variants=o["forecast"]["variants"] if o["forecast"] else {},
                )
            )
        save(path, rows)
        print(r["key"], flush=True)
    mapping = {r["key"]: digest(result / (r["key"] + ".json")) for r in samples}
    if not (result / "commit.json").exists():
        save(result / "commit.json", mapping)
    assert mapping == json.loads((result / "commit.json").read_text())
    stats = Counter()
    for r in samples:
        rows = json.loads((result / (r["key"] + ".json")).read_text())
        stats.update(measure(rows, truth(r), r["fps"], 32, None))
    before = json.loads((old / "report.json").read_text())["sports"]["football"]
    assert all(
        before[k] == stats[k]
        for k in ["frames", "visible", "n100", "n250", "n500", "n1000", "n2000"]
    )
    save(result / "report.json", dict(before=before, after=stats))
    print(stats["found"])


if __name__ == "__main__":
    run()
