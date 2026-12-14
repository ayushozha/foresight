"""Additional precommitted tennis variant. No fitting, changes to the primary runs, or exclusions."""

import json
import time
from collections import Counter
from pathlib import Path

import tennisfresh_score as src
from court_check import lock
from court_stream import CourtStream
from gsr_predict import bind
from livehd_audit import digest, measure, save


def main():
    folder = lock("initial") / "tennisfresh"
    folder.mkdir(exist_ok=True)
    paths = [
        src.PLAN,
        Path(__file__),
        Path("tennisfresh_score.py"),
        folder.parent / "freeze.json",
    ]
    bind(folder / "freeze.json", {str(p): digest(p) for p in paths})
    print("locked", digest(folder / "freeze.json"), flush=True)
    while not (src.ROOT / "commit.json").exists():
        time.sleep(10)
    commits = {}
    for row in src.windows():
        dest = folder / (row["key"] + ".json")
        fps = src.predictions(row)["details"]["fps"]
        if not dest.exists():
            model = CourtStream(fps)
            outputs = []
            for frame in src.frames(row):
                o = model.step(frame)
                outputs.append(
                    dict(
                        ball=o["ball"],
                        source=o["source"],
                        score=o["score"],
                        variants=o["forecast"]["variants"] if o["forecast"] else {},
                    )
                )
            assert len(outputs) == row["count"]
            save(dest, outputs)
        commits[row["key"]] = digest(dest)
        print("committed", row["key"], flush=True)
    lock("initial")
    bind(folder / "freeze.json", {str(p): digest(p) for p in paths})
    bind(folder / "commit.json", commits)
    while not (src.ROOT / "report.json").exists():
        time.sleep(10)
    counts, routes = Counter(), Counter()
    games = {}
    for row in src.windows():
        fps = src.predictions(row)["details"]["fps"]
        records = json.loads((folder / (row["key"] + ".json")).read_text())
        routes.update(r["source"] for r in records)
        games[row["key"]] = measure(
            records, src.reference(row), fps, src.read(src.PLAN)["radius"]
        )
        counts.update(games[row["key"]])
    before = src.read(src.ROOT / "report.json")["before"]
    assert all(
        before.get(k, 0) == counts[k]
        for k in ("frames", "visible", "n100", "n250", "n500", "n1000", "n2000")
    )
    bind(
        folder / "report.json",
        dict(before=before, after=counts, routes=routes, games=games),
    )
    print(counts, routes)


if __name__ == "__main__":
    main()
