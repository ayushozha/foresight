import json
from pathlib import Path

from paired import DIR, evaluate, path, sha
from run_matches import records

if __name__ == "__main__":
    ids = [68, 69, 70, 75, 86, 90, 104]
    tests = {i: "Tennis" for i in ids}
    tests.update({86: "Soccer", 90: "Volleyball", 104: "Table tennis"})
    existing = {
        sha(p) for p in Path("clips").glob("*.mp4") if p not in [path(i) for i in ids]
    }
    assert len({sha(path(i)) for i in ids} - existing) == len(ids)
    for name, cases in [
        ("holdout", tests),
        (
            "retest",
            {d["id"]: d["sport"] for d in records() if d["id"] not in (138, 139)},
        ),
    ]:
        out = dict(
            files={
                n: sha(Path(n))
                for n in ["ball.py", "detect.py", "paired.py", "recheck.py"]
            },
            data=[evaluate(i, s) for i, s in cases.items()],
        )
        with (DIR / (name + ".json")).open("x") as f:
            json.dump(out, f, indent=2)
