import json

import paired
from paired import DIR, evaluate

if __name__ == "__main__":
    paired.ANCHORS = [t + 3 for t in paired.ANCHORS]
    tests = [
        d
        for name in ("holdout", "retest")
        for d in json.loads((DIR / (name + ".json")).read_text())["data"]
        if d["id"] not in (86, 104, 97)
    ]
    with (DIR / "later.json").open("x") as f:
        json.dump([evaluate(d["id"], d["sport"]) for d in tests], f)
