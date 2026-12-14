import json
from math import dist
from pathlib import Path

from paired import DIR, path, sha
from run_matches import records


def score(d, labels, world):
    coords = [None if xy is None else [v * 1280 / 480 for v in xy] for xy in labels]
    assert len(coords) == 7
    out = dict(id=d["id"], sport=d["sport"], source=d["source"], frames=[])
    if world:
        out["world"] = world
    for i, r in enumerate(d["rows"]):
        a, b = coords[i], coords[i + 2]
        row = dict(t=r["t"], visible=a is not None, eligible=bool(a and b))
        out["frames"].append(row)
        for k in ["before", "after"]:
            o = r[k]
            row[k] = bool(a and o and dist(a, [o["x"], o["y"]]) <= 32)
            row[k + "Extra"] = bool(a and o and not row[k])
            if not (row[k] and b and "linear" in o):
                continue
            if k == "before":
                row["old"] = dist(b, o["linear"])
            else:
                row["smooth"] = dist(
                    b, [o["x"] + o["v"][0] * 0.5, o["y"] + o["v"][1] * 0.5]
                )
                row["still"] = dist(b, [o["x"], o["y"]])
                for method in ("linear", "hybrid", "derived"):
                    row[method] = dist(b, o[method])
                if world and world.get("frame") == r["frame"] and world.get("position"):
                    row["direct"] = dist(b, world["position"])
    return out


def report():
    first = json.loads(Path("blind_labels.json").read_text())
    calls = {w["clip"]: w for w in json.loads((DIR / "world.json").read_text())}
    out = [
        score(d, first[str(d["id"])], calls.get(d["id"]))
        for d in records()
        if str(d["id"]) in first
    ]
    for d in out:
        d["group"] = "First revision"
    for key in ("retest", "holdout", "later"):
        labels = json.loads(
            Path(("blind" if key == "retest" else key) + "_labels.json").read_text()
        )
        raw = json.loads((DIR / (key + ".json")).read_text())
        calls = DIR / key / "world.json"
        world = (
            {w["clip"]: w for w in json.loads(calls.read_text())}
            if calls.exists()
            else {}
        )
        for d in raw if key == "later" else raw["data"]:
            i = d["id"]
            if i in (86, 104):
                continue
            assert sha(path(i)) == d["sha"]
            row = score(d, labels[str(i)], world.get(i))
            row["group"] = (
                "Fresh clips"
                if i in (68, 69, 70, 75, 90)
                else ("Later windows" if key == "later" else "Retest")
            )
            out.append(row)
    return out


if __name__ == "__main__":
    out = report()
    (DIR / "scores.json").write_text(json.dumps(out, indent=2))
    for group in sorted({d["group"] for d in out}):
        print(group)
        for sport in ["All", "Tennis", "Soccer", "Volleyball", "Basketball"]:
            f = [
                r
                for d in out
                if d["group"] == group and sport in ("All", d["sport"])
                for r in d["frames"]
            ]
            if f:
                print(
                    sport,
                    *[
                        sum(x[k] for x in f)
                        for k in (
                            "visible",
                            "before",
                            "after",
                            "beforeExtra",
                            "afterExtra",
                            "eligible",
                        )
                    ],
                    *[
                        str([round(x[k]) for x in f if k in x])
                        for k in ("old", "linear", "hybrid", "direct")
                    ],
                )
