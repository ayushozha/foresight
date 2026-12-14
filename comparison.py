import json
from math import dist
from pathlib import Path

from realtime import play


def compare():
    data = json.loads(Path("results/transfer.json").read_text())
    gain = json.loads(Path("results/weights.json").read_text())["gain"]
    out = {}
    for name, g in [("constant_speed", 1), ("pool_fit", gain)]:
        hits = calls = total = 0
        for n, r in data.items():
            outframes = list(
                play(
                    "clips/cricket" + n + ".mp4",
                    r["start"],
                    r["gap"],
                    r["radius"],
                    r["labels"][:2],
                    len(r["labels"]) - 1,
                    g,
                    0,
                    False,
                )
            )
            for a, b in zip(outframes[2:], r["labels"][2:], strict=True):
                total += 1
                if a["prior"]:
                    calls += 1
                    hits += dist(a["prior"], b) <= 2 * r["radius"]
        out[name] = dict(hits=hits, calls=calls, total=total)
    return out


if __name__ == "__main__":
    out = compare()
    print(out)
    Path("results/comparison.json").write_text(json.dumps(out, indent=2))
