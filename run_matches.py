import json
from concurrent.futures import ThreadPoolExecutor

from direct import run
from paired import DIR


def records():
    return [
        d
        for name in ["sealed", "additional"]
        for d in json.loads((DIR / (name + ".json")).read_text())["data"]
        if d["id"] not in (120, 121, 125, 133, 54, 56, 137)
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        out = list(
            pool.map(run, [d for d in records() if d["id"] in (53, 88, 89, 110, 111)])
        )
    with (DIR / "world.json").open("x") as f:
        json.dump(out, f, indent=2)
