import json
from concurrent.futures import ThreadPoolExecutor

import direct
from paired import DIR

if __name__ == "__main__":
    for key in ["holdout", "later"]:
        docs = json.loads((DIR / (key + ".json")).read_text())
        if key == "holdout":
            docs = docs["data"]
        direct.DIR = DIR / key
        direct.DIR.mkdir(exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            out = list(
                pool.map(
                    direct.run,
                    [d for d in docs if d["id"] in (53, 88, 89, 90, 110, 111)],
                )
            )
        with (direct.DIR / "world.json").open("x") as f:
            json.dump(out, f)
