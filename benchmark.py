import hashlib
import json
from pathlib import Path

import engine as e

# Single-shot evaluation, 10 new match clips + additional independent footage.
TEST = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 61, 63, 65, 67, 75, 78, 79, 135, 136]


def run():
    data = {}
    for i in TEST:
        name = "new" + str(i)
        path = Path("clips", name + ".mp4")
        try:
            r = e.plain(e.analyse(path))
        except ValueError as ex:
            r = {"status": str(ex)}
        data[name] = r
        r["source"] = path.with_suffix(".url").read_text()
        r["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(
            name,
            r["status"],
            r.get("frame"),
            e.np.round(r.get("start", [])),
            e.np.round(r.get("pt", [])),
            r.get("pred")
            and (e.np.round(r["targets"][r["pred"]["target"]]), r["pred"]["pocket"]),
            flush=True,
        )
    return data


if __name__ == "__main__":
    Path("results/predictions.json").write_text(json.dumps(run(), indent=2))
