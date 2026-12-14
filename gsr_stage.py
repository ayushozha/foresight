"""Stage only images from the separate SoccerNet GSR validation split."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import football_source as archive

ROOT = Path("results/gsr")


def selection():
    archive.ROOT = ROOT
    archive.URL = (ROOT / "url.txt").read_text()
    z = archive.index()
    sequences = sorted(
        p.split("/")[0] for p in z.namelist() if p.endswith("/Labels-GameState.json")
    )
    assert len(sequences) == 58
    selection = dict(
        url=archive.URL,
        rule="Sorted validation sequences, every fifth from first. Center 100 frames. No substitutions. SNGS-021 metadata inspected before selection. Unknown dated fixture overlap with V3. Results separate from all tuning.",
        sequences=sequences[::5],
        first=326,
        last=425,
        fps=25,
        radius=32,
    )
    path = ROOT / "selection.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(selection, f, indent=2)
    assert selection == json.loads(path.read_text())
    return z, selection


def fetch():
    z, plan = selection()

    def get(name):
        output = ROOT / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            data = archive.files(z, [name])[0]
            temp = output.with_suffix(".part")
            temp.write_bytes(data)
            temp.rename(output)
        return name

    names = [
        f"{s}/img1/{j:06d}.jpg"
        for s in plan["sequences"]
        for j in range(plan["first"], plan["last"] + 1)
    ]
    assert all(name in z.NameToInfo for name in names)
    with ThreadPoolExecutor(3) as pool:
        for i, name in enumerate(pool.map(get, names), 1):
            if i % 25 == 0:
                print(i, name, flush=True)


if __name__ == "__main__":
    fetch()
