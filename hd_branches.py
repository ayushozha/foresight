"""Generate two hypothetical returns from one observed amateur tennis frame."""

import json
import time
from pathlib import Path

import cv2 as cv

import pan
import reactor

OUT = Path("results/hd")
SOURCE = Path("results/rematch")
GAME = "246"
ACTIONS = {
    "cross": "diagonally into the right half of the near court",
    "line": "straight down the left sideline into the near court",
}


def decision(rows):
    if (
        len(rows) < 3
        or any(r["p"] is None for r in rows[-3:])
        or rows[-1]["pred"] is None
    ):
        return None
    x, y = rows[-1]["p"]
    u, v = rows[-1]["pred"][2]
    return dict(
        position=[x, y],
        forecast=[u, v],
        direction=("left" if u < x else "right")
        + " and "
        + ("down" if v > y else "up"),
    )


def render(matched=False):
    g = json.loads((SOURCE / "validation.json").read_text())["games"][GAME]
    i = 5
    d = decision(g["rows"][1][: i + 1])
    if not d:
        raise ValueError("Insufficient track")
    v = cv.VideoCapture(str(SOURCE / f"m{GAME}.mp4"))
    v.set(1, g["start"] + i)
    ok, im = v.read()
    if not ok:
        raise ValueError("Missing frame")
    OUT.mkdir(exist_ok=True, parents=True)
    start = OUT / ("matched.png" if matched else "start.png")
    if matched:
        im = cv.resize(im, (1248, 704), interpolation=cv.INTER_AREA)
    cv.imwrite(str(start), im)
    (OUT / "decision.json").write_text(
        json.dumps(
            dict(**d, frame=g["start"] + i, fps=g["fps"], actions=ACTIONS), indent=2
        )
    )
    for k, a in ACTIONS.items():
        folder = OUT / (k + "-matched" if matched else k)
        if (folder / "output.mp4").exists():
            continue
        folder.mkdir(exist_ok=True)
        prompt = f"Fixed wide camera behind the baseline. Continue this real-time indoor singles tennis rally. The single yellow ball above the net travels {d['direction']} toward the far player in grey. It bounces once on the far blue court. The far player swings and returns the same ball {a}. The near player in red moves to intercept it. Keep both players, the net and court lines stable. One uninterrupted shot."
        before = pan.balance()
        t = time.monotonic()
        gen = reactor.submit(
            prompt,
            seconds=5,
            seed=42 if matched else 101,
            starting_frame=reactor.upload(start),
            prompt_mode="rewrite" if matched else "raw",
        )
        (folder / "id.txt").write_text(gen["id"])
        reactor.download(reactor.wait_for(gen), folder)
        stats = dict(before=before, after=pan.balance(), elapsed=time.monotonic() - t)
        (folder / "usage.json").write_text(json.dumps(stats))
        print(k, stats, flush=True)


if __name__ == "__main__":
    render()
