"""Generate fixed scenarios. Only the opening picture is uploaded."""

import json
import time
from pathlib import Path

import cv2 as cv

import pan

ROOT = Path("results/scene")
FPS = 25
CUT = 10
SOURCE = "clips/sport1.mp4"


def frame(im):
    im = cv.resize(im, (1280, 720))
    im[:146] = 0
    im[645:] = 0
    return im


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    v = cv.VideoCapture(SOURCE)
    for _ in range(CUT + 1):
        ok, im = v.read()
    cv.imwrite(str(ROOT / "start.png"), frame(im))
    prompt = "Wide broadcast shot of soccer in progress. Camera holds this view. The small white ball low in the frame just left of the white-shirted player near the bottom touchline is rolling left. Keep both teams in motion at match speed. Preserve all players, the ball and pitch, continuous single shot, no transitions."
    for name, seed, change in [
        ("forecast", 1000, ""),
        ("repeat", 2000, ""),
        (
            "press",
            1000,
            " A green defender suddenly sprints down to challenge for the ball.",
        ),
        (
            "switch",
            1000,
            " The ball is kicked diagonally across the pitch toward the far touchline.",
        ),
    ]:
        d = ROOT / name
        if (d / "output.mp4").exists():
            continue
        before = pan.balance()
        if before < 203.65:
            break
        d.mkdir(exist_ok=True)
        t = time.monotonic()
        pan.reactor.render(
            prompt + change, d, seed=seed, start_image=ROOT / "start.png"
        )
        (d / "meta.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    prompt=prompt + change,
                    seconds=time.monotonic() - t,
                    before=before,
                    after=pan.balance(),
                )
            )
        )


if __name__ == "__main__":
    run()
