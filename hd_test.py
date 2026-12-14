"""Compare paired resolution changes on the same reviewed plays."""

import json
import time

import cv2 as cv
import numpy as np

from rematch import OUT, boxes, forecast, movement
from rematch_score import summarize
from rematch_specialist import specialist
from sprint_eval import score


def hd_objects(frame, source, objects):
    if source.shape[1] <= frame.shape[1] or source.shape[0] <= frame.shape[0]:
        return objects
    candidates = []
    for o in boxes(source, width=1536):
        if o["kind"] == "ball":
            for name in ["x", "w"]:
                o[name] *= frame.shape[1] / source.shape[1]
            for name in ["y", "h"]:
                o[name] *= frame.shape[0] / source.shape[0]
            candidates.append(o)
    return objects + candidates


def run():
    games = json.loads((OUT / "validation.json").read_text())["games"]
    model = json.loads((OUT / "motion.json").read_text())
    trials = {}
    for mode in ["360p", "720p", "native"]:
        for i, g in games.items():
            v = cv.VideoCapture(str(OUT / f"m{i}.mp4"))
            v.set(1, g["start"] - 5)
            last = past = None
            rows = []
            hist = []
            cam = []
            for j in range(-5, 10):
                ok, x = v.read()
                assert ok
                if mode == "360p":
                    x = cv.resize(x, (640, 360), interpolation=cv.INTER_AREA)
                start = time.perf_counter()
                f = cv.resize(x, (1280, 720))
                im = cv.resize(f, (512, 288), interpolation=cv.INTER_AREA)
                if past is None:
                    past = im
                    last = f
                cam.append(movement(past, im))
                obs = boxes(f)
                if mode == "native":
                    obs = hd_objects(f, x, obs)
                prev = hist[-1] if hist else None
                p, _, src = specialist(f, last, im, past, prev, obs)
                if (
                    p is None
                    or prev is not None
                    and np.linalg.norm(np.subtract(prev, p)) > 75
                ):
                    hist = []
                if p is not None:
                    hist.append(p)
                pred = (
                    forecast(hist[-3:], cam[-2:], model).tolist()
                    if len(hist) >= 3
                    else None
                )
                if j >= 0:
                    rows.append(
                        dict(
                            p=p,
                            pred=pred,
                            camera=cam[-1],
                            source=src,
                            ms=(time.perf_counter() - start) * 1000,
                        )
                    )
                past = im
                last = f
            v.release()
            pts = np.array([p or [-1, -1] for p in g["labels384"]]) * 4 / 3
            g["scores"] = [score(rows, pts, model)]
            g["rows"] = [rows]
        trials[mode] = {
            s: summarize([g for g in games.values() if s in ("all", g["sport"])], 0)
            for s in ["soccer", "tennis", "basketball", "all"]
        }
        for s, r in trials[mode].items():
            print(
                mode,
                s,
                r["found"],
                r["visible"],
                r["3"]["hits"],
                r["3"]["n"],
                round(r["ms"][0], 1),
                flush=True,
            )
    (OUT.parent / "hd" / "test.json").write_text(json.dumps(trials, indent=2))


if __name__ == "__main__":
    run()
