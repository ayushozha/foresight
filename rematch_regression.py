"""Replay the original 44 clips. These are development data now."""

import json

import cv2 as cv
import numpy as np

from rematch import OUT, ROOT, D, boxes, forecast, movement, sequence
from rematch_specialist import specialist
from sprint_compare import digest
from sprint_eval import score


def replay():
    m = json.loads((OUT / "motion.json").read_text())
    rows = json.loads((ROOT / "routed.json").read_text())["results"]
    for row in rows:
        p = (ROOT / "extra" if row["fresh"] else D) / (row["name"] + ".npz")
        assert digest(p) == row["digest"]
        frames, pts = sequence(p)
        last = None
        hist = []
        cam = []
        preds = []
        for i, im in enumerate(frames):
            frame = cv.resize(im, (1280, 720))
            past = frames[max(0, i - 1)]
            cam.append(movement(past, im))
            prev = hist[-1] if hist else None
            point, _, source = specialist(
                frame, last if last is not None else frame, im, past, prev, boxes(frame)
            )
            if (
                point is None
                or prev is not None
                and np.linalg.norm(np.subtract(prev, point)) > 75
            ):
                hist.clear()
            if point is not None:
                hist.append(point)
            pred = forecast(hist[-3:], cam[-2:], m).tolist() if len(hist) >= 3 else None
            preds.append(dict(p=point, pred=pred, camera=cam[-1], source=source))
            last = frame
        row["specialist"] = score(preds, pts, m)
    (OUT / "regression.json").write_text(json.dumps(rows))
    for sport in ["basket", "tennis", "soccer", "fresh", "all"]:
        sel = [
            r
            for r in rows
            if sport in ("all", r["sport"]) or sport == "fresh" and r["fresh"]
        ]
        for model in ["auto", "specialist"]:
            group = [r[model] for r in sel]
            print(
                sport,
                model,
                *[
                    sum(r[key] for r in group)
                    for key in ["visible", "found", "wrong", "absentFalse"]
                ],
                *[
                    sum(r["errors"]["3"][key] for r in group)
                    for key in ["eligible", "hits"]
                ],
            )


if __name__ == "__main__":
    replay()
