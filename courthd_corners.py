"""Directly inspect top-right ball references without using either detector's output."""

import csv
import json

import cv2 as cv
import numpy as np

from courthd import ROOT
from courthd_labels import FOLDER, labels


def run():
    groups = []
    records = {}
    for i in range(1, 11):
        name = "video" + str(i)
        clock = json.loads((FOLDER / (name + ".mp4.pts.json")).read_text())
        cap = cv.VideoCapture(str(ROOT / (name + ".mp4")))
        shape = tuple(
            int(cap.get(k)) for k in [cv.CAP_PROP_FRAME_HEIGHT, cv.CAP_PROP_FRAME_WIDTH]
        )
        active, raw, _ = labels(FOLDER / (name + "_ball.csv"), shape, len(clock["pts"]))
        ids = [j for j, entry in enumerate(raw) if entry and not active[j]]
        with (FOLDER / (name + "_player.csv")).open() as f:
            rows = {
                int(r[0].split("_")[1]): np.asarray(
                    [v or "nan" for v in r[1:]], float
                ).reshape(2, 2)
                for r in list(csv.reader(f))[1:]
                if r
            }

        # Count how often both player landmarks independently point at the same corner.
        def both(j):
            return bool(
                j in rows
                and np.all(np.linalg.norm(rows[j] - [shape[1], 0], axis=1) <= 48)
            )

        selected = [ids[0], ids[len(ids) // 2], ids[-1]]
        crops = []
        for j in range(selected[-1] + 1):
            if not cap.grab():
                raise ValueError("Missing frame")
            if j not in selected:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError("Cannot display frame")
            crop = cv.copyMakeBorder(
                im[:100, -144:], 20, 8, 0, 18, cv.BORDER_CONSTANT, value=(32, 32, 32)
            )
            x, y = np.rint(np.array(raw[j]["ball"]) * 1.5).astype(int)
            cv.circle(crop, (x - 1776, y + 20), 10, (0, 220, 255), 1, cv.LINE_AA)
            cv.putText(
                crop,
                f"V{i} frame {j}",
                (5, 15),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
            crops.append(crop)
        cap.release()
        groups.append(np.hstack(crops))
        records[name] = dict(
            selected=selected,
            corner=len(ids),
            both_players_corner_on_markers=sum(both(j) for j in ids),
            both_players_corner_on_active=sum(
                both(j) for j, label in enumerate(active) if label
            ),
            player_labels=len(rows),
        )
    img = np.hstack((np.vstack(groups[:5]), np.vstack(groups[5:])))
    cv.imwrite(str(FOLDER / "corner_check.png"), img)
    (FOLDER / "corner_check.json").write_text(json.dumps(records, indent=1))
    print(
        sum(k["both_players_corner_on_markers"] for k in records.values()),
        sum(k["both_players_corner_on_active"] for k in records.values()),
    )


if __name__ == "__main__":
    run()
