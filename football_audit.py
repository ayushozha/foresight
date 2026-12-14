"""One immutable prediction pass, then join external SoccerNet annotations."""

import configparser
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

from football import Tracks
from football_source import ROOT
from sprint_fit import HORIZONS


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    plan = json.loads((ROOT / "plan.json").read_text())
    assert digest(ROOT / "freeze.json") == plan["freeze"]
    for p, h in json.loads((ROOT / "freeze.json").read_text()).items():
        assert digest(p) == h, p
    return plan


def predict(plan):
    all_rows = {}
    for clip in plan["clips"]:
        windows = {}
        for start in plan["windows"]:
            tr = Tracks()
            rows = []
            for j in range(start, start + plan["frames"]):
                p = ROOT / clip / f"{j:06d}.jpg"
                im = cv.imread(str(p))
                if im is None:
                    raise FileNotFoundError(p)
                rows.append(tr.update(cv.resize(im, (1280, 720))))
            windows[str(start)] = rows
        all_rows[clip] = windows
    verify()
    with (ROOT / "predictions.json").open("x") as f:
        json.dump(all_rows, f)


def annotations(clip):
    meta = configparser.ConfigParser(interpolation=None)
    meta.read([ROOT / clip / "gameinfo.ini", ROOT / clip / "seqinfo.ini"])
    info = meta["Sequence"]
    ids = {
        int(k.split("_")[-1])
        for k, v in info.items()
        if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
    }
    xy = defaultdict(dict)
    with (ROOT / clip / "gt.txt").open() as f:
        for row in csv.reader(f):
            j, i = map(int, row[:2])
            if i in ids:
                x, y, w, h = map(float, row[2:6])
                xy[j][i] = [
                    (x + w / 2) * 1280 / int(info["imwidth"]),
                    (y + h / 2) * 720 / int(info["imheight"]),
                ]
    return info["gameid"], xy


def measure(rows, truth, plan):
    stats = Counter()
    radius = plan["hit_radius_720p"]
    for i in range(plan["warmup"], len(rows)):
        r = rows[i]
        stats["frames"] += 1
        if not truth[i]:
            stats["unlabeled"] += 1
            stats["unverified"] += int(r is not None)
            continue
        stats["visible"] += 1
        key = min(truth[i], key=lambda k: dist(r["p"], truth[i][k])) if r else None
        correct = bool(r and dist(r["p"], truth[i][key]) <= radius)
        stats["found" if correct else "wrong" if r else "missing"] += 1
        for h in plan["horizons"]:
            if i + h >= len(rows) or not truth[i].keys() & truth[i + h].keys():
                continue
            stats[f"n{h}"] += 1
            if not correct or key not in truth[i + h]:
                continue
            end = truth[i + h][key]
            linear = np.array(r["p"]) + h * (np.array(r["p"]) - r["trace"][-3]) / 2
            stats[f"hit{h}"] += int(dist(r["pred"][HORIZONS.index(h)], end) <= radius)
            stats[f"linear{h}"] += int(dist(linear, end) <= radius)
    return stats


def score(plan):
    data = json.loads((ROOT / "predictions.json").read_text())
    assert sorted(data) == plan["clips"]
    total = Counter()
    windows = []
    for clip, g in data.items():
        game, xy = annotations(clip)
        for start in plan["windows"]:
            rows = g[str(start)]
            assert len(rows) == plan["frames"]
            truth = [xy[start + j] for j in range(len(rows))]
            stats = measure(rows, truth, plan)
            total.update(stats)
            windows.append(
                dict(
                    clip=clip,
                    game=game,
                    start=start,
                    stats=stats,
                    truth=truth,
                    rows=rows,
                )
            )
    report = dict(
        total=total,
        plan=plan,
        games=len(set(w["game"] for w in windows)),
        windows=windows,
        hash=digest(ROOT / "predictions.json"),
    )
    print(total, report["games"], len(windows))
    (ROOT / "score.json").write_text(json.dumps(report))


if __name__ == "__main__":
    plan = verify()
    if not (ROOT / "predictions.json").exists():
        predict(plan)
    score(plan)
