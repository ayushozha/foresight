"""Read only the pre-existing development subsets and replay entire sources."""

import configparser
import json

import cv2 as cv
import numpy as np

from ballhd_data import DEV, WINDOWS
from ballhd_data import ROOT as BALL
from court_training_data import DEV as TENNIS
from cricketnext_eval import get_image, labels, split
from impact_stream import ImpactStream
from sprint_data import D, sequence
from tracktrust import KEYS, ROOT, TrackTrust


def football(folder):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read([folder / "gameinfo.ini", folder / "seqinfo.ini"])
    info = cfg["Sequence"]
    ids = {
        int(k.split("_")[-1])
        for k, v in info.items()
        if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
    }
    a = np.loadtxt(folder / "gt.txt", delimiter=",")
    a = a[np.isin(a[:, 1], list(ids))]
    for j in WINDOWS:
        for i in range(j, j + 16):
            targets = [
                [
                    (x + w / 2) * 1280 / int(info["imwidth"]),
                    (y + h / 2) * 720 / int(info["imheight"]),
                ]
                for _, _, x, y, w, h in a[a[:, 0] == i, :6]
            ]
            yield i == j, cv.imread(str(folder / f"{i:06d}.jpg")), targets


def trials():
    assert DEV == ["SNMOT-075", "SNMOT-076", "SNMOT-077"] and TENNIS == (8, 10)
    for clip in DEV:
        for reset, image, targets in football(BALL / clip):
            yield clip, reset, image, targets
    for sport, games in [("basket", [5]), ("tennis", TENNIS)]:
        for game in games:
            group = f"train-{sport}-{game}-1"
            x, y = sequence(D / (group + ".npz"))
            for i, (im, t) in enumerate(zip(x[..., ::-1].copy(), y, strict=True)):
                yield group, i == 0, im, [t * 2.5] if t[0] >= 0 else []
    for row in split("dev"):
        assert row["split"] == "dev"
        yield "cricket-" + row["source"], True, get_image(row), labels(row)


def run():
    cv.setNumThreads(1)
    out = []
    group = None
    model = ImpactStream(25)
    for k, reset, image, targets in trials():
        if reset:
            model.skip(60)
            model.index = 0
            model.predictor = type(model.predictor)(fps=model.fps)
            advisory = TrackTrust()
        if group != k:
            print(k, len(out), flush=True)
            group = k
        row = model.step(image)
        features = advisory.features(image, row)
        correct = False
        if features is not None:
            correct = bool(
                len(targets) == 1
                and np.linalg.norm(np.asarray(row["ball"]) - targets[0]) <= 32
            )
        out.append(
            dict(
                source=k,
                labels=len(targets),
                correct=correct,
                features=None if features is None else features.tolist(),
                route=row["source"],
            )
        )
    (ROOT / "development.json").write_text(
        json.dumps(dict(features=KEYS, rows=out), allow_nan=False)
    )
    print("recorded", len(out))


if __name__ == "__main__":
    run()
