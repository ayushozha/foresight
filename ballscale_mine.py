"""Mine hard negatives and positive centers on the training partition exclusively."""

import json

import cv2 as cv

from ballfinal import Joint
from ballfinal_data import ROOT as PRIOR
from ballfinal_data import jobs, path_of, source
from ballscale_patches import ROOT, peaks


def mine():
    plan = json.loads((PRIOR / "plan.json").read_text())
    paths = {p for _, _, p in jobs("train")} | set(plan["train_replay"])
    training = [s for s in source.samples() if s["filepath"] in paths]
    assert len(training) == len(paths) and all(
        s["match"] in plan["train_matches"] for s in training
    )
    assert not paths & {
        f for k in ("test", "reserve", "dev") for _, _, f in source.jobs(k)
    }
    detector = Joint("expanded")
    records = []
    for row in training:
        centers = []
        for obj in row["ground_truth"]["detections"]:
            if obj["label"] == "Ball":
                x, y, w, h = obj["bounding_box"]
                centers.append(
                    [(x + w / 2) * 1280, (y + h / 2) * 720, w * 1280, h * 720]
                )
        image = cv.imread(str(path_of(row["filepath"])))
        detector.reset()
        z = detector.logits(image)
        coords, strength = peaks(z, 24)
        xy = (coords * 4 + 1.5) * (4 / 3)
        records.append(
            {
                "path": row["filepath"],
                "match": row["match"],
                "targets": centers,
                "proposals": xy.tolist(),
                "scores": strength.astype(float).tolist(),
            }
        )
        if len(records) % 100 == 0:
            print(len(records), flush=True)
    (ROOT / "proposals.json").write_text(json.dumps(records))


if __name__ == "__main__":
    mine()
