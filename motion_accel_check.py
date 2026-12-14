"""Check the accelerated cricket implementation against the locked CPU run."""

import json
from collections import Counter
from math import dist

import cv2 as cv
import numpy as np

import cricketfinal_eval as e
from livehd_accel import accelerated_cricket
from livehd_audit import ROOT, digest, save


def check():
    assert e.manifest() == json.loads(e.FREEZE.read_text())
    data = json.loads(e.RESULT.read_text())
    assert digest(e.RESULT) == json.loads(e.COMMIT.read_text())["predictions"]
    plan = e.plan()
    detector = e.CricketDetector()
    detector.model = accelerated_cricket(e.ROOT)
    assert detector.model is not None
    timing = []
    out = {}
    for source in ["stills", "synthetic"]:
        counts = Counter()
        shifts = []

        def compare(row, p, t):
            a = row["auto_new"]
            b = p if row["cricket_route"] else a
            counts.update(e.measure(b, t, plan["radius"]))
            counts["changed_presence"] += int((a is None) != (b is None))
            if a is not None and b is not None:
                shifts.append(dist(a, b))

        for r, row in zip(plan[source], data[source], strict=True):
            assert r["key"] == row["key"]
            if source == "stills":
                result = e.predict(detector, cv.imread(str(e.still_paths(r)[0])))
                timing.append(result["ms"])
                compare(row, result["point"], e.still_labels(r))
            else:
                detector.reset()
                labels = json.loads(e.synth_path(r["labels"]).read_text())["frames"]
                by_id = {label["frame"]: label for label in labels}
                assert len(by_id) == len(labels)
                for item, entry in zip(r["images"], row["rows"], strict=True):
                    assert item["rfilename"] == entry["key"]
                    index = int(item["rfilename"].rsplit("_", 1)[1].split(".")[0])
                    label = by_id[index]
                    im = cv.imread(str(e.synth_path(item)))
                    h, w = im.shape[:2]
                    truth = []
                    if label["visible"]:
                        x, y = label["centre_px"]
                        truth = [[1280 * x / w, 720 * y / h]]
                    compare(entry, e.project(detector.update(im), im), truth)
        out[source] = dict(
            stats=counts,
            max_shift=max(shifts, default=None),
            over_one=sum(v > 1 for v in shifts),
        )
    out["stills_ms_p50_p95"] = np.percentile(timing, [50, 95]).tolist()
    print(out)
    save(ROOT / "motion-accel.json", out)


if __name__ == "__main__":
    check()
