"""Post-commit same-video reference. No label input or tuning."""

import json
from pathlib import Path
from time import perf_counter

import cv2 as cv

from courthd_blind import FOLDER, ROOT
from detect import ROOT as MODELS
from detect import boxes
from gsr_predict import bind
from livehd_audit import digest, save

DEST = Path("results/tennis_reference")


def center(objects, w, h):
    ball = max(
        (o for o in objects if o["kind"] == "ball"),
        key=lambda x: x["conf"],
        default=None,
    )
    if ball is None:
        return None
    return [1280 * ball["x"] / w, 720 * ball["y"] / h]


def main():
    DEST.mkdir(exist_ok=True)
    videos = json.loads((ROOT / "videos.json").read_text())
    files = [
        Path(__file__),
        Path("detect.py"),
        MODELS / "yolo11n.onnx",
        ROOT / "videos.json",
        FOLDER / "display_commit.json",
    ]
    bind(
        DEST / "freeze.json",
        {
            "files": {str(p): digest(p) for p in files},
            "rule": "Existing detect.boxes default input 960, COCO sports ball score >=0.07, highest retained score, no tracking or gap interpolation. All presentation frames, both CSV policies. Retrospective comparison.",
        },
    )
    commits = {}
    for name, expected in videos.items():
        src = ROOT / name
        assert digest(src) == expected
        target = DEST / (name + ".json")
        if not target.exists():
            video = cv.VideoCapture(str(src))
            times = json.loads((FOLDER / (name + ".pts.json")).read_text())["ms"]
            rows = []
            try:
                for stamp in times:
                    ok, im = video.read()
                    if not ok or abs(video.get(cv.CAP_PROP_POS_MSEC) - stamp) > 0.001:
                        raise ValueError((name, len(rows), stamp))
                    h, w = im.shape[:2]
                    t = perf_counter()
                    point = center(boxes(im), w, h)
                    rows.append([point, (perf_counter() - t) * 1000])
                assert not video.read()[0]
            finally:
                video.release()
            save(target, {"size": [h, w], "rows": rows})
        commits[name] = digest(target)
        print(name, flush=True)
    bind(
        DEST / "commit.json", {"freeze": digest(DEST / "freeze.json"), "files": commits}
    )


if __name__ == "__main__":
    main()
