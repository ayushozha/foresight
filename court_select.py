"""One development-only checkpoint selection before evaluating other sports."""

import sys
from collections import Counter
from math import dist
from pathlib import Path

from court_temporal import DEV, ROOT, CourtDetector, source
from livehd_audit import digest, save


def choose(stage):
    assert stage in ("initial", "expanded")
    scores = {}
    for n in [800, 1600, 2400]:
        name = f"{stage}-{n}.onnx"
        detector = CourtDetector(ROOT / name)
        counts = Counter()
        for game in DEV:
            for seq, pts in source(game, stage == "expanded"):
                detector.reset()
                for im, p in zip(seq, pts, strict=True):
                    result = detector.update(im)
                    if min(p) < 0:
                        counts["unknown"] += 1
                        counts["unverified"] += int(result is not None)
                        continue
                    counts["labeled"] += 1
                    if result is None:
                        counts["missing"] += 1
                    else:
                        error = dist(result[:2], p) * 2.5
                        counts["hit" if error <= 32 else "wrong"] += 1
                        counts["tight"] += int(error <= 8)
        scores[name] = counts
    winner = max(
        scores,
        key=lambda k: (scores[k]["hit"], scores[k]["tight"], -scores[k]["unverified"]),
    )
    print(winner, scores, flush=True)
    paths = [
        Path(__file__),
        Path("court_temporal.py"),
        Path("court_train.py"),
        Path("court_training_data.py"),
        Path("court_gate.py"),
        ROOT / "scene.joblib",
        ROOT / winner,
    ]
    save(
        ROOT / (stage + ".json"),
        dict(winner=winner, scores=scores, files={str(p): digest(p) for p in paths}),
    )


if __name__ == "__main__":
    choose(sys.argv[1])
