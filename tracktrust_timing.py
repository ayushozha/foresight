"""Time the advisory call only, using actual development images and known centers as probes."""

import json
import time

import numpy as np

from scenefinal import predict
from tracktrust import ROOT, TrackTrust
from tracktrust_collect import trials

if __name__ == "__main__":
    costs = []
    for i, (_, reset, frame, target) in enumerate(trials()):
        if reset:
            trust = TrackTrust()
            scene = predict(frame)
        if len(target) != 1:
            continue
        row = dict(frame=i, scene=scene, score=0.5, ball=target[0])
        t = time.perf_counter_ns()
        trust.update(frame, row)
        costs.append((time.perf_counter_ns() - t) / 1e6)
    report = dict(
        n=len(costs), median_ms=np.median(costs), p95_ms=np.percentile(costs, 95)
    )
    print(report)
    (ROOT / "timing.json").write_text(json.dumps(report))
