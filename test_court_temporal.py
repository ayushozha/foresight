import json
from pathlib import Path

import numpy as np
import pytest

from court_gate import describe
from court_temporal import ROOT, CourtDetector, source, stack
from livehd_audit import digest
from server import app


def test_causal_planes_and_input_guard():
    im = np.full((10, 20, 3), 120, np.uint8)
    cold, gray = stack(im, None, None)
    assert np.array_equal(cold[:, :, 3], gray)
    assert np.array_equal(cold[:, :, 4], gray)
    changed = im.copy()
    changed[:] = 0
    frame, _ = stack(changed, gray, None)
    assert np.array_equal(frame[:, :, 3], gray)
    assert not frame[:, :, 4].any()
    with pytest.raises(ValueError):
        next(source(1))


def test_checkpoint_and_reset():
    artifact = json.loads((ROOT / "initial.json").read_text())
    for p, sha in artifact["files"].items():
        assert digest(Path(p)) == sha
    detector = CourtDetector(ROOT / artifact["winner"])
    seq, _ = next(source(2))
    assert np.isfinite(describe(seq[0])).all()
    first = detector.logits(seq[0])
    for frame in seq[1:4]:
        detector.logits(frame)
    detector.reset()
    assert np.array_equal(first, detector.logits(seq[0]))


def test_repeat_metrics_and_routing():
    from livehd_web import engine_type

    with app.test_request_context("/live/run?model=court"):
        assert engine_type().__name__ == "CourtStream"
    data = app.test_client().get("/live/unified").get_json()
    for record in data["courts"].values():
        result = record["after"]
        assert sum(record["routes"].values()) == result["frames"]
        assert (
            sum(result.get(k, 0) for k in ("found", "missing", "wrong"))
            == record["before"]["visible"]
        )
