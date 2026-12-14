import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from rematch import OUT
from rematch_specialist import rally
from sprint_motion import forecast
from sprint_native import project


def test_new_model_projection():
    path = OUT / "motion.json"
    model = json.loads(path.read_text())
    assert all(min(r) > 0 for r in model["train_counts"])
    native = project([10, 8, 2, 0, 3, 1, 1, 1], path)
    expected = forecast([[3, 5], [6, 6], [10, 8]], [[1, 1], [1, 1]], model)
    np.testing.assert_allclose(native, expected)


def test_static_court():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[220:225, 500:505] = 255
    assert rally(frame, frame, None) is None
    p, _, _ = rally(frame, np.zeros_like(frame), None)
    np.testing.assert_allclose(p, [200.8, 88.8])


def test_validation_freeze():
    d = json.loads((OUT / "validation.json").read_text())
    for path, expected in d["freeze"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == expected
    review = json.loads((OUT / "review.json").read_text())
    assert not {g["sha"] for g in d["games"].values()} & {
        g["sha"] for g in review["games"].values()
    }
    for sport, results in d["summary"].items():
        before, after = results
        assert before["visible"] == after["visible"]
        for model in results:
            assert (
                model["wrong"] + model["found"] + model["missing"] == model["visible"]
            )
            for h in ("1", "3", "6"):
                assert model[h]["hits"] <= before[h]["n"] == after[h]["n"]
                assert model[h]["known"] <= model[h]["starts"]
