"""No external images or labels required."""

import numpy as np

from basketflow_temporal import TemporalDetector
from basketflow_video import order


def light():
    d = TemporalDetector.__new__(TemporalDetector)
    d.strength = 0.65
    d.coef = np.zeros(6)
    d.reset()
    return d


def test_causal_history_and_cuts():
    d = light()
    im = np.zeros((288, 512, 3), np.uint8)
    proposals = np.array(
        [[40.0, 180.0, 12.0, 12.0, 0.45, 640], [200.0, 160.0, 12.0, 12.0, 0.5, 640]]
    )
    prev = proposals.copy()
    assert d.track(im, proposals, 2, np.array([0.8, 0.1]), (0, 0))[0] == 40
    assert d.track(im, proposals, 2, np.array([0.5, 0.6]), (0, 0))[0] == 40
    np.testing.assert_array_equal(prev, proposals)
    d.reset()
    assert d.point is None and d.previous_rows is None
    assert d.track(im, proposals, 2, np.array([0.5, 0.6]), (0, 0))[0] == 200
    assert d.track(im[:200], np.empty((0, 6)), 0, np.array([]), (0, 0)) is None
    assert d.previous_rows is None


def test_order_no_stitching():
    prev = None
    seen = set()
    for name, reset in order("dev"):
        prefix, idx = name.split("_png.")[0].rsplit("-", 1)
        if not reset:
            assert prev[0] == prefix and 0 < int(idx) - prev[1] <= 5
        assert name not in seen
        seen.add(name)
        prev = prefix, int(idx)
    assert len(seen) == 237
