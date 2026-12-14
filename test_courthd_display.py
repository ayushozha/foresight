import json

import numpy as np
import pytest

import courthd_display as display
from courthd_coverage import evaluate, verify
from motionhd import HORIZONS, VARIANTS


def test_packet_discard_only_outside_timeline(monkeypatch):
    packets = [dict(pts=i, flags="___") for i in [1, 0, 2]] + [dict(pts=3, flags="_D_")]
    stream = dict(time_base="1/25", nb_frames="4", duration_ts=3, start_pts=0)
    frames = [dict(best_effort_timestamp=i) for i in range(3)]

    def inspect(path, mode, fields):
        return (
            dict(packets=packets, streams=[stream])
            if mode == "packets"
            else dict(frames=frames)
        )

    monkeypatch.setattr(display, "ffprobe", inspect)
    result = display.timeline(None)
    assert result["ms"] == [0.0, 40.0, 80.0] and len(result["discarded"]) == 1
    packets[-1]["pts"] = 2
    with pytest.raises(ValueError):
        display.timeline(None)
    packets[-1]["pts"] = 3
    frames.pop()
    with pytest.raises(ValueError):
        display.timeline(None)


def test_rows_and_clocks():
    times = [0, 33.33, 66.67]
    rows = {k: [dict(frame=i) for i in range(len(times))] for k in display.ENGINES}
    d = dict(times=times, rows=rows)
    clock = dict(ms=times.copy(), pts=[0, 1, 2])
    display.check(d, clock)
    times[1] += 1
    with pytest.raises(AssertionError):
        display.check(d, clock)
    times[1] -= 1
    rows["before"].pop()
    with pytest.raises(ValueError):
        display.check(d, clock)


def test_all_failures_count():
    times = np.arange(61) * 100.0
    labels = [dict(ball=[0, 0]) for _ in times]
    rows = [
        dict(
            source="test",
            ms=10,
            score=0.9,
            ball=[0, 0],
            variants={v: [[0, 0]] * len(HORIZONS) for v in VARIANTS},
        )
        for _ in times
    ]
    rows[0].update(ball=None, variants={})
    rows[1].update(ball=[90, 90])
    rows[2]["variants"]["both"] = [[33, 0]] * len(HORIZONS)
    m = evaluate([(rows, 10, times, labels)])
    assert m["detection"]["missing"] == m["detection"]["wrong"] == 1
    for h in HORIZONS:
        r = m["horizons"][str(h)]
        assert r["abstain"] == r["wrong_start_with_forecast"] == 1
        assert r["variants"]["both"]["misses"] == 3
        assert r["variants"]["linear"]["misses"] == 2
    json.dumps(m, allow_nan=False)


def test_final_integrity():
    if not (display.FOLDER / "references.json").exists():
        pytest.skip("Complete blind replay required")
    names = verify(True)
    assert len(names) == 10
