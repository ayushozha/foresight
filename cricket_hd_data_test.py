import numpy as np
import pytest

import cricket_hd_data as reference
import cricket_hd_labeled as indexed


def test_all_reference_files():
    rows = reference.plan()["windows"]
    assert [r["key"] for r in rows] == [f"cricket-{i}" for i in range(1, 16)]
    assert sum(row["count"] for row in rows) == 3243
    assert sum(row["previous_transfer"] for row in rows) == 6
    assert sum(row["previous_generation"] for row in rows) == 2
    assert sum(row["variable_fps"] for row in rows) == 14
    for r in rows:
        assert [reference.blob(p) for p in reference.inputs(r)] == [
            r["video_blob"],
            r["reference_blob"],
        ]
        assert len(reference.truth(r)) == r["count"]
        assert np.all(np.diff(r["times_ms"]) > 0)


def test_timestamp_targets():
    row = {"times_ms": [0, 40, 80, 120, 160, 250]}
    assert reference.targets(row)[0].tolist() == [3, 5, -1, -1, -1]
    assert reference.targets(row)[-1].tolist() == [-1] * 5


def test_original_export():
    p = indexed.plan()
    rows = p["windows"]
    ids = [i for r in rows for i in range(r["start"], r["start"] + r["count"])]
    assert len(ids) == len(set(ids)) == 1617
    assert len(rows) == 105
    assert ids == sorted(ids)
    for r in rows:
        assert sum(1 for _ in indexed.frames(r)) == len(indexed.truth(r)) == r["count"]
        assert indexed.targets(r).shape == (r["count"], 5)
        assert np.all(indexed.targets(r)[-1] == -1)
    assert indexed.targets(max(rows, key=lambda r: r["count"]))[0].tolist() == [
        3,
        8,
        15,
        30,
        60,
    ]


def test_bad_reference():
    with pytest.raises(ValueError):
        reference.truth(
            {**reference.plan()["windows"][0], "reference_blob": "different"}
        )
