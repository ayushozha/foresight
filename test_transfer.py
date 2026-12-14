import pytest

from motionhd import VARIANTS
from transfer_inputs import groups
from transfer_score import align, score


def test_sparse_targets_and_missing_forecasts():
    rows = [{"source": "test", "ball": [64, 64], "variants": {}} for _ in range(11)]
    rows[0]["variants"] = {k: [[64, 64]] * 5 for k in VARIANTS}
    truth, n = align(
        [{"Frame": i, "Visibility": 1, "X": 96, "Y": 96} for i in [0, 1, 3, 10]],
        len(rows),
        (1920, 1080),
    )
    r = score(rows, truth, 10)
    assert n == 4 and r["paired"]["unlabeled"] == 7
    assert r["endpoint"]["n100"] == 3 and r["paired"]["n100"] == 1
    assert r["endpoint"]["abstain100"] == 2
    assert r["paired"]["physics100"] == r["endpoint"]["both100"] == 1
    with pytest.raises(ValueError):
        align([{"Frame": 11}], 11, (1920, 1080))


def test_distinct_matches_and_no_overlap():
    clips = [{"clip_uid": i, "sport": "test", "match_id": i // 2} for i in range(14)]
    a = groups(
        {"sports": ["test"], "splits": {"test": list(range(14))}, "clips": clips}
    )
    assert [v["clip_uid"] for v in a["pilot"]] == [0, 2, 4, 6, 8]
    assert len(a["remaining"]) == 9
