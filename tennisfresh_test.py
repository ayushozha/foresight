"""Reference conversion and audit integrity checks, no training."""

from collections import Counter

import pytest

from tennisfresh_data import PLAN, ROOT, freeze, read
from tennisfresh_score import parse, predictions, reference, windows


def test_coverage():
    assert freeze() == windows()
    assert len(windows()) == 4
    assert all(row["count"] == 164 for row in read(PLAN)["windows"])


def test_coco_unique():
    row = dict(key="game", first=100, count=4)
    data = dict(
        categories=[dict(id=3, name="sports ball")],
        images=[
            dict(id=i, file_name=f"game-{i:05}.jpg", width=3840, height=2160)
            for i in range(100, 103)
        ],
        annotations=[
            dict(image_id=i, category_id=3, bbox=[30, 60, 12, 12])
            for i in (100, 102, 102)
        ],
    )
    labels, counts = parse(row, data)
    assert labels == [{"ball": [12, 22]}, {}, {}, {}]
    assert counts == Counter(unique=1, no_ball_label=1, ambiguous=1, not_annotated=1)
    data["images"][0]["file_name"] = "wrong-00100.jpg"
    with pytest.raises(ValueError):
        parse(row, data)


def test_committed():
    report = read(ROOT / "report.json")
    for row in windows():
        assert len(reference(row)) == row["count"]
        assert all(
            len(values) == row["count"] for values in predictions(row)["rows"].values()
        )
    assert (
        report["before"]["frames"]
        == report["after"]["frames"]
        == sum(r["count"] for r in windows())
    )
    for field in ["visible", "n100", "n250", "n500", "n1000", "n2000"]:
        assert report["before"].get(field, 0) == report["after"].get(field, 0)
        assert report["after"].get(field, 0) == sum(
            info["unified"].get(field, 0) for info in report["games"].values()
        )


def test_report_replay():
    from tennisfresh_verify import verify_report

    verify_report()
