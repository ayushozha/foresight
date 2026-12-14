"""Test with constructed boxes only. No access to reserved labels."""

import pytest

from gsr_predict import bind
from gsr_score import labels, replay


def test_label_alignment_and_distinct_players():
    box = dict(x_center=75, y_center=150, w=6, h=12)
    images = [
        dict(
            file_name=f"{i:06d}.jpg",
            image_id=i,
            width=1920,
            height=1080,
            is_labeled=True,
        )
        for i in (2, 1)
    ]
    data = dict(
        images=images,
        annotations=[
            dict(category_id=c, track_id=c, image_id=1, bbox_image=box)
            for c in (1, 2, 3, 4)
        ],
    )
    ball, people = labels(data, dict(first=1, last=2))
    assert ball == [{4: [50, 100]}, {}]
    assert people == [{1: [50, 100, 4, 8], 2: [50, 100, 4, 8]}, {}]
    images.pop()
    with pytest.raises(KeyError):
        labels(data, dict(first=1, last=2))


def test_lock_and_replay(tmp_path):
    path = tmp_path / "lock.json"
    bind(path, {"hash": 0})
    with pytest.raises(ValueError):
        bind(path, {"hash": 1})
    row = dict(ball=None, people=[], score=0, shift=[0, 0], variants={})
    assert replay([dict(model=row)], "model", 25)[0]["variants"] == {}
    row["variants"] = {"both": [[0, 0]]}
    with pytest.raises(ValueError):
        replay([dict(model=row)], "model", 25)
