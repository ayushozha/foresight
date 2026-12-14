import json

from hoopsfresh import (
    COUNT,
    LOCK,
    MODELS,
    ROOT,
    SPLIT,
    digest,
    imgs,
    pred,
    score,
    seal,
    truth,
)


def test_continuity_and_reference():
    for i in SPLIT:
        assert len(imgs(i)) == COUNT
        assert [int(p.stem) for p in imgs(i)] == list(range(1, COUNT + 1))
        labels = truth(i)
        assert len(labels) == COUNT
        for row in labels:
            for x, y in row.values():
                assert 0 <= x <= 1280 and 0 <= y <= 720


def test_locked_predictions_and_scores():
    seal()
    record = json.loads((ROOT / "commit.json").read_text())
    assert record["lock"] == digest(LOCK)
    for model in MODELS:
        for i in SPLIT:
            path = pred(model, i)
            assert digest(path) == record["outputs"][str(path)]
            rows = json.loads(path.read_text())
            assert [r["frame"] for r in rows] == list(range(COUNT))
    result = score()
    assert result == json.loads((ROOT / "report.json").read_text())
    for model in MODELS:
        assert result[model.__name__]["total"]["frames"] == COUNT * len(SPLIT)
