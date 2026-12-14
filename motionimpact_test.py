import json

import numpy as np

from motionfinal import Predictor as Baseline
from motionfinal_fit import digest
from motionimpact import BRANCHES, HORIZONS, ROOT, VARIANTS, WEIGHTS, Predictor
from motionimpact_fit import apply, collect


def player(x=160):
    return dict(x=x, y=58, w=25, h=100, id=1)


def test_no_players_is_parent():
    old, new = Baseline(), Predictor()
    for point in [[80, 100], [90, 100], [100, 100], None, None, None, None]:
        assert new.update(point) == old.update(point)


def test_interaction():
    old, new = Baseline(), Predictor()
    for x in [80, 90, 100]:
        base = old.update((x, 100), [player()])
        result = new.update((x, 100), [player()])
    assert result["pred"] == result["paths"]["forecast"] == result["variants"]["both"]
    assert tuple(result["variants"]) == VARIANTS
    assert 0 < result["moving_contact_support"] < 1
    for v in VARIANTS[:2]:
        assert result["variants"][v] == base["variants"][v]
    for name in BRANCHES:
        assert np.shape(result["paths"][name]) == (len(HORIZONS), 2)
    for name in ("carry", "ricochet"):
        assert np.allclose(result["paths"][name][0], result["paths"]["free"][0])
        assert result["paths"][name][-1][0] < result["paths"]["free"][-1][0]
    assert np.max(result["spin_half_span_px"]) > 0
    json.dumps(result, allow_nan=False)


def test_fit_parity():
    model = json.loads(WEIGHTS.read_text())
    predictor = Predictor()
    records = [
        (
            0,
            i == 0,
            np.array([80.0 + i * 5, 100.0]),
            [player(160 + i)],
            np.array([0.5, 0]),
            None,
        )
        for i in range(10)
    ]
    kept, b, x, _ = collect(records, model)
    values = [predictor.update(p, q, s) for _, _, p, q, s, _ in records]
    w = np.array([model["impact"]["weights"][v] for v in VARIANTS[2:]])
    forecast = b[:, 2:] + np.einsum("vhb,nvhbd->nvhd", w, x)
    actual = np.array([[values[i]["variants"][v] for v in VARIANTS[2:]] for i in kept])
    np.testing.assert_allclose(actual, forecast)


def test_fold_isolation():
    rng = np.random.default_rng(14)
    size = 36
    known = np.arange(size) < 24
    old = rng.normal(size=(size, 6, 5, 2))
    features = rng.normal(size=(size, 4, 5, 6, 2))
    truth = rng.normal(size=(size, 5, 2))
    _, w = apply(old, features, truth, known)
    truth[~known] += 1e5
    _, w2 = apply(old, features, truth, known)
    assert w == w2


def test_fold_ledger():
    report = json.loads((ROOT / "cv.json").read_text())
    assert report["model_sha"] == digest(WEIGHTS)
    for i, h in enumerate(HORIZONS):
        scores = report["metrics"][str(h)]
        assert tuple(scores) == VARIANTS
        b, c = scores["both"].values()
        assert report["selected"][i] == (
            c["mean_px"] < b["mean_px"] and c["hits"] >= b["hits"]
        )
        for v in VARIANTS:
            for item in scores[v].values():
                assert item["hits"] <= item["n"] <= item["eligible"]
                for field in ("hits", "n", "eligible"):
                    assert sum(fold[field] for fold in item["by_fold"]) == item[field]
