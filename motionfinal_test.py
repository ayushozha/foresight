import json

import numpy as np

from motionfinal import HORIZONS, ROOT, VARIANTS, Predictor, Previous, pressure, support
from motionfinal_fit import digest, scene_features, training_arrays
from motionhd_fit import MIXES, datasets, features, fit


def test_source_and_refit():
    model = json.loads((ROOT / "model.json").read_text())
    replay = json.loads((ROOT / "replay.json").read_text())
    for path, hashvalue in replay["hashes"].items():
        assert digest(ROOT / path) == hashvalue
    groups = training_arrays()
    assert {g[0] for g in groups} == set(range(60, 75))
    for j, (ms, z, folds) in enumerate(datasets()):
        assert len(set(folds)) == 5
        z.pop("guard")
        extra, _, _ = scene_features(groups, ms, z["real"])
        rows = {}
        for src, a in z.items():
            x, y = features(a, ms, True)
            ctx = extra if src == "real" else np.zeros((len(x), extra.shape[1]))
            rows[src] = np.column_stack((x, ctx)), y
        for name, mix in MIXES.items():
            actual = np.asarray(model["context_coef"][name][j])
            if not model["use_context"][j]:
                assert not actual.any()
            else:
                expected = fit(rows, mix) * ms * 0.4
                base = np.asarray(model["coef"][name][j])
                expected[: len(base)] -= base
                np.testing.assert_allclose(expected, actual, atol=1e-7)


def test_selection_requires_both_metrics():
    cv = json.loads((ROOT / "cv.json").read_text())
    replay = json.loads((ROOT / "replay.json").read_text())
    assert cv["folds"] == [list(range(i, i + 3)) for i in range(60, 75, 3)]
    for i, h in enumerate(HORIZONS):
        selected = []
        for report in [cv, replay]:
            d = report["metrics"][str(h)]["both"]
            selected.append(
                d["context"]["mean_px"] < d["prior"]["mean_px"]
                and d["context"]["hits"] >= d["prior"]["hits"]
            )
        assert replay["use_context"][i] == all(selected)


def trial(cls, k=1, boxes=True):
    pred = cls(width=1280 * k, height=720 * k)
    for i in range(8):
        players = (
            [
                {
                    "x": k * (190 + 120 * j + i),
                    "y": k * (130 + 20 * j),
                    "w": k * 30,
                    "h": k * (60 + 10 * j),
                }
                for j in range(7)
            ]
            if boxes
            else []
        )
        row = pred.update((k * (500 + 11 * i), k * 270), players, shift=(k, 0))
    return row


def test_six_ablations_and_legacy():
    a = trial(Predictor)
    b = trial(Previous)
    assert tuple(a["variants"]) == VARIANTS
    assert a["pred"] == a["paths"]["forecast"] == a["variants"]["both"]
    assert a["variants"]["linear"] == b["variants"]["linear"]
    assert a["variants"]["both"][-1] == b["variants"]["both"][-1]
    assert a["variants"]["physics"] != b["variants"]["physics"]
    assert trial(Predictor, boxes=False)["pred"] == trial(Previous, boxes=False)["pred"]
    assert 0 <= a["contact_support"] <= 1
    assert len(a["radius80_px"]) == len(HORIZONS)
    assert a["field"]["local_pixels_per_meter"] > 0
    assert json.dumps(a, allow_nan=False)


def test_pixel_scaling_and_stationary_support():
    a = trial(Predictor)
    b = trial(Predictor, 1.5)
    for name in VARIANTS:
        np.testing.assert_allclose(
            np.array(a["variants"][name]) * 1.5, b["variants"][name]
        )
    h = np.tile([580.0, 400.0], (1, 4, 1))
    assert support(h).item() == 0
    assert (
        pressure(h, np.zeros((1, 2)), np.array([[[580.0, 358.0, 30.0, 100.0]]])).item()
        == 1
    )
    assert (
        pressure(h, np.zeros((1, 2)), np.array([[[980.0, 358.0, 30.0, 100.0]]])).item()
        < 0.01
    )
