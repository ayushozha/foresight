import json

import numpy as np
import pytest

from motionhd import HORIZONS, ROOT, TIMES, VARIANTS, Predictor, airborne
from motionhd_fit import windows


def play(fps=25, scale=1):
    pred = Predictor(fps=fps, width=1280 * scale, height=720 * scale)
    for i in range(fps + 1):
        r = pred.update((scale * (220 + 250 * i / fps), scale * 300))
    return r


def test_linear_and_fps():
    a = play()
    assert tuple(a["variants"]) == VARIANTS
    assert HORIZONS == (100, 250, 500, 1000, 2000)
    assert a["pred"] == a["variants"]["both"]
    np.testing.assert_allclose(
        np.array(a["variants"]["linear"])[:, 0], 470 + TIMES * 250
    )
    for fps, k in ((24, 1), (30, 1.5), (60, 0.5)):
        b = play(fps, k)
        for label, path in a["variants"].items():
            np.testing.assert_allclose(
                np.array(b["variants"][label]) / k, path, atol=1e-7
            )
    assert len({json.dumps(v) for v in a["variants"].values()}) == len(VARIANTS)


def test_missing_and_camera():
    p = Predictor()
    assert p.update((200, 200)) is None
    assert p.update((205, 200), shift=(5, 0)) is None
    r = p.update((210, 200), shift=(5, 0))
    np.testing.assert_allclose(r["velocity"], [0, 0])
    for _ in range(5):
        assert p.update(None) is None
    assert p.update((230, 200)) is None
    assert p.update((235, 200)) is None
    assert p.update((1100, 400)) is None


def test_turn_and_collision():
    p = Predictor()
    for i in range(5):
        pl = [dict(x=210 + i, y=158, w=30, h=100)]
        r = p.update((100 + i * 10, 200), players=pl, confidence=0.5)
    assert 0 < r["contact_seconds"] < 0.6 and r["interaction"]
    assert r["players"][0]["id"] == r["contact_player"]
    assert r["players"][0]["velocity"][0] > 0
    assert 0 <= r["confidence"] <= 0.5
    assert r["paths"]["contact"][2][0] < r["variants"]["linear"][2][0]
    before = json.dumps(r, allow_nan=False)
    revised = p.update((112, 200), players=pl)
    assert revised["interaction"] and revised["velocity"][0] < 0
    assert json.dumps(r) == before
    assert revised["pred"] != r["pred"]
    p.update(None, players=pl)
    assert p.player_predictions and p.field["pixels_per_meter"] > 0


def test_gravity_spin_and_bounce():
    p = np.array([0.0, 100.0])
    v = np.array([200.0, 0.0])
    a, b, c = [airborne(p, v, 40.0, spin, 150.0) for spin in (-0.32, 0.0, 0.32)]
    assert p[1] < a[0, 1] < b[0, 1] < c[0, 1]
    assert np.all(b[:, 1] <= 150.0)
    assert np.any(np.diff(b[:, 1]) < 0)


def test_sampling_and_sources():
    z = np.column_stack((np.arange(100.0), np.full(100, 25.0)))
    w = windows(z, 25, 100)
    np.testing.assert_allclose(w[:, -1, 0] - w[:, -2, 0], 2.5)
    z[6, :] = np.nan
    assert len(windows(z, 25, 100)) < len(w)
    manifest = json.loads((ROOT / "sources.json").read_text())
    assert {v["key"][:9] for v in manifest["tracks"]["real"]} == {
        f"SNMOT-{i:03d}" for i in range(60, 75)
    }
    model = json.loads((ROOT / "model.json").read_text())
    assert all(
        all(v > 0 for v in group.values()) for group in model["samples"].values()
    )
    assert model["mix"]["real"] == {"real": 1.0}
    assert model["mix"]["both"] == model["mix"]["fastpan2"] | model["mix"]["pan2"]
    with pytest.raises(ValueError):
        Predictor(0)


def test_visible_surface():
    from motionhd_field import estimate

    im = np.zeros((288, 512, 3), dtype=np.uint8)
    assert estimate(im)["surface_bounds"] is None
    people = [dict(x=x, y=330, w=25, h=60) for x in (250, 600, 900)]
    for c in [(40, 150, 50), (170, 105, 30), (85, 151, 208)]:
        im[40:240, 48:448] = c
        r = estimate(im, people)
        assert r["visible_size_px"] == [1000, 500]
        assert r["surface_bounds"] == [120, 100, 1120, 600]
        assert r["width_m_est"] == 29.7 and not r["clipped"]
    im[:] = c
    assert estimate(im)["clipped"]


def test_reproducible_fit_and_choice():
    from motionhd_fit import MIXES, archive_sha, datasets, features, fit

    model = json.loads((ROOT / "model.json").read_text())
    cv = json.loads((ROOT / "cv.json").read_text())
    assert archive_sha() == model["archive_sha256"] == cv["archive_sha256"]
    assert (
        cv["selection"]
        == model["augmentation"]
        == min(cv["mean_px"], key=cv["mean_px"].get)
    )
    assert MIXES == model["mix"]
    for j, (h, groups, folds) in enumerate(datasets()):
        assert set(folds) == set(range(5))
        guarded = groups.pop("guard")
        if "guard" in model["augmentation"]:
            groups["fastpan2"] = guarded
        rows = {
            k: features(v, h, "mirror" in model["augmentation"])
            for k, v in groups.items()
        }
        for name, mix in MIXES.items():
            np.testing.assert_allclose(
                fit(rows, mix) * h * 0.4, model["coef"][name][j], atol=1e-7
            )
