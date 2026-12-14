"""Preflight tests. Never train or write a substitute PAN2 generation."""

from pathlib import Path

import numpy as np
import pytest

import panhd_refit as refit


def test_frozen_historical_groups_and_horizons():
    plan = refit.verify_plan()
    groups, log = refit.historical(plan)
    assert set(groups) == {"real", "fastpan2"}
    assert len(log) == len(plan["fast_keys"])
    for key, item in log.items():
        if "rejected" in item:
            assert item["guarded"] < 53
        else:
            assert key in {entry[0] for entry in groups["fastpan2"]}
    assert tuple(plan["horizons_ms"]) == (100, 250, 500, 1000, 2000)
    for h in refit.HORIZONS:
        for group in groups.values():
            assert any(len(refit.windows(p, fps, h)) for _, fps, p in group)
        with pytest.raises(ValueError, match="Missing pan2"):
            refit.samples(dict(groups, pan2=[]), h)


def test_ablations_only_intended_sources():
    plan = refit.verify_plan()
    mix = refit.mixes(plan["coefficient_weight"])
    assert tuple(mix) == refit.VARIANTS[2:]
    assert mix["real"] == {"real": 1.0}
    assert mix["fastpan2"] == dict(real=1.0, fastpan2=0.2)
    assert mix["pan2"] == dict(real=1.0, pan2=0.2)
    assert mix["both"] == {**mix["pan2"], **mix["fastpan2"]}


def test_track_failures():
    groups, _ = refit.historical(refit.verify_plan())
    _, fps, points = groups["fastpan2"][0]
    with pytest.raises(ValueError, match="short"):
        refit.check_motion(points[:52], fps)
    with pytest.raises(ValueError, match="Insufficient motion"):
        refit.check_motion(np.zeros_like(points), fps)
    for bad in ([np.nan, 5], [1500, 10], [-5, 15], [0, 0]):
        modified = points.copy()
        modified[len(modified) // 2] = bad
        with pytest.raises(ValueError):
            refit.check_motion(modified, fps)


def test_no_reuse_of_public_demo():
    folder = refit.ROOT / "public"
    with pytest.raises(ValueError, match="single continuous"):
        # The two published records cannot serve as one fresh sample.
        from unittest.mock import patch

        with patch.object(
            refit, "read", return_value=refit.read(refit.ROOT / "published.json")
        ):
            refit.validate_extract(folder, {}, "")


def test_no_fit_without_bound_review(monkeypatch, tmp_path):
    monkeypatch.setattr(refit, "DEST", tmp_path)
    monkeypatch.setattr(refit, "ROOT", tmp_path)

    def reject(*_):
        pytest.fail("The solver ran before a verified local clip and review")

    monkeypatch.setattr(refit, "fit", reject)
    with pytest.raises(FileNotFoundError, match="request.json"):
        refit.main(train=True)
    assert not (tmp_path / "model.json").exists()
    with pytest.raises(ValueError, match="Missing review"):
        refit.verify_review({"sha256": {}}, {})
    with pytest.raises(ValueError, match="does not match"):
        refit.verify_review({"sha256": {}}, {"output.mp4": "different"})


def test_no_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(refit, "DEST", tmp_path)
    model = tmp_path / "model.json"
    model.write_text("locked")
    with pytest.raises(FileExistsError):
        refit.main(train=True)
    assert model.read_text() == "locked"


def test_changed_plan_rejected(tmp_path, monkeypatch):
    plan = Path(tmp_path) / "plan.json"
    plan.write_text("{}")
    monkeypatch.setattr(refit, "PLAN", plan)
    with pytest.raises(ValueError, match="plan changed"):
        refit.verify_plan()
