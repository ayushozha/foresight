from types import SimpleNamespace

import pytest

from livehd_web import gates
from server import app
from tennis_compare import evaluate
from tennis_kalman import forecasts
from tennis_reference import center


def test_center_and_abstention():
    assert center([], 1280, 720) is None
    people = [
        dict(kind="person", conf=0.99),
        dict(kind="ball", conf=0.3, x=200, y=300),
        dict(kind="ball", conf=0.6, x=100, y=50),
    ]
    assert center(people, 640, 360) == [200, 100]
    d = evaluate(
        [{"ball": [200, 100]}] * 3,
        [{}] * 3,
        [0, 100, 200],
        [[None, 2], [[4, 5], 3], [[200, 100], 1]],
        False,
    )
    assert (d["found"], d["wrong"], d["missing"]) == (1, 1, 1)


def test_causal_kalman_gap_and_failure_count():
    rows = [{"ball": [10, 20]}, {"ball": [10, 20]}, {"ball": None}, {"ball": [10, 20]}]
    times = [0, 100, 200, 300]
    pred = list(forecasts(rows, times))
    assert pred[0] is pred[2] is pred[3] is None
    assert pred[1] == [[10, 20]] * 5
    assert pred[:2] == list(forecasts(rows[:2], times[:2]))
    d = evaluate([{"ball": [10, 20]}] * 4, rows, times, pred, True)
    assert (d["n100"], d["hits100"], d["abstain100"]) == (3, 1, 2)


def test_both_score_policies():
    report = app.test_client().get("/live/tennis-report").get_json()
    for policy in ("literal", "report"):
        r = report[policy]
        m = r["after"]
        assert (
            sum(pair[1]["found"] for pair in r["clips"].values())
            == m["detection"]["found"]
        )
        for key, data in m["horizons"].items():
            assert data["eligible"] == r["tennis_kalman"]["n" + key]
    assert (
        report["literal"]["after"]["detection"]["visible"]
        > report["report"]["after"]["detection"]["visible"]
    )


@pytest.mark.parametrize("token,status", [("other", 409), ("right", 200)])
def test_pitch_requires_matching_lock(monkeypatch, token, status):
    monkeypatch.setitem(
        gates,
        "mock",
        SimpleNamespace(
            closed=False,
            waiting="locked",
            receipt={"sha256": "right"},
            pitch=("right", 1, None, []),
        ),
    )
    r = app.test_client().post(
        "/live/pitch/mock?lock=" + token, headers={"X-Foresight": "local"}
    )
    assert r.status_code == status
    if status == 200:
        assert not r.json["players"] and r.json["size_m"] is None
