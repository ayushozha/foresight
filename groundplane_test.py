import cv2 as cv
import numpy as np
import pytest

from groundplane import fit, landmarks


@pytest.mark.parametrize("size", [(105, 68), (102, 66)])
def test_ground(size):
    H = np.array([[9.0, 1.0, 30.0], [0.03, 4.0, 50.0], [0.0004, -0.004, 1.0]])
    real = landmarks(size)

    def screen(points):
        return cv.perspectiveTransform(np.array([points], float), H)[0]

    values = np.c_[screen(real), np.ones(len(real))]
    values[4, :2] += 500
    model = fit(values, size)
    assert 5 not in model.inliers
    assert model.fit_rms_m < 0.001
    x, y = screen([[32.0, 21.0]])[0]
    q = model.players(
        [
            {"x": x, "y": y - 15, "h": 30, "id": "A"},
            {"x": -200, "y": 100, "h": 12},
            {"x": 0, "y": 0, "h": 0},
        ]
    )
    assert q[0]["supported"] and q[0]["id"] == "A"
    np.testing.assert_allclose(q[0]["xy_m"], [32.0, 21.0], atol=0.001)
    assert q[1]["xy_m"] is None and q[2]["xy_m"] is None
    # Four points on the halfway line plus a lone flank do not suffice.
    values[:, 2] = 0
    values[[13, 14, 15, 16, 30], 2] = 1
    assert fit(values, size) is None


def test_reject_unsafe():
    assert fit(np.zeros((32, 3))) is None
    assert fit(np.ones((32, 3))) is None
    with pytest.raises(ValueError):
        landmarks((70, 70))
    with pytest.raises(ValueError):
        fit([])


@pytest.mark.parametrize("size", [(105, 68), (102, 66)])
def test_size_from_penalty_area(size):
    from groundplane_size import estimate

    H = np.array([[9.0, 1.0, 30.0], [0.03, 4.0, 50.0], [0.0004, -0.004, 1.0]])
    pixels = cv.perspectiveTransform(landmarks(size)[None], H)[0]
    for side in (slice(0, 13), slice(17, 30)):
        p = np.c_[pixels, np.ones(len(pixels))]
        p[side, 2] = 0
        r = estimate(p)
        assert r["length"]["raw_m"] == pytest.approx(size[0], abs=0.001)
        assert r["width"]["raw_m"] == pytest.approx(size[1], abs=0.001)
    assert estimate(np.zeros((32, 3)))["width"]["raw_m"] is None


def test_inspection(monkeypatch):
    import json

    import groundplane_live as live
    from motionhd import players_step

    image = np.zeros((720, 1280, 3), np.uint8)
    landmarks_px = np.c_[landmarks() * 8 + 40, np.ones(32)]
    monkeypatch.setattr(live, "_detector", lambda: lambda frame: landmarks_px)
    people, _ = players_step(
        [
            {"id": np.int64(4), "x": 400, "y": 260, "w": 20, "h": 40},
            {"x": 1100, "y": 300, "w": 20, "h": 40},
        ],
        [],
        0,
        0.04,
        [0.0, 0.0],
    )
    valid = live.project(image, people)
    json.dumps(valid, allow_nan=False)
    assert valid["inliers"] == 32 and valid["size_m"] == [105, 68]
    np.testing.assert_allclose(valid["players"][0]["xy_m"], [45, 30], atol=0.001)
    assert valid["players"][1]["xy_m"] is None
    assert "_v" not in valid["players"][0]
    landmarks_px[:, 2] = 0
    assert live.project(image, people)["players"] == []
    assert live.project(image[:500], people)["size_m"] is None
