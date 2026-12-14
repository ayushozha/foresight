"""Unit tests plus an explicit 27-frame, game-4-only diagnostic when run directly."""

from collections import Counter
from time import perf_counter

import cv2 as cv
import numpy as np
import pytest

import player_accel as pa


def test_coreml_box_contract(monkeypatch):
    class Net:
        def run(self, outputs, inputs):
            blob = inputs["images"]
            assert blob.shape == (1, 3, 352, 608)
            np.testing.assert_allclose(blob[0, :, 0, 0], [1, 0, 0], rtol=0.00001)
            np.testing.assert_allclose(blob[0, :, -1, -1], 114 / 255, rtol=0.00001)
            out = np.zeros((1, 84, 3), dtype=np.float32)
            out[0, :4, :] = (
                np.array([[400, 200, 20, 40], [401, 201, 20, 40], [710, 500, 20, 40]]).T
                * pa.SCALE
            )
            out[0, 4] = [0.65, 0.82, 0.3]
            return [out]

    monkeypatch.setattr(pa, "_session", Net)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :, 2] = 255
    (p,) = pa.people(frame)
    assert p["kind"] == "person" and p["conf"] == 0.82
    np.testing.assert_allclose([p[k] for k in "xywh"], [401, 201, 20, 40], atol=0.001)
    with pytest.raises(ValueError):
        pa.people(frame[:10])


def test_cpu_fallback(monkeypatch):
    fixture = [
        {"kind": "person", "x": 80, "y": 42, "w": 45, "h": 100, "conf": 0.76},
        {"kind": "ball"},
    ]
    monkeypatch.setattr(pa, "boxes", lambda frame, width: fixture)
    monkeypatch.setattr(pa, "_session", lambda: None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert pa.people(frame) == pa.people(frame, cpu=True) == [{**fixture[0], "y": 50}]


def test_flow_centers():
    rng = np.random.default_rng(5)
    a = rng.integers(0, 256, (288, 512, 3), dtype=np.uint8)
    b = np.roll(a, 2, axis=1)
    original = {"x": 640, "y": 360, "id": 202}
    assert pa.flow(a, b, []) == []
    (moved,) = pa.flow(a, b, [original])
    assert moved["id"] == original["id"] and original["x"] == 640
    np.testing.assert_allclose([moved["x"], moved["y"]], [645, 360], atol=0.3)


def diagnostic():
    from livehd_people import matches
    from motionfinal_geometry import FOLDER, people
    from studio_realtime import follow

    cv.setNumThreads(1)
    paths = {"cpu_live": pa.flow, "accelerated": pa.flow, "studio": follow}
    counts = {name: [Counter(), Counter()] for name in paths}
    times = {name: [] for name in ("cpu", "coreml", "flow", "follow")}

    def measure(name, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        times[name].append((perf_counter() - start) * 1000)
        return result

    for i in range(60, 69):
        refs, _ = people(i)
        files = sorted((FOLDER / f"SNMOT-{i:03}").glob("*.jpg"))[:3]
        assert len(files) == 3 and int(files[2].stem) == int(files[0].stem) + 2
        prev = None
        for j, path in enumerate(files):
            im = cv.resize(cv.imread(str(path)), (1280, 720))
            small = cv.resize(im, (512, 288))
            truth = {
                idx: row
                for idx, row in enumerate(refs[int(path.stem) - 1])
                if np.isfinite(row).all()
            }
            if j == 0:
                order = ["coreml", "cpu"] if i % 2 else ["cpu", "coreml"]
                boxes = {
                    name: measure(name, pa.people, im, cpu=name == "cpu")
                    for name in order
                }
                tracks = {
                    "cpu_live": boxes["cpu"],
                    "accelerated": boxes["coreml"],
                    "studio": boxes["coreml"],
                }
            else:
                tracks = {
                    key: measure(fn.__name__, fn, prev, small, tracks[key])
                    for key, fn in paths.items()
                }
            for name, out in tracks.items():
                counts[name][int(j > 0)].update(
                    labeled=len(truth),
                    predicted=len(out),
                    matched=len(matches(out, truth)),
                )
            prev = small
    for name, parts in counts.items():
        print(name, parts, sum(parts, Counter()), flush=True)
    for name, ms in times.items():
        print(
            name,
            "first",
            round(ms[0], 2),
            "warm p50 p95",
            np.round(np.percentile(ms[1:], [50, 95]), 2),
            flush=True,
        )


if __name__ == "__main__":
    diagnostic()
