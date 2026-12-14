import io
import json
from zipfile import ZipFile

import pytest

import courthd_data as data
from courthd import DEV, ROOT, TRAIN, clips
from courthd_blind import record
from impact_stream import ImpactStream
from motionimpact import Predictor
from multisport import MultiSport


def test_sealed_partitions():
    plan = json.loads((ROOT / "plan.json").read_text())
    assert len(plan["unseen"]) == 10
    assert not set(TRAIN + DEV).intersection({1, 4, 9})
    assert set(TRAIN).isdisjoint(DEV)
    paths = [name for split in (TRAIN, DEV) for name, frames in clips(split)]
    assert len(set(paths)) == len(paths) == len(plan["clips"])
    with pytest.raises(ValueError):
        list(clips((1,)))


def test_zip_slice(monkeypatch):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr("prefix", b"x" * 500)
        z.writestr("one", b"frame")
        z.writestr("two", b"next")
    raw = buffer.getvalue()
    monkeypatch.setattr(data, "fetch", lambda key, i, j: raw[i:j])
    with ZipFile(io.BytesIO(raw)) as z:
        assert data.block("train", z, ["one", "two"]) == [b"frame", b"next"]
        assert z.read("prefix") == b"x" * 500


def test_after_cut_uses_current_predictor(monkeypatch):
    stream = ImpactStream.__new__(ImpactStream)
    stream.fps = 30

    def cut(self, *args):
        self.predictor = object()
        return None, 0.0, "Tennis"

    monkeypatch.setattr(MultiSport, "locate", cut)
    assert stream.locate(None, None, None, None)[0] is None
    assert isinstance(stream.predictor, Predictor)


def test_missing_measurements_are_kept():
    v = dict(
        frame=1,
        ball=None,
        score=0.0,
        source="Tennis",
        players=[],
        field={},
        scene={},
        shift=[0.0, 0.0],
        ms=10.0,
        forecast=None,
    )
    r = record(v)
    assert r["variants"] == {} and r["ball"] is None
    json.dumps(r, allow_nan=False)


def test_future_frames_use_real_time_and_preserve_boundaries():
    from courthd_review import targets

    times = [0, 40, 80, 120, 160, 240, 480, 520, 560]
    idx = targets(times)
    assert idx[0].tolist() == [3, 5, 7, -1, -1]
    assert idx[-1].tolist() == [-1] * 5
    with pytest.raises(ValueError):
        targets([0, 0, 30])
