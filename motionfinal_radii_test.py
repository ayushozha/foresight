import json

from motionfinal_fit import digest
from motionfinal_geometry import ROOT
from motionhd import HORIZONS


def test_prior_radii():
    data = json.loads((ROOT / "radii.json").read_text())
    for file, expected in data["evidence"].items():
        assert digest(ROOT / file) == expected
    for name, source in (("horizons", "replay.json"), ("grouped", "cv.json")):
        report = json.loads((ROOT / source).read_text())
        assert list(data[name]) == list(map(str, HORIZONS))
        for h, values in data[name].items():
            prior = report["metrics"][h]["both"]["prior"]
            assert 0 < values["n"] == prior["n"]
            assert (
                values["n"] <= values["eligible"] == prior.get("eligible", prior["n"])
            )
            assert 0 <= values["p50"] <= values["p80"] <= values["p95"]
