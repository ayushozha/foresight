"""Read annotation data only after every model has committed every external video."""

import json
from pathlib import Path

import numpy as np

from courthd_blind import FOLDER, freeze
from courthd_data import archive, block
from gsr_predict import bind
from livehd_audit import digest
from motionhd import HORIZONS


def targets(times):
    """Find the nearest presentation timestamp for each future, preserving gaps."""
    t = np.asarray(times, float)
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("Missing presentation times")
    want = t[:, None] + HORIZONS
    right = np.minimum(len(t) - 1, np.searchsorted(t, want))
    left = np.maximum(0, right - 1)
    index = np.where(abs(want - t[left]) < abs(want - t[right]), left, right)
    index[
        (want > t[-1] + np.median(np.diff(t)) / 2)
        | (index <= np.arange(len(t))[:, None])
    ] = -1
    return index


def check():
    names = freeze()
    commit = FOLDER / "commit.json"
    expected = dict(
        freeze=digest(FOLDER / "freeze.json"),
        files={n: digest(FOLDER / (n + ".json")) for n in names},
    )
    if json.loads(commit.read_text()) != expected:
        raise ValueError("Incomplete external predictions")
    return names


def join():
    names = check()
    records = {}
    with archive("cross") as z:
        for name in names:
            keys = [
                Path(name).stem + "_" + k + ".csv" for k in ("ball", "player", "court")
            ]
            for key, raw in zip(keys, block("cross", z, keys), strict=True):
                path = FOLDER / key
                if not path.exists():
                    path.write_bytes(raw)
                assert path.read_bytes() == raw
                records[key] = digest(path)
    bind(
        FOLDER / "references.json",
        dict(commit=digest(FOLDER / "commit.json"), files=records),
    )


if __name__ == "__main__":
    join()
