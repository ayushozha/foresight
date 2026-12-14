"""Post-commit causal OpenCV reference. Same detected centers as Foresight HD."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from courthd_blind import FOLDER
from gsr_predict import bind
from livehd_audit import digest
from motionhd import HORIZONS

DEST = Path("results/tennis_kalman")
SIGMA_PX = 4.0
SPEED_SD = 1000.0
ACCEL_SD = 2000.0
MAX_GAP = 0.16


def forecasts(rows, times):
    k = None
    last = None
    identity = np.eye(2)
    for row, stamp in zip(rows, times, strict=True):
        if row["ball"] is None:
            yield None
            continue
        now = stamp / 1000
        z = np.asarray(row["ball"], dtype=float).reshape(2, 1)
        if k is None or now - last > MAX_GAP:
            k = cv.KalmanFilter(4, 2, 0, cv.CV_64F)
            k.measurementMatrix = np.eye(2, 4)
            k.measurementNoiseCov = identity * SIGMA_PX**2
            k.statePost = np.vstack([z, np.zeros_like(z)])
            k.errorCovPost = np.diag([SIGMA_PX**2] * 2 + [SPEED_SD**2] * 2)
            last = now
            yield None
            continue
        dt = now - last
        if dt <= 0:
            raise ValueError("Non-increasing observations")
        last = now
        transition = np.eye(4)
        transition[:2, 2:] = identity * dt
        k.transitionMatrix = transition
        gain = np.vstack([identity * (dt**2 / 2), identity * dt])
        k.processNoiseCov = (gain @ gain.T) * ACCEL_SD**2
        k.predict()
        state = k.correct(z).ravel()
        yield [(state[:2] + state[2:] * (h / 1000)).tolist() for h in HORIZONS]


def main():
    DEST.mkdir(exist_ok=True)
    lock = FOLDER / "commit.json"
    bind(
        DEST / "freeze.json",
        {
            "script": digest(__file__),
            "input": digest(lock),
            "opencv": cv.__version__,
            "scope": "Retrospective constant velocity reference on every HD detector row. No labels as inputs or fitting.",
        },
    )
    files = {}
    for name, sha in json.loads(lock.read_text())["files"].items():
        src = FOLDER / (name + ".json")
        assert digest(src) == sha
        d = json.loads(src.read_text())
        path = DEST / src.name
        bind(path, list(forecasts(d["rows"]["after"], d["times"])))
        files[name] = digest(path)
    bind(DEST / "commit.json", {"freeze": digest(DEST / "freeze.json"), "files": files})


if __name__ == "__main__":
    main()
