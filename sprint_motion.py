"""At most two prior measurements; camera motion is a translation approximation."""

import cv2 as cv
import numpy as np

from sprint_fit import design


def movement(old, im):
    a, b = [cv.cvtColor(cv.resize(x, (256, 144)), cv.COLOR_BGR2GRAY) for x in (old, im)]
    p = cv.goodFeaturesToTrack(a, 70, 0.02, 9)
    if p is None:
        return [0.0, 0.0]
    q, st, err = cv.calcOpticalFlowPyrLK(a, b, p, None, winSize=(13, 13), maxLevel=2)
    d = (q - p)[(st.ravel() > 0) & (err.ravel() < 15), 0] * 2
    if len(d) < 8:
        return [0.0, 0.0]
    shift = np.median(d, axis=0)
    if np.linalg.norm(shift) > 42 or np.median(np.linalg.norm(d - shift, axis=1)) > 6:
        return [0.0, 0.0]
    return shift.tolist()


def forecast(history, shifts, model):
    a, b = np.array(shifts)
    fixed = np.array(history) + [a + b, b, [0, 0]]
    return (
        fixed[-1]
        + design(fixed[None])[0] @ np.asarray(model["coef"])
        + np.outer(model["camera"], (a + b) / 2)
    )
