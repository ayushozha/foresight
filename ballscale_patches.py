"""Candidate context drawn from two areas in the current frame."""

from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "ballscale"
SIZE = 80
COUNT = 16
REF = np.array((1280, 720), np.float32)
PATCH_SIDES = (64, 160)
MEAN = np.array([0.406, 0.456, 0.485] * 2, np.float32)
STD = np.array([0.225, 0.224, 0.229] * 2, np.float32)


def crop(frame, center, zoom=1.0):
    parts = []
    for side in PATCH_SIDES:
        length = round(side * zoom)
        patch = cv.getRectSubPix(frame, (length, length), tuple(map(float, center)))
        parts.append(cv.resize(patch, (SIZE, SIZE)))
    return np.concatenate(parts, axis=-1)


def tensor(patches):
    x = np.asarray(patches, dtype=np.float32)
    return np.ascontiguousarray(((x / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2))


def peaks(z, n=COUNT):
    maxima = cv.dilate(z, np.ones((7, 7), np.uint8))
    y, x = np.where(maxima == z)
    scores = z[y, x]
    ids = np.argsort(-scores)[:n]
    return np.column_stack((x[ids], y[ids])), scores[ids]
