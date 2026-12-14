"""Local YOLO11 detection in original image coordinates."""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent / "results" / "detection"


@lru_cache(maxsize=1)
def model():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / "yolo11n.onnx"), opts, providers=["CPUExecutionProvider"]
    )


def boxes(frame, width=960):
    h, w = frame.shape[:2]
    s = width / max(w, h)
    im = cv.resize(frame, (round(w * s), round(h * s)))
    dh, dw = (-np.array(im.shape[:2])) % 32
    im = cv.copyMakeBorder(
        im, 0, int(dh), 0, int(dw), cv.BORDER_CONSTANT, value=(114, 114, 114)
    )
    blob = cv.dnn.blobFromImage(im, 1 / 255, swapRB=True)
    raw = model().run(None, {"images": blob})[0][0]
    out = []
    for kind, label, th in [(0, "person", 0.31), (32, "ball", 0.07)]:
        conf = raw[kind + 4]
        ids = np.where(conf >= th)[0]
        if not len(ids):
            continue
        rect = raw[:4, ids].T / s
        rect[:, :2] -= rect[:, 2:] / 2
        keep = cv.dnn.NMSBoxes(rect.tolist(), conf[ids].tolist(), th, 0.45)
        for k in keep:
            x, y, bw, bh = rect[k].tolist()
            out.append(
                dict(
                    kind=label,
                    x=x + bw / 2,
                    y=y + bh * (0.42 if kind == 0 else 0.5),
                    w=bw,
                    h=bh,
                    conf=round(float(conf[ids[k]]), 3),
                )
            )
    return out


GAINS = json.loads((ROOT.parent / "scene/locked.json").read_text())["model"]


def surface(frame):
    small = cv.resize(frame, (320, 180))
    colors = cv.cvtColor(small, cv.COLOR_BGR2LAB).astype(np.float32)
    # A dominant, low-texture court region around the centre of the image.
    center = colors[52:146, 66:254]
    lab = np.median(center, axis=(0, 1))
    distance = np.linalg.norm((colors - lab) * [0.45, 1, 1], axis=2)
    mask = (distance < 26).astype(np.uint8)
    return mask if mask.mean() > 0.16 else None


def on_court(mask, o, w, h):
    if mask is None:
        return True
    x = round(o["x"] * 320 / w)
    y = round((o["y"] + 0.58 * o["h"]) * 180 / h)
    pad = max(5, int(o["w"] * 258 / w))
    patch = mask[max(0, y - 3) : y + 6, max(0, x - pad) : x + pad]
    return bool(patch.size and patch.mean() > 0.26)


def moving_ball(f, old):
    if old is None:
        return None
    # Compact yellow/orange shapes that moved between the two observations.
    hsv = cv.cvtColor(f, cv.COLOR_BGR2HSV)
    sat = cv.inRange(hsv, (5, 115, 100), (42, 255, 255))
    delta = cv.absdiff(
        cv.cvtColor(f, cv.COLOR_BGR2GRAY), cv.cvtColor(old, cv.COLOR_BGR2GRAY)
    )
    h, w = f.shape[:2]
    best = None
    top = 0
    for cnt in cv.findContours(sat, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv.boundingRect(cnt)
        if min(a, b) < 4 or max(a, b) > 0.075 * w or min(a, b) / max(a, b) < 0.62:
            continue
        fill = cv.contourArea(cnt) / a / b
        if fill < 0.5:
            continue
        moved = (delta[y : y + b, x : x + a] > 30).mean()
        if moved < 0.49:
            continue
        score = fill * moved * min(a, b) / max(a, b)
        if score > max(0.33, top):
            top = score
            best = dict(
                kind="ball", x=x + a / 2, y=y + b / 2, w=a, h=b, conf=0, source="motion"
            )
    return best


def detect(f, old=None):
    h, w = f.shape[:2]
    a = boxes(f)
    mask = surface(f)
    people = [o for o in a if o["kind"] == "person" and on_court(mask, o, w, h)]
    balls = [o for o in a if o["kind"] == "ball" and max(o["w"], o["h"]) < 0.2 * w]
    ball = max(balls, key=lambda o: o["conf"], default=None)
    if not ball or ball["conf"] < 0.2:
        movement = moving_ball(f, old)
        if movement:
            ball = movement
    return people + ([ball] if ball else [])


def link(before, now, dt):
    if not before or not now or not 0 < dt < 0.65:
        return []
    a = np.array([[p["x"], p["y"]] for p in before])
    b = np.array([[p["x"], p["y"]] for p in now])
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    for i, p in enumerate(before):
        for j, q in enumerate(now):
            if (
                p["kind"] != q["kind"]
                or cost[i, j]
                > (
                    max(35, dt * 1750)
                    if p["kind"] == "ball"
                    else max(25, 0.6 * p["h"] + dt * 300)
                )
                or max(q["h"], p["h"]) > min(q["h"], p["h"]) * 2.4
            ):
                cost[i, j] = 1e6
    return [
        (int(i), int(j))
        for i, j in zip(*linear_sum_assignment(cost), strict=True)
        if cost[i, j] < 1e6
    ]


def predict(p, q, dt, t):
    a = np.array([p["x"], p["y"]])
    b = np.array([q["x"], q["y"]])
    v = (b - a) / dt * t
    gain = GAINS["gains"][GAINS["times"].index(t)]
    return {"derived": (b + v * gain).tolist(), "linear": (b + v).tolist()}
