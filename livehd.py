"""Frame-causal tracking and delayed consistency checks for files or cameras."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import dist
from time import perf_counter

import cv2 as cv
import numpy as np

from detect import boxes
from sprint_motion import movement

SIZE = (1280, 720)
HORIZONS = (100, 250, 500, 1000, 2000)
POOL = ThreadPoolExecutor(2)


def offsets(fps):
    return [max(1, int(ms * fps / 1000 + 0.5)) for ms in HORIZONS]


def court_lines(small):
    g = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    peak = cv.morphologyEx(g, cv.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    lines = cv.HoughLinesP(
        (peak > 24).astype("uint8"), 1, np.pi / 180, 42, minLineLength=85, maxLineGap=10
    )
    if lines is None:
        return False
    levels = [
        y
        for x, y, u, v in lines.reshape(-1, 4)
        if abs(int(y) - int(v)) < 6 and 74 < y < 231 and u - x > 100
    ]
    return len(levels) >= 2 and max(levels) - min(levels) > 58


def propagate(past, current, prior):
    # A forward-backward consistency check rejects ambiguous optical flow.
    a, b = (cv.cvtColor(s, cv.COLOR_BGR2GRAY) for s in (past, current))
    p = np.float32(prior).reshape(1, 1, 2)
    q, ok, err = cv.calcOpticalFlowPyrLK(a, b, p, None, winSize=(15, 15), maxLevel=2)
    if not ok.item() or err.item() > 24:
        return None
    back, ok, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, winSize=(15, 15), maxLevel=2)
    x, y = q.ravel()
    if ok.item() and np.linalg.norm(back - p) < 1.25 and 0 <= x < 512 and 0 <= y < 288:
        return [x, y]
    return None


class Feedback:
    """Compare only against subsequent detector observations, never call this accuracy."""

    def __init__(self, fps):
        self.steps = offsets(fps)
        self.history = deque(maxlen=max(self.steps))

    def observe(self, point, forecast):
        residual = []
        for k, h in enumerate(self.steps):
            old = self.history[-h] if len(self.history) >= h else None
            residual.append(
                round(dist(old[k], point), 1)
                if old is not None and point is not None
                else None
            )
        self.history.append(forecast)
        return residual


class Stream:
    def __init__(self, fps, detector=None, predictor=None):
        if not 1 <= fps <= 240:
            raise ValueError("Invalid frame rate")
        if detector is None:
            from ballhd_light import EnsembleDetector as BallDetector

            detector = BallDetector()
        if predictor is None:
            from motionhd import HORIZONS as trained
            from motionhd import Predictor

            assert tuple(trained) == HORIZONS
            predictor = Predictor(fps=fps, width=SIZE[0], height=SIZE[1], sport="auto")
        self.detector = detector
        self.predictor = predictor
        self.feedback = Feedback(fps)
        self.prev = None
        self.index = 0
        self.people = []
        self.phase = "Searching"
        self.last = None
        self.field = None
        self.kind = None
        self.cache = None
        self.fixed = 0

    def skip(self, count):
        # Don't let a paused or dropped camera frame compress the time axis.
        if count < 1:
            return
        self.detector.reset()
        self.prev = None
        self.last = None
        self.people = []
        self.fixed = 0
        for _ in range(min(count, self.feedback.history.maxlen + 1)):
            self.feedback.observe(None, None)
            self.predictor.update(None)
        self.index += count
        self.kind = None

    def locate(self, frame, small, original, shift):
        # Decide from image content. Never use filename, label or declared sport.
        if self.kind is None or self.index % 30 == 0:
            hsv = cv.cvtColor(small[45:245:3, ::3], cv.COLOR_BGR2HSV)
            grass = cv.inRange(hsv, (28, 38, 30), (89, 255, 255))
            kind = "Pitch" if (grass > 0).mean() > 0.32 else "Court"
            if kind != self.kind:
                self.detector.reset()
                self.kind = kind
                self.last = None
        if self.kind == "Pitch":
            ball = self.detector.update(
                original,
                shift=np.array(shift)
                * [original.shape[1] / 1280, original.shape[0] / 720],
            )
            return (
                (None, 0.0, self.kind)
                if ball is None
                else (
                    [
                        float(ball[0]) * 1280 / original.shape[1],
                        float(ball[1]) * 720 / original.shape[0],
                    ],
                    float(ball[2]),
                    self.kind,
                )
            )
        from rematch_specialist import hoop, rally
        from sprint_heat import detect
        from sprint_route import court

        if self.index % 15 == 0 or self.cache is None:
            self.cache = court(small) or court_lines(small)
        prior = None if self.last is None else np.array(self.last) / 2.5
        past = self.prev if self.prev is not None else small
        if self.cache:
            cand = rally(frame, cv.resize(past, SIZE), prior)
        else:
            if self.index % 3 and prior is not None:
                flowed = propagate(past, small, prior)
                cand = (
                    (flowed, self.strength * 0.8, "Optical flow")
                    if flowed is not None
                    else None
                )
            else:
                cand = hoop(frame)
        if cand:
            pos, score, src = cand
        else:
            pos, score = detect(small, past, prior, "../rematch/balanced")
            src = "Paired frames"
        return (
            None if pos is None else [float(x) * 2.5 for x in pos],
            float(score),
            src,
        )

    def step(self, im):
        t = perf_counter()
        frame = cv.resize(im, SIZE) if im.shape[:2] != (720, 1280) else im
        small = cv.resize(frame, (512, 288))
        # Refresh person boxes at 1/3 rate. Propagate each center with optical flow.
        refresh = self.index % 3 == 0 or self.prev is None
        future = POOL.submit(boxes, frame, 608) if refresh else None
        shift = (
            [x * 2.5 for x in movement(self.prev, small)]
            if self.prev is not None
            else [0.0, 0.0]
        )
        point, score, source = self.locate(frame, small, im, shift)
        if refresh:
            self.people = [
                dict(o, y=o["y"] + 0.08 * o["h"])
                for o in future.result()
                if o["kind"] == "person"
            ]
        elif self.people:
            pts = (
                np.float32([[o["x"], o["y"]] for o in self.people]).reshape(-1, 1, 2)
                / 2.5
            )
            a, b = (cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in [self.prev, small])
            q, ok, err = cv.calcOpticalFlowPyrLK(
                a, b, pts, None, winSize=(17, 17), maxLevel=2
            )
            self.people = [
                dict(o, x=float(p[0] * 2.5), y=float(p[1] * 2.5))
                for o, p, good, e in zip(
                    self.people, q[:, 0], ok[:, 0], err[:, 0], strict=True
                )
                if good and e < 35
            ]
        stationary = (
            point is not None and self.last is not None and dist(point, self.last) < 2
        )
        self.fixed = self.fixed + 1 if stationary else 0
        self.prev = small
        self.last = point
        self.strength = score
        m = self.predictor.update(
            point, players=self.people, shift=shift, confidence=score
        )
        residual = self.feedback.observe(point, m["pred"] if m else None)
        from motionhd_field import estimate

        if self.index % 10 == 0 or not hasattr(self, "surface"):
            self.surface = estimate(small, self.people, width=1280, height=720)
        self.field = {**(getattr(self.predictor, "field", None) or {}), **self.surface}
        if point is None:
            state = "Track lost" if self.phase != "Searching" else "Searching"
        elif m is None:
            state = "Acquiring"
        elif self.fixed >= 4:
            state = "Stationary candidate"
        elif m["interaction"]:
            state = "Interaction"
        elif residual[0] is not None and residual[0] > 32:
            state = "Path revised"
        else:
            state = "Tracking"
        self.phase = state
        row = dict(
            frame=self.index,
            ball=point,
            score=score,
            source=source,
            warning="Check for a broadcast graphic or a stationary object"
            if self.fixed >= 4
            else None,
            state=state,
            shift=shift,
            players=getattr(self.predictor, "player_predictions", self.people),
            field=self.field,
            forecast=m,
            residual=residual,
            ms=round(1000 * (perf_counter() - t), 2),
        )
        self.index += 1
        return row
