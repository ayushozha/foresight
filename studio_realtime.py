"""Alternative live engine with a full ball measurement per processed frame."""

from math import dist
from time import perf_counter

import cv2 as cv
import numpy as np

from livehd import POOL, SIZE
from motionhd_field import estimate
from sprint_motion import movement
from studio_runtime import StudioFast

SMALL = (512, 288)
SCALE = SIZE[0] / SMALL[0]
PEOPLE_PERIOD = 3


def follow(previous, current, people):
    if not people:
        return []
    src = np.float32([[p["x"], p["y"]] for p in people]).reshape(-1, 1, 2) / SCALE
    a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (previous, current)]
    kwargs = {"winSize": (17, 17), "maxLevel": 2}
    point, ok, error = cv.calcOpticalFlowPyrLK(a, b, src, None, **kwargs)
    back, returned, _ = cv.calcOpticalFlowPyrLK(b, a, point, None, **kwargs)
    valid = (ok & returned).ravel().astype(bool) & (error.ravel() < 35)
    valid &= np.linalg.norm((back - src)[:, 0, :], axis=1) < 1.25
    valid &= ((point[:, 0] >= 0) & (point[:, 0] < SMALL)).all(axis=1)
    return [
        dict(p, x=float(x * SCALE), y=float(y * SCALE))
        for p, (x, y), good in zip(people, point[:, 0], valid, strict=True)
        if good
    ]


class Realtime(StudioFast):
    def __init__(self, fps):
        from player_accel import people

        # Compile once before taking the first camera frame.
        warm = POOL.submit(people, np.zeros((720, 1280, 3), np.uint8))
        super().__init__(fps)
        warm.result()

    def skip(self, count):
        if count <= 0 or self.football != "paths":
            return super().skip(count)
        # Keep scheduling independent of temporal tensors. Repeated short
        # gaps would otherwise force the expensive box scan on every frame.
        ball = self.by_sport["football"]
        schedule = ball.next_check, ball.age, ball.recheck
        super().skip(count)
        if self.gap and self.scene and self.scene["label"] == "football":
            ball.next_check, ball.age, ball.recheck = schedule

    def _process(self, im):
        from player_accel import people

        start = perf_counter()
        frame = im if im.shape[:2] == SIZE[::-1] else cv.resize(im, SIZE)
        small = cv.resize(frame, SMALL)
        cut = (
            self.prev is None or np.mean(cv.mean(cv.absdiff(small, self.prev))[:3]) > 36
        )
        refresh = cut or not self.people or self.processed % PEOPLE_PERIOD == 0
        future = (
            POOL.submit(people, frame)
            if refresh
            else POOL.submit(follow, self.prev, small, self.people)
        )
        shift = (
            [0.0, 0.0]
            if cut
            else [float(v * SCALE) for v in movement(self.prev, small)]
        )
        prior = self.predictor
        point, score, source = self.locate(frame, small, im, shift)
        measured = perf_counter()
        self.people = future.result()
        if prior is not self.predictor:
            self.feedback.history.clear()
            self.fixed = 0
        if prior is not self.predictor and not refresh:
            self.people = people(frame)
            refresh = True
        ready = perf_counter()
        self.fixed = (
            self.fixed + 1
            if point is not None
            and self.last is not None
            and dist(point, self.last) < 2
            else 0
        )
        self.prev, self.last = small, point
        forecast = self.predictor.update(
            point, players=self.people, shift=shift, confidence=score
        )
        residual = self.feedback.observe(point, forecast["pred"] if forecast else None)
        if cut or self.processed % 10 == 0:
            self.surface = estimate(small, self.people)
        state = "Tracking"
        if point is None:
            state = "Searching" if self.processed == 0 else "Track lost"
        elif forecast is None:
            state = "Acquiring"
        elif self.fixed >= 4:
            state = "Stationary candidate"
        elif forecast["interaction"]:
            state = "Interaction"
        elif residual[0] is not None and residual[0] > 32:
            state = "Path revised"
        end = perf_counter()
        return {
            "source": source,
            "scene": self.scene,
            "ball": point,
            "score": score,
            "state": state,
            "players": self.predictor.player_predictions,
            "field": {**(self.predictor.field or {}), **self.surface},
            "forecast": forecast,
            "shift": shift,
            "residual": residual,
            "warning": "Check for a broadcast graphic or a stationary object"
            if self.fixed >= 4
            else None,
            "ms": round(1000 * (end - start), 2),
            "timing": {
                "vision": 1000 * (measured - start),
                "person_wait": 1000 * (ready - measured),
                "motion": 1000 * (end - ready),
            },
            "player_update": "detector" if refresh else "optical flow",
        }


class StudioRush(Realtime):
    """Use compact football inference with the same motion and player models."""

    football = "rush"
