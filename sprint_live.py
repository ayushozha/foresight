"""Server-side live projection for balls and player centers."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from detect import boxes, link, on_court, surface
from sprint_data import ROOT
from sprint_motion import movement
from sprint_native import project
from sprint_route import route


@lru_cache
def student():
    return json.loads((ROOT / "joint.json").read_text())


def process(frame, old, prev, dt, h, specialist_mode=False):
    im = cv.resize(frame, (512, 288), interpolation=cv.INTER_AREA)
    past = (
        cv.resize(old, (512, 288), interpolation=cv.INTER_AREA)
        if old is not None
        else im
    )
    shift = np.array(movement(past, im)) * 2.5
    last = next((p for p in prev if p["kind"] == "ball"), None)
    prior = np.array([last["x"], last["y"]]) / 2.5 if last and 0 < dt <= 0.2 else None
    objects = boxes(frame)
    path_weights = ROOT / "joint.json"
    if specialist_mode:
        from rematch import OUT
        from rematch_specialist import specialist

        path_weights = OUT / "motion.json"
        p, conf, source = specialist(
            frame, old if old is not None else frame, im, past, prior, objects
        )
    else:
        p, conf, source = route(im, past, prior)
    mask = surface(frame)
    found = [
        o for o in objects if o["kind"] == "person" and on_court(mask, o, 1280, 720)
    ][:127]
    if p is not None:
        found.append(
            dict(
                kind="ball",
                source=source,
                x=p[0] * 2.5,
                y=p[1] * 2.5,
                w=16,
                h=16,
                conf=conf,
            )
        )
    k = student()["steps"].index(round(h * 24))
    for a, b in link(prev, found, dt):
        x, o = prev[a], found[b]
        point = np.array([o["x"], o["y"]])
        v = (point - [x["x"], x["y"]]) / dt
        relative = v - shift / dt
        last_relative = np.asarray(x.get("relative", relative), dtype=float)
        if last_relative.shape != (2,) or not np.isfinite(last_relative).all():
            raise ValueError("velocity")
        # Normalize image velocity to the training grid and one 24 Hz interval.
        motion = np.r_[last_relative, relative] / 60
        camera = (shift / dt + np.asarray(x.get("pan", shift / dt))) / 120
        if camera.shape != (2,) or not np.isfinite(camera).all():
            raise ValueError("pan")

        def project_path(delta):
            return (
                project(
                    [*(point / 2.5), *motion[:2], *(motion[2:] + delta), *camera],
                    path_weights,
                )
                * 2.5
            )

        path = project_path(0)
        o.update(
            prev=a,
            relative=relative.tolist(),
            pan=(shift / dt).tolist(),
            v=v.tolist(),
            change=bool(np.linalg.norm(last_relative - relative) > 160),
            hybrid=path[k].tolist(),
            linear=(point + v * h).tolist(),
        )
        if o["kind"] == "ball":
            o["path"] = path[: k + 1].tolist()
            # One-pixel measurement perturbations, not probabilities.
            o["variants"] = [
                project_path(d / (60 * dt))[: k + 1].tolist()
                for d in np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
            ]
    return found, shift.tolist()
