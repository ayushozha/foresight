"""Causal ball and player motion. Input and output use source pixels, seconds.
The 3D world, spin and contacts are not observable from these points. Physics
branches are counterfactuals under a local projection, not measured events.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/motionhd"
HORIZONS = (100, 250, 500, 1000, 2000)
TIMES = np.array(HORIZONS) / 1000
VARIANTS = ("linear", "physics", "real", "fastpan2", "pan2", "both")
LAGS = np.array([-0.16, -0.08, -0.04, 0.0])
GRAVITY = 9.81
PLAYER_HEIGHT = 1.78


def design(history):
    """Same features in fitting and at inference. Normalized to 1280x720."""
    a, b, c, d = np.moveaxis(history, -2, 0)
    u = (d - c) / 16
    v = (d - b) / 32
    w = (b - a) / 32
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    turn = np.minimum(np.linalg.norm(v - w, axis=-1, keepdims=True) / (0.25 + speed), 2)
    return np.concatenate(
        [
            u,
            v,
            w,
            v * np.minimum(speed, 2),
            v * turn,
            w * turn,
            np.ones_like(speed),
            speed,
            turn,
        ],
        axis=-1,
    )


def local_history(points, times):
    """Resample prior observations. At startup extend the oldest measured slope."""
    i = np.searchsorted(times, LAGS).clip(1, len(points) - 1)
    k = (LAGS - times[i - 1]) / (times[i] - times[i - 1])
    return points[i - 1] + k[:, None] * (points[i] - points[i - 1])


def players_step(players, previous, serial, dt, shift):
    output = []
    taken = set()
    for box in players:
        if box.get("kind", "person") not in ("person", "player"):
            continue
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
        if min(w, h) <= 0 or not all(map(math.isfinite, (x, y, w, h))):
            continue
        key = box.get("id")
        p = np.array([x, y])
        best = None
        minimum = math.inf
        for old in previous:
            if old["id"] in taken:
                continue
            if key is not None and old["id"] != key:
                continue
            ex = old["x"] + shift[0] + old["_v"][0] * dt - x
            ey = old["y"] + shift[1] + old["_v"][1] * dt - y
            d = ex * ex + ey * ey
            if d < minimum and d < (h * 0.5) ** 2:
                best = old
                minimum = d
        if best is not None:
            key = best["id"]
            v = 0.65 * best["_v"] + 0.35 * (p - (best["x"], best["y"]) - shift) / dt
        else:
            if key is None:
                serial += 1
                key = -serial
            v = np.zeros(2)
        taken.add(key)
        output.append(dict(id=key, x=x, y=y, w=w, h=h, _v=v))
    return output, serial


def field_proxy(people):
    if not people:
        return dict(visible_bounds=None, pixels_per_meter=None, method="unavailable")
    feet = np.array([(q["x"], q["y"] + q["h"] / 2) for q in people])
    scale = float(np.median([q["h"] for q in people]) / PLAYER_HEIGHT)
    return dict(
        visible_bounds=[*feet.min(0).tolist(), *feet.max(0).tolist()],
        pixels_per_meter=scale,
        method="player envelope and nominal standing height",
    )


def contact(p, v, people):
    """First approaching ball-player intersection in stabilized image space."""
    first = None
    for q in people:
        foot = np.array([q["x"], q["y"] + 0.42 * q["h"]])
        radius = max(q["w"] * 0.55, q["h"] * 0.19)
        pos = p - foot
        vel = v - q["_v"]
        approach = pos @ vel
        speed2 = vel @ vel
        if approach >= 0 or speed2 < 1e-6:
            continue
        discr = approach**2 - speed2 * (pos @ pos - radius**2)
        if discr < 0:
            continue
        t = max(0.0, float((-approach - math.sqrt(discr)) / speed2))
        if t > 0.6 or (first and first[0] <= t):
            continue
        n = pos + vel * t
        n = n / max(np.linalg.norm(n), 1e-6)
        # Restitution 0.45 against a moving obstacle.
        first = (t, v - 1.45 * (vel @ n) * n, q["id"])
    return first


def airborne(p, v, scale, spin, ground):
    """Projected drag, gravity, lateral Magnus-type lift, and bounce.
    spin is a hypothetical transverse turn rate (rad/s). This does not infer RPM.
    """
    x, y = p
    vx, vy = v
    out = []
    t = 0.0
    for end in TIMES:
        while t + 1e-9 < end:
            dt = min(1 / 30, end - t)
            vx, vy = (
                vx - dt * (0.16 * vx + spin * vy),
                vy + dt * (GRAVITY * scale - 0.16 * vy + spin * vx),
            )
            x += vx * dt
            y += vy * dt
            if y > ground and vy > 0:
                y = ground - 0.62 * (y - ground)
                vy *= -0.62
                vx *= 0.84
            t += dt
        out.append([x, y])
    return np.array(out)


class Predictor:
    def __init__(self, fps=25, width=1280, height=720, sport="auto", model=None):
        if min(fps, width, height) <= 0 or not all(
            map(math.isfinite, (fps, width, height))
        ):
            raise ValueError("positive finite fps and dimensions required")
        self.dt = 1.0 / fps
        self.scale = np.array([width / 1280, height / 720])
        self.sport = sport
        if model is None:
            model = json.loads((ROOT / "model.json").read_text())
        if tuple(model["horizons"]) != HORIZONS:
            raise ValueError("motion model horizons mismatch")
        self.coef = np.array([model["coef"][k] for k in VARIANTS[2:]])
        self.history = []
        self.people = []
        self.serial = 0
        self.clock = 0.0
        self.camera = np.zeros(2)
        self.camera_v = np.zeros(2)
        self.last_v = None
        self.player_predictions = []
        self.field = field_proxy([])

    def update(self, point, players=(), shift=(0, 0), confidence=1.0):
        dt = self.dt
        self.clock += dt
        shift = np.asarray(shift, dtype=float)
        self.camera += shift
        self.camera_v = self.camera_v * 0.55 + shift * (0.45 / dt)
        drift = np.outer(-np.expm1(-TIMES), self.camera_v)
        self.people, self.serial = players_step(
            players, self.people, self.serial, dt, shift
        )
        self.player_predictions = []
        for q in self.people:
            v = q["_v"]
            path = [q["x"], q["y"]] + np.outer(-np.expm1(-1.4 * TIMES) / 1.4, v) + drift
            self.player_predictions.append(
                dict(
                    id=q["id"],
                    x=q["x"],
                    y=q["y"],
                    w=q["w"],
                    h=q["h"],
                    velocity=(v + self.camera_v).tolist(),
                    pred=path.tolist(),
                )
            )
        self.field = field_proxy(self.people)
        if point is None or not np.isfinite(point).all():
            if self.history and self.clock - self.history[-1][0] > 0.12:
                self.history.clear()
                self.last_v = None
            return None
        p = np.asarray(point, dtype=float)
        if self.history:
            age = self.clock - self.history[-1][0]
            delta = (
                p - self.history[-1][1] - self.camera + self.history[-1][2]
            ) / self.scale
            if age > max(0.16, dt * 1.5) or np.linalg.norm(delta) > 55 + 2400 * age:
                self.history.clear()
                self.last_v = None
        self.history.append((self.clock, p.copy(), self.camera.copy()))
        while len(self.history) > 3 and self.clock - self.history[1][0] > 0.16:
            self.history.pop(0)
        if len(self.history) < 3:
            return None
        ts = np.array([a - self.clock for a, _, _ in self.history])
        pts = np.array([b for _, b, _ in self.history])
        cams = np.array([c for _, _, c in self.history])
        h = local_history(pts, ts)
        fixed = local_history(pts - cams, ts)
        raw_v = (pts[-1] - pts[-3]) / (-ts[-3])
        linear = p + np.outer(TIMES, raw_v)
        # Velocity in camera-stabilized pixels/s. Short-lived acceleration
        # avoids extrapolating one noisy measurement over two full seconds.
        v = (fixed[-1] - fixed[1]) / 0.08
        prev = (fixed[1] - fixed[0]) / 0.08
        acc = (v - prev) / 0.08
        speed = np.linalg.norm(v / self.scale)
        change = np.linalg.norm((v - prev) / self.scale)
        shock = self.last_v is not None and np.linalg.norm(
            (v - self.last_v) / self.scale
        ) > max(130, 0.55 * speed)
        self.last_v = v
        acc = acc / max(1.0, np.linalg.norm(acc / self.scale) / 900)
        travel = -np.expm1(-0.42 * TIMES) / 0.42
        ground = (
            p
            + np.outer(travel, v)
            + np.outer(0.09 * (TIMES + 0.09 * np.expm1(-TIMES / 0.09)), acc)
        )
        scale = self.field["pixels_per_meter"] or self.scale[1] * 40
        floor = (
            max([p[1]] + [q["y"] + q["h"] / 2 for q in self.people])
            if self.people
            else p[1] + 1.5 * scale
        )
        flight = airborne(p, v, scale, 0.0, floor)
        collision = contact(p, v, self.people)
        projected = ground
        if collision is not None:
            when, after, _ = collision
            projected = ground + np.outer(np.maximum(TIMES - when, 0.0), after - v)
        physical = projected + drift
        learned = p + (design(h / self.scale) @ self.coef) * self.scale
        variants = dict(
            zip(
                VARIANTS,
                [x.tolist() for x in (linear, physical, *learned)],
                strict=True,
            )
        )
        paths = dict(
            forecast=variants["both"],
            flight=(flight + drift).tolist(),
            curve_left=(airborne(p, v, scale, -0.32, floor) + drift).tolist(),
            curve_right=(airborne(p, v, scale, 0.32, floor) + drift).tolist(),
        )
        if collision:
            paths["contact"] = physical.tolist()
        quality = float(np.clip(confidence, 0, 1) / (1 + change / (80 + speed)))
        return dict(
            pred=variants["both"],
            paths=paths,
            variants=variants,
            velocity=v.tolist(),
            acceleration=acc.tolist(),
            confidence=quality,
            interaction=bool(shock or collision),
            contact_seconds=collision[0] if collision else None,
            contact_player=collision[2] if collision else None,
            field=self.field,
            players=self.player_predictions,
        )
