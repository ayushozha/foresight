"""Causal branch blending for the existing six screen-space forecasts."""

import json
from pathlib import Path

import numpy as np

from motionfinal import HORIZONS, VARIANTS
from motionfinal import Predictor as Previous
from motionhd import TIMES

__all__ = ["HORIZONS", "VARIANTS", "Predictor"]

ROOT = Path(__file__).resolve().parent / "results/motionimpact"
WEIGHTS = ROOT / "model.json"
BRANCHES = ("free", "carry", "ricochet", "flight", "bending", "settle")


def travel(t, drag):
    return -np.expm1(-drag * t) / drag


def alternatives(p, forecast, actors, pan, scale):
    """Counterfactual paths under drag and one possible player encounter.

    Use moving circles near players' feet and a normal impulse. The contact
    support is a geometric weight, not measured contact or a probability.
    """
    v = np.asarray(forecast["velocity"])
    acc = np.asarray(forecast["acceleration"])
    drift = np.outer(travel(TIMES, 1.5), pan)
    free = p + np.outer(travel(TIMES, 0.6), v) + drift
    settle = p + drift
    carry = ricochet = free
    risk = 0.0
    if actors:
        data = np.asarray(
            [
                [
                    q["x"],
                    q["y"] + 0.42 * q["h"],
                    max(0.55 * q["w"], 0.21 * q["h"]),
                    *q["_v"],
                ]
                for q in actors
            ]
        )
        pos = p - data[:, :2]
        vel = v - data[:, 3:]
        radius = np.maximum(data[:, 2], 1.0)
        speed2 = (vel * vel).sum(1)
        towards = -(pos * vel).sum(1)
        closest = np.clip(towards / (1 + speed2), 0, 0.6)
        sep = pos + vel * closest[:, None]
        distance2 = (sep * sep).sum(1)
        proximity = np.exp(-0.5 * distance2 / radius**2 - closest / 0.35)
        i = int(np.argmax(proximity))
        risk = float(proximity[i])
        # Impact time at first circle intersection, or closest approach for a near miss.
        discriminant = towards[i] ** 2 - speed2[i] * (pos[i] @ pos[i] - radius[i] ** 2)
        hit_time = min(
            closest[i],
            max(
                0.0,
                (towards[i] - np.sqrt(max(0.0, discriminant))) / max(1e-6, speed2[i]),
            ),
        )
        normal = pos[i] + vel[i] * hit_time
        normal /= max(1e-6, np.linalg.norm(normal))
        elapsed = np.maximum(TIMES - hit_time, 0)
        impulse = -1.45 * min(0.0, vel[i] @ normal) * normal
        after = np.outer(travel(elapsed, 1.4), data[i, 3:])
        carry = (
            p + np.outer(travel(np.minimum(TIMES, hit_time), 0.6), v) + drift + after
        )
        ricochet = free + np.outer(travel(elapsed, 0.6), impulse)
    # Project observed short-term curvature onto the two existing hypothetical
    # spin paths. Bound the turn rate since acceleration includes gravity/noise.
    spin = np.clip(
        (v[0] * acc[1] - v[1] * acc[0]) / (v @ v + (100 * scale[0]) ** 2), -0.32, 0.32
    )
    flight = np.asarray(forecast["paths"]["flight"])
    span = (
        np.array(forecast["paths"]["curve_right"])
        - np.array(forecast["paths"]["curve_left"])
    ) / 2
    bend = flight + spin / 0.32 * span
    paths = np.stack((free, carry, ricochet, flight, bend, settle))
    gates = np.array([1.0, risk, risk, 1 - risk, 1 - risk, 1.0])
    return paths, gates


def corrections(baseline, paths, gates, scale):
    # H x branch x xy. Cap high-speed branch leverage in normalized screen units.
    delta = (paths.swapaxes(0, 1) - baseline[:, None, :]) / scale
    length = np.linalg.norm(delta, axis=-1)
    caps = 25 + TIMES[:, None] * 300
    return delta * (gates / np.maximum(1, length / caps))[:, :, None]


class Predictor(Previous):
    def __init__(self, fps=25, width=1280, height=720, sport="auto", model=None):
        model = json.loads(WEIGHTS.read_text()) if model is None else model
        super().__init__(fps, width, height, sport, model)
        self.impact = model.get("impact")
        if self.impact is not None and tuple(self.impact["branches"]) != BRANCHES:
            raise ValueError("Incompatible branch order")

    def update(self, point, players=(), shift=(0, 0), confidence=1.0):
        result = super().update(point, players, shift, confidence)
        if result is None or self.impact is None or not self.people:
            return result
        paths, gates = alternatives(
            np.array(point), result, self.people, self.camera_v, self.scale
        )
        for name, path in zip(BRANCHES, paths, strict=True):
            result["paths"][name] = path.tolist()
        result["moving_contact_support"] = float(gates[1])
        result["spin_half_span_px"] = (
            0.5
            * np.linalg.norm(
                np.array(result["paths"]["curve_right"])
                - np.array(result["paths"]["curve_left"]),
                axis=1,
            )
        ).tolist()
        for name in VARIANTS[2:]:
            old = np.asarray(result["variants"][name])
            d = corrections(old, paths, gates, self.scale)
            w = np.array(self.impact["weights"][name])
            result["variants"][name] = (
                old + np.einsum("hb,hbd->hd", w, d) * self.scale
            ).tolist()
        result["pred"] = result["paths"]["forecast"] = result["variants"]["both"]
        result["radius80_px"] = (
            np.array(self.impact["radii"]["near" if gates[1] > 0.4 else "far"])
            * max(self.scale)
        ).tolist()
        return result
