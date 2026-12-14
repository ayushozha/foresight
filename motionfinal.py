"""Physics branches and learned screen-motion projection with causal camera context."""

import json
from pathlib import Path

import numpy as np

from motionhd import (
    HORIZONS,
    PLAYER_HEIGHT,
    TIMES,
    VARIANTS,
    airborne,
    design,
    local_history,
)
from motionhd import Predictor as Previous

__all__ = ["HORIZONS", "VARIANTS", "Predictor"]
ROOT = Path(__file__).resolve().parent / "results/motionfinal"
WEIGHTS = ROOT / "model.json"


def pressure(history, camera, boxes):
    """Soft proximity to a foot along the next 240 ms of camera-relative motion.
    Width and height are local pixel scales. Projected overlap cannot prove contact.
    """
    p = history[:, -1]
    v = (p - history[:, 1]) / 0.08 - camera
    foot = boxes[:, :, :2].copy()
    foot[:, :, 1] += 0.42 * boxes[:, :, 3]
    radius = np.maximum(boxes[:, :, 3] * 0.32, boxes[:, :, 2] * 0.7).clip(5, 90)
    offset = foot - p[:, None]
    t = np.clip(
        (offset * v[:, None]).sum(-1) / (1 + (v * v).sum(-1, keepdims=True)), 0, 0.24
    )
    dist2 = ((offset - v[:, None] * t[:, :, None]) ** 2).sum(-1)
    support = np.exp(-dist2 / (2 * radius**2) - t / 0.35)
    return np.nan_to_num(support, nan=0).max(axis=1, initial=0.0)


def support(history):
    """Reduce framing corrections for almost stationary screen tracks."""
    displacement = (history[..., -1, :] - history[..., 0, :]) / 32.0
    return np.minimum(1.0, np.sum(displacement**2, axis=-1))


def context(history, camera, risk):
    """Fixed projection terms. The camera-pan offset is learned separately from velocity."""
    p = history[:, -1]
    loc = np.clip((p - [640, 360]) / [640, 360], -1.2, 1.2)
    v = np.clip((p - history[:, 1]) / 32, -2, 2)
    pan = np.clip(camera / 400, -1.5, 1.5)
    relative = v - pan
    speed = np.minimum(np.linalg.norm(relative, axis=1, keepdims=True), 2)
    return np.column_stack(
        [loc, loc * speed, v * abs(loc), pan, pan * speed, relative * risk[:, None]]
    )


def adjusted_physics(p, v, cam, acc, risk):
    """Expected displacement when future contact and pan duration are unknown."""
    seconds = 0.6 / (1 + 2 * risk)
    travel = -seconds * np.expm1(-TIMES / seconds)
    drift = -0.65 * np.expm1(-TIMES / 0.65)
    return (
        p
        + np.outer(travel, v)
        + np.outer(drift, cam)
        + np.outer(0.055 * (travel + 0.055 * np.expm1(-travel / 0.055)), acc)
    )


class Predictor(Previous):
    def __init__(self, fps=25, width=1280, height=720, sport="auto", model=None):
        if model is None:
            model = json.loads(WEIGHTS.read_text())
        if "context_coef" not in model:
            super().__init__(fps, width, height, sport, model=model)
            self.extra = None
            return
        super().__init__(fps, width, height, sport, model=model)
        self.extra = np.array([model["context_coef"][v] for v in VARIANTS[2:]])
        self.radii = model["oof_radius"]
        self.temper = model["adjust_physics"]

    def update(self, point, players=(), shift=(0, 0), confidence=1.0):
        result = super().update(point, players, shift, confidence)
        if result is None or self.extra is None:
            return result
        p = np.array(point, dtype=float)
        times = np.array([t - self.clock for t, _, _ in self.history])
        h = local_history(np.array([x for _, x, _ in self.history]), times) / self.scale
        boxes = np.array(
            [[q[k] for k in ("x", "y", "w", "h")] for q in self.people], dtype=float
        ).reshape(-1, 4)
        cam = self.camera_v.copy()
        if len(boxes) >= 4:
            # Median actor velocity is a backup for missing optical flow. It can also
            # include real coordinated player motion, so give optical flow priority.
            residual = np.median(np.array([q["_v"] for q in self.people]), axis=0)
            cam += residual * (0.25 if np.linalg.norm(cam) > 1 else 0.75)
        risk = (
            float(
                pressure(
                    h[None],
                    cam[None] / self.scale,
                    boxes[None] / np.tile(self.scale, 2),
                )[0]
            )
            if len(boxes)
            else 0.0
        )
        if self.temper:
            v = np.array(result["velocity"])
            acc = np.array(result["acceleration"])
            result["variants"]["physics"] = adjusted_physics(
                p, v, cam, acc, risk
            ).tolist()
        if len(boxes) >= 4:
            shared = context(h[None], cam[None] / self.scale, np.array([risk]))[0]
            covariates = support(h) * np.r_[design(h), shared]
            for i, name in enumerate(VARIANTS[2:]):
                delta = covariates @ self.extra[i]
                result["variants"][name] = (
                    np.array(result["variants"][name]) + delta * self.scale
                ).tolist()
            result["pred"] = result["paths"]["forecast"] = result["variants"]["both"]
        result["contact_support"] = risk
        result["radius80_px"] = (
            np.asarray(self.radii["near" if risk > 0.4 else "far"]) * max(self.scale)
        ).tolist()
        if len(boxes) >= 3:
            # Match local perspective by feet row. Top/bottom height variation can
            # otherwise dominate gravity and the bounce-floor assumption.
            feet = boxes[:, 1] + boxes[:, 3] * 0.5
            ids = np.argsort(abs(feet - p[1]))[: max(3, len(feet) // 3)]
            scale = float(np.median(boxes[ids, 3]) / PLAYER_HEIGHT)
            floor = max(float(p[1]), float(np.median(feet[ids])))
            drift = np.outer(-np.expm1(-TIMES), self.camera_v)
            result["field"]["local_pixels_per_meter"] = scale
            for name, spin in (
                ("flight", 0.0),
                ("curve_left", -0.32),
                ("curve_right", 0.32),
            ):
                result["paths"][name] = (
                    airborne(p, np.array(result["velocity"]), scale, spin, floor)
                    + drift
                ).tolist()
        return result
