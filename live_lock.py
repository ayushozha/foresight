"""An explicit pause between causal frame reads. No uploaded images stored here."""

import json
from hashlib import sha256
from math import dist
from queue import Empty, Queue
from uuid import uuid4

from livehd import HORIZONS, offsets


def approaching(row, k):
    """Detect a closing gap between the forecast and a tracked player's feet."""
    x, y = row["ball"]
    for p in row["players"]:
        if not p.get("pred"):
            continue
        start = dist((x, y), (p["x"], p["y"] + p["h"] / 2))
        for j, (px, py) in enumerate(p["pred"][: k + 1]):
            end = dist(row["forecast"]["pred"][j], (px, py + p["h"] / 2))
            if end < max(14, p["w"]) and start - end > 8:
                return True
    return False


class Gate:
    def __init__(self, mode, k):
        self.id = uuid4().hex
        self.mode = mode
        self.k = k
        self.waiting = None
        self.receipt = None
        self.actions = Queue()
        self.closed = False

    def command(self, action):
        allowed = {"locked": "reveal", "result": "resume"}.get(self.waiting)
        if action == "stop":
            self.closed = True
        elif action == "lock" and not self.waiting and self.receipt is None:
            self.mode = "manual"
            return True
        elif action != allowed or not allowed:
            return False
        self.waiting = None
        self.actions.put(action)
        return True

    def annotate(self, row, fps):
        i = row["frame"]
        if self.receipt is None:
            if not row["forecast"] or not row["ball"] or not self.mode:
                return
            if self.mode == "auto" and not approaching(row, self.k):
                return
            step = offsets(fps)[self.k]
            info = dict(
                frame=i,
                due=i + step,
                fps=fps,
                horizon=HORIZONS[self.k],
                ms=1000 * step / fps,
                ball=row["ball"],
                variants={v: a[self.k] for v, a in row["forecast"]["variants"].items()},
                trigger=self.mode,
            )
            payload = json.dumps(
                info, sort_keys=True, allow_nan=False, separators=(",", ":")
            )
            self.receipt = dict(
                payload=payload,
                sha256=sha256(payload.encode()).hexdigest(),
                due=i + step,
            )
            self.mode = None
            self.waiting = "locked"
            row["lock"] = self.receipt
        elif self.receipt["due"] == i:
            points = json.loads(self.receipt["payload"])["variants"]
            self.waiting = "result"
            row["result"] = dict(
                observed=row["ball"],
                warning=row.get("warning"),
                drift={
                    k: dist(v, row["ball"]) if row["ball"] else None
                    for k, v in points.items()
                },
            )
        else:
            return
        return self.waiting

    def wait(self):
        try:
            action = self.actions.get(timeout=180)
        except Empty:
            raise ValueError(
                "Pause expired after three minutes. Restart the clip."
            ) from None
        if action == "resume":
            self.receipt = None
        return action != "stop"
