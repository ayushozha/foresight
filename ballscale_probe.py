"""Dev-only diagnostics for candidate proposal recall."""

import json

import cv2 as cv
import numpy as np

from ballfinal import Joint
from ballfinal_data import ROOT as PRIOR
from ballfinal_data import path_of
from ballscale_patches import peaks

if __name__ == "__main__":
    model = Joint("expanded")
    rows = json.loads((PRIOR / "development.json").read_text())["rows"]
    result = []
    for row in rows:
        if not row["centers"]:
            continue
        im = cv.imread(str(path_of(row["path"])))
        model.reset()
        z = model.logits(im)
        xy, s = peaks(z, 100)
        d = np.linalg.norm((xy * 4 + 1.5) * 4 / 3 - row["centers"][0], axis=1)
        result.append(
            [
                next((i + 1 for i, val in enumerate(d) if val <= t), 101)
                for t in [8, 16, 32]
            ]
        )
    print(
        [
            (k, (np.array(result) <= k).sum(axis=0).tolist())
            for k in [1, 3, 5, 8, 12, 16, 24, 40, 70, 100]
        ]
    )
