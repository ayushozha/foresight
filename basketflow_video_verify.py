"""Post-commit continuity and overlap audit. No changes to scored sets."""

import cv2 as cv
import numpy as np

from basketflow_data import ROOT, digest, save
from basketflow_fit import verify
from basketflow_video_data import BASE, COMMIT, SELECT, VIDEO, fresh
from hoopsfresh_overlap import fingerprint
from livehd_data import get_range


def check():
    verify(COMMIT)
    cv.setNumThreads(1)
    im = fresh("x")
    # Independently read overlapping window [1,4) across the first shard boundary.
    stride = 9 * 288 * 512 * 4
    raw = get_range(BASE + "x_data_6.npy", 128 + stride, 127 + 2 * stride)
    rgb = np.frombuffer(raw, "<f4").reshape(3, 3, 288, 512).transpose(0, 2, 3, 1)
    assert np.array_equal(
        im[1:4], np.clip(np.rint(rgb * 255), 0, 255).astype("uint8")[..., ::-1]
    )
    hashes = np.stack([fingerprint(frame) for frame in im])
    archive = np.load(ROOT.parent / "hoopsnext/previous.npy")
    nearest = cv.BFMatcher(cv.NORM_HAMMING).match(hashes, archive)
    rawhashes = {p.name: digest(p) for p in sorted(VIDEO.glob("y_*.npy"))}
    check = {
        "selection": digest(SELECT),
        "label_hashes": rawhashes,
        "first_window_overlap_ok": True,
        "archived_hashes": len(archive),
        "distance_min": min(a.distance for a in nearest),
        "within_6": sum(a.distance <= 6 for a in nearest),
    }
    save(VIDEO / "integrity.json", check)
    print({k: v for k, v in check.items() if k != "label_hashes"})


if __name__ == "__main__":
    check()
