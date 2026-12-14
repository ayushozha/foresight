"""Extract training-only screen-space tracks. Never score these as observations."""

import hashlib
import json

import cv2 as cv
import numpy as np

from panhd import ROOT


def public_track():
    """Published NVFP4 sampling of PAN 2. The ball is hidden during the dog's turn."""
    folder = ROOT / "public"
    source = json.loads((folder / "source.json").read_text())
    movie = folder / "dog.mp4"
    if (
        hashlib.sha256(movie.read_bytes()).hexdigest()
        != source["file"]["lfs"]["sha256"]
    ):
        raise ValueError("Unexpected public clip")
    cap = cv.VideoCapture(str(movie))
    fps = cap.get(cv.CAP_PROP_FPS)
    tracks = []
    # Reviewed visible spans only. Traces are estimates from a color mask, including
    # the dog catching and carrying the ball and the moving camera's contribution.
    for start, stop in [(0, 65), (92, 121)]:
        cap.set(1, start)
        path = []
        for i in range(start, stop):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing frame")
            hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
            mask = cv.inRange(hsv, (29, 140, 181), (47, 255, 255))
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((11, 11), np.uint8))
            n, _, boxes, centers = cv.connectedComponentsWithStats(mask)
            candidates = [
                centers[j]
                for j in range(1, n)
                if 14 < boxes[j, 2] < 78 and 15 < boxes[j, 3] < 76 and boxes[j, 4] > 320
            ]
            if not candidates:
                raise ValueError(f"Ball lost at {i}")
            p = min(candidates, key=lambda c: c[1])
            if path and np.linalg.norm(p - path[-1]) > 62:
                raise ValueError(f"Unreliable track at {i}")
            path.append(p)
        tracks.append(
            dict(
                model=source["model"],
                id=f"hero02_dog_catch_{start}",
                fps=fps,
                start=start,
                positions=(
                    np.array(path) * [512 / frame.shape[1], 288 / frame.shape[0]]
                )
                .round(3)
                .tolist(),
                source=source["url"],
                origin="published PAN2 NVFP4 sample, estimated ball centers",
            )
        )
    cap.release()
    return tracks


if __name__ == "__main__":
    tracks = public_track()
    print([(t["id"], len(t["positions"])) for t in tracks])
    (ROOT / "published.json").write_text(json.dumps(tracks, indent=2))


def orange_ball(frame):
    """Single foreground orange component. Report ambiguous scenes as missing."""
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (3, 100, 80), (26, 255, 255))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    candidates = []
    for c in contours:
        area = cv.contourArea(c)
        if not 0.00015 < area / (w * h) < 0.06:
            continue
        (x, y), r = cv.minEnclosingCircle(c)
        if area / (np.pi * r * r) < 0.53:
            continue
        candidates.append([round(512 * x / w, 3), round(288 * y / h, 3)])
    return candidates[0] if len(candidates) == 1 else None


def local_tracks(folder):
    from panhd_download import MODEL, REPO, REVISION

    config = json.loads((folder / "request.json").read_text())
    if (
        config["model"]["model"] != REPO
        or config["model"]["revision"] != REVISION
        or config["checkpoint"] != MODEL
    ):
        raise ValueError("Unrecognized source")
    source = folder / "output.mp4"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != json.loads((folder / "receipt.json").read_text())["sha256"]:
        raise ValueError("Invalid video hash")
    cap = cv.VideoCapture(str(source))
    fps = cap.get(cv.CAP_PROP_FPS)
    if (
        abs(fps - config["fps"]) > 0.01
        or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != config["frames"]
    ):
        raise ValueError("Video timing mismatch")
    points = []
    for _ in range(config["frames"]):
        ok, im = cap.read()
        if not ok:
            raise ValueError("Truncated video")
        points.append(orange_ball(im))
    cap.release()
    tracks = []
    segment = []
    for i, point in enumerate(points + [None]):
        if segment and (
            point is None or np.linalg.norm(np.subtract(point, segment[-1])) > 65
        ):
            start = i - len(segment)
            tracks.append(
                dict(
                    id=f"{folder.name}_{start}",
                    model=REPO,
                    origin="local PAN2 INT8 color estimates",
                    start=start,
                    source=str(source),
                    sha256=digest,
                    fps=fps,
                    positions=segment,
                )
            )
            segment = []
        if point is not None:
            segment.append(point)
    summary = dict(
        frames=len(points),
        missing=points.count(None),
        segments=[len(t["positions"]) for t in tracks],
    )
    (folder / "detections.json").write_text(
        json.dumps(dict(summary=summary, positions=points), indent=2)
    )
    (folder / "tracks.json").write_text(json.dumps(tracks, indent=2))
    return summary
