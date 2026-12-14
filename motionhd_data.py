"""Build training tracks in 1280x720 pixels without importing held-out clips.
Extends sprint_teacher's OpenCV template matching and Lucas-Kanade optical flow
to windows longer than 2 seconds. Generated samples are training proxies only.
"""

import configparser
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results/motionhd"
TRAIN = range(60, 75)
FAST = (*range(2, 9), 22, 23, 38)
FILES = {}


def source(p):
    FILES[str(p.relative_to(BASE))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def real():
    for i in TRAIN:
        folder = BASE / "results/ballhd" / f"SNMOT-{i:03d}"
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read([source(folder / n) for n in ("seqinfo.ini", "gameinfo.ini")])
        info = cfg["Sequence"]
        if info["gameID"] != "4" or info["name"] != folder.name:
            raise ValueError("Use only the agreed training game")
        tracks = {
            int(k.split("_")[-1]): np.full((int(info["seqLength"]), 2), np.nan)
            for k, v in info.items()
            if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
        }
        with source(folder / "gt.txt").open() as f:
            for row in csv.reader(f):
                j, b = map(int, row[:2])
                if b in tracks:
                    x, y, w, h = map(float, row[2:6])
                    tracks[b][j - 1] = [
                        (x + w / 2) * 1280 / int(info["imWidth"]),
                        (y + h / 2) * 720 / int(info["imHeight"]),
                    ]
        for b, track in tracks.items():
            yield folder.name + f"-{b}", float(info["frameRate"]), track


def fast():
    cached = {
        e["name"]: e
        for e in json.loads(source(BASE / "results/sprint/fast.json").read_text())
    }
    for i in FAST:
        folder = BASE / "results/horizon" / f"sport{i}"
        seed = json.loads(source(folder / "seed.json").read_text())
        ref = cv.imread(str(source(folder / "input.png")))
        center = np.rint(seed["center"]).astype(int)
        x, y = center
        r = max(4, int(seed["radius"] * 1.35))
        left, t = max(x - r, 0), max(y - r, 0)
        tpl = ref[t : y + r, left : x + r]
        cap = cv.VideoCapture(str(source(folder / "output.mp4")))
        fps = cap.get(cv.CAP_PROP_FPS)
        path = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            h, w = im.shape[:2]
            scale = min(960 / w, 540 / h)
            frame = np.zeros_like(ref)
            a = cv.resize(im, (round(w * scale), round(h * scale)))
            h, w = a.shape[:2]
            p, q = (960 - w) // 2, (540 - h) // 2
            frame[q : q + h, p : p + w] = a
            a, b = np.maximum(center - 85, 0)
            area = frame[b : center[1] + 85, a : center[0] + 85]
            _, quality, _, loc = cv.minMaxLoc(
                cv.matchTemplate(area, tpl, cv.TM_CCOEFF_NORMED)
            )
            if quality < 0.6:
                break
            center = np.array(loc) + [a + x - left, b + y - t]
            path.append(center * 1280 / 960)
        cap.release()
        original = cached[folder.name]["positions"]
        np.testing.assert_allclose(path[: len(original)], np.array(original) * 2.5)
        yield folder.name, fps, np.array(path)


def demo():
    path = source(BASE / "results/sprint/pan2.mp4")
    if (
        FILES[str(path.relative_to(BASE))]
        != "538786a8efcf4a71bff8f0cf405b6daae1bba7d16b8753bf922d073c2c0d9cab"
    ):
        raise ValueError("IFM demo changed")
    cap = cv.VideoCapture(str(path))
    fps = cap.get(cv.CAP_PROP_FPS)
    for start in (6, 9, 12, 17, 20, 36, 39, 42, 45, 48, 54, 57, 60, 65, 68, 71, 74):
        cap.set(cv.CAP_PROP_POS_FRAMES, round(start * fps))
        past = None
        points = []
        for i in range(66):
            if i:
                for _ in range(round(i * fps / 24) - round((i - 1) * fps / 24) - 1):
                    cap.grab()
            ok, img = cap.read()
            if not ok:
                break
            g = cv.cvtColor(
                cv.resize(img, (512, 288), interpolation=cv.INTER_AREA),
                cv.COLOR_BGR2GRAY,
            )
            if past is None:
                p = cv.goodFeaturesToTrack(g, 80, 0.01, 12)
                if p is None:
                    break
                valid = np.ones(len(p), bool)
            else:
                q, a, _ = cv.calcOpticalFlowPyrLK(past, g, p, None)
                back, b, _ = cv.calcOpticalFlowPyrLK(g, past, q, None)
                keep = (
                    valid
                    & (a.ravel() > 0)
                    & (b.ravel() > 0)
                    & (np.linalg.norm((back - p)[:, 0], axis=1) < 1)
                )
                if keep.sum() < max(4, valid.sum() * 0.5):
                    break
                valid = keep
                p = q
            points.append(p[:, 0].copy())
            past = g
        if len(points) < 6:
            continue
        raw = np.array(points).transpose(1, 0, 2)[valid] * 2.5
        camera = np.median(raw - raw[:, :1], axis=0)
        for k, pts in enumerate(raw):
            if np.ptp(pts, axis=0).max() > 12:
                yield f"IFM-demo-{start}s-{k}", 24.0, pts - camera
    cap.release()


def published():
    folder = BASE / "results/panhd"
    metadata = json.loads(source(folder / "public/source.json").read_text())
    video = source(folder / "public/dog.mp4")
    if FILES[str(video.relative_to(BASE))] != metadata["file"]["lfs"]["sha256"]:
        raise ValueError("Published sample digest differs from the model repository")
    for t in json.loads(source(folder / "published.json").read_text()):
        if t["model"] != metadata["model"] or t["source"] != metadata["url"]:
            raise ValueError("Published track source mismatch")
        yield t["id"], float(t["fps"]), np.asarray(t["positions"]) * 2.5


def extract():
    tracks = {}
    manifest = {}
    for label, fn in (
        ("real", real),
        ("fastpan2", fast),
        ("demo", demo),
        ("published", published),
    ):
        entries = []
        for key, fps, track in fn():
            tracks[key] = track
            entries.append(dict(key=key, fps=fps, n=len(track)))
        manifest[label] = entries
        print(label, len(entries), sum(e["n"] for e in entries), flush=True)
    np.savez_compressed(ROOT / "tracks.npz", **tracks)
    source(ROOT / "tracks.npz")
    (ROOT / "sources.json").write_text(
        json.dumps(dict(tracks=manifest, sha256=FILES), indent=2)
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    extract()
