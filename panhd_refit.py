"""Independent, review-gated motion refit. No evaluation input or automatic deployment."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from motionhd import HORIZONS, LAGS, VARIANTS
from motionhd_data import TRAIN, real
from motionhd_fit import MAX_TEMPLATE_STEP, features, fit, guard, windows
from panhd import ROOT
from panhd_download import ROOT as CHECKPOINTS
from panhd_download import valid
from panhd_export import orange_ball
from panhd_local import inputs

PLAN = Path("panhd_refit_plan.json")
PLAN_SHA256 = "e88c936647d75f58365c3e0c1a4303d31bd13bb8d7bcc41e72356e6c45958356"
DEST = ROOT / "refit"
HISTORY = Path("results/motionhd")
REQUIRED_REVIEW = ("full_video_viewed", "ball_identity_verified", "motion_plausible")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_plan():
    require(sha(PLAN) == PLAN_SHA256, "Refit plan changed")
    plan = read(PLAN)
    require(tuple(plan["horizons_ms"]) == HORIZONS, "Horizon mismatch")
    for path, digest in plan["sha256"].items():
        require(sha(Path(path)) == digest, f"Frozen dependency changed: {path}")
    return plan


def mixes(weight):
    return {
        "real": {"real": 1.0},
        "fastpan2": {"real": 1.0, "fastpan2": weight},
        "pan2": {"real": 1.0, "pan2": weight},
        "both": {"real": 1.0, "fastpan2": weight, "pan2": weight},
    }


def check_motion(points, fps):
    """Require at least one complete 2 s target plus four history samples."""
    p = np.asarray(points, dtype=float)
    minimum = math.ceil(-LAGS[0] * fps) + math.ceil(max(HORIZONS) * fps / 1000) + 1
    require(p.ndim == 2 and p.shape[1] == 2 and len(p) >= minimum, "Track too short")
    require(
        np.isfinite(p).all() and (p >= 0).all() and (p < [1280, 720]).all(),
        "Bad coordinates",
    )
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    require(np.max(steps) <= MAX_TEMPLATE_STEP, "Identity jump")
    require(
        np.ptp(p, axis=0).max() >= 16 and (steps >= 0.5).mean() >= 0.25,
        "Insufficient motion",
    )
    return p


def historical(plan):
    """Read only the two precommitted historical training groups."""
    manifest = read(HISTORY / "sources.json")
    archive = HISTORY / "tracks.npz"
    require(
        sha(archive) == manifest["sha256"][str(archive)], "Training archive changed"
    )
    real_rows = list(real())
    fast_entries = manifest["tracks"]["fastpan2"]
    require(
        {int(k.split("-")[1]) for k, _, _ in real_rows} == set(TRAIN)
        and plan["real_game"] == 4,
        "Unexpected real training group",
    )
    require(
        [entry["key"] for entry in fast_entries] == plan["fast_keys"],
        "FastPAN2 set changed",
    )
    audit = {a["path"]: a for a in read(ROOT / "fast_audit.json")}
    usable = []
    log = {}
    with np.load(archive, allow_pickle=False) as src:
        for k, _, p in real_rows:
            require(
                np.array_equal(p, src[k], equal_nan=True),
                "Training annotations changed",
            )
        for entry in fast_entries:
            k = entry["key"]
            folder = Path("results/horizon") / k
            for filename in ("input.png", "seed.json", "output.mp4"):
                path = folder / filename
                require(
                    sha(path) == manifest["sha256"][str(path)],
                    f"Changed FastPAN2 source {path}",
                )
            video = str(folder / "output.mp4")
            a = audit[video]
            require(
                a["sha256"] == manifest["sha256"][video]
                and a["fps"] == entry["fps"] == 24
                and a["expected_frames"] == a["read_frames"] == 121
                and a["has_starting_frame"]
                and a["rewrite_status"] == "ok",
                "Invalid FastPAN2 receipt",
            )
            p = guard(src[k])
            log[k] = dict(raw=len(src[k]), guarded=len(p))
            try:
                points = check_motion(p, entry["fps"])
            except ValueError as error:
                log[k]["rejected"] = str(error)
                continue
            usable.append((k, entry["fps"], points))
    require(usable, "No valid FastPAN2 tracks")
    return dict(real=real_rows, fastpan2=usable), log


def validate_extract(folder, run, digest):
    """Re-decode every frame and compare both supplied track artifacts."""
    traces = read(folder / "tracks.json")
    require(len(traces) == 1, "Expected a single continuous orange ball trace")
    trace = traces[0]
    first = trace["start"]
    require(type(first) is int and first >= 0, "Invalid first frame")
    video = folder / "output.mp4"
    require(
        trace["model"] == run["model"]["model"]
        and trace["sha256"] == digest
        and trace["source"] == str(video)
        and trace["id"] == f"{folder.name}_{first}"
        and trace["fps"] == run["fps"]
        and trace["origin"] == "local PAN2 INT8 color estimates",
        "Mismatched track provenance",
    )
    p = check_motion(np.asarray(trace["positions"], dtype=float) * 2.5, trace["fps"])
    require(first + len(p) <= run["frames"], "Trace exceeds video")
    expected = [None] * run["frames"]
    expected[first : first + len(p)] = trace["positions"]
    detection = read(folder / "detections.json")
    require(
        detection["positions"] == expected
        and detection["summary"]
        == dict(frames=len(expected), missing=expected.count(None), segments=[len(p)]),
        "Detection history mismatch",
    )
    cap = cv.VideoCapture(str(video))
    try:
        require(abs(cap.get(cv.CAP_PROP_FPS) - run["fps"]) < 0.01, "Wrong frame rate")
        for i, xy in enumerate(expected):
            ok, frame = cap.read()
            require(
                ok and frame.shape[:2] == (run["height"], run["width"]),
                "Incomplete or resized video",
            )
            require(
                orange_ball(frame) == xy, f"Frame {i} disagrees with the exported trace"
            )
        require(not cap.grab(), "Additional video frames")
    finally:
        cap.release()
    return (trace["id"], trace["fps"], p)


def fresh(plan):
    run = inputs(plan["seed"])
    folder = ROOT / f"local-bounce-{plan['seed']}"
    require(read(folder / "request.json") == run, "Unexpected local PAN2 request")
    receipt = read(folder / "receipt.json")
    digest = sha(folder / "output.mp4")
    require(
        receipt["sha256"] == digest
        and math.isfinite(receipt["completed"])
        and plan["created"] < receipt["completed"] <= time.time(),
        "Stale or invalid receipt",
    )
    require(
        digest not in {a["sha256"] for a in read(ROOT / "fast_audit.json")},
        "FastPAN2 clip cannot substitute for PAN2",
    )
    require(
        digest != read(ROOT / "public/source.json")["file"]["lfs"]["sha256"],
        "Published demonstration cannot substitute for local PAN2",
    )
    for key, info in run["model"]["weights"].items():
        require(valid(CHECKPOINTS / key, info), f"Invalid checkpoint: {key}")
    files = [
        "output.mp4",
        "tracks.json",
        "detections.json",
        "request.json",
        "receipt.json",
        "conditioning.pt",
        "latent.pt",
    ]
    for name in files:
        path = folder / name
        require(
            not path.is_symlink() and path.is_file() and path.stat().st_size > 0,
            "Incomplete generation artifacts",
        )
    trace = validate_extract(folder, run, digest)
    hashes = {name: sha(folder / name) for name in files}
    hashes.update(plan=PLAN_SHA256, refit=sha(Path(__file__)))
    return trace, hashes


def verify_review(review, hashes):
    require(review["sha256"] == hashes, "Review does not match local generation")
    for key in REQUIRED_REVIEW:
        require(review.get(key) is True, f"Missing review attestation: {key}")
    for key in ("reviewer", "observations"):
        require(
            isinstance(review.get(key), str) and review[key].strip(), f"Missing {key}"
        )


def samples(groups, h):
    result = {}
    for key in ("real", "fastpan2", "pan2"):
        values = [windows(z, fps, h) for _, fps, z in groups[key]]
        require(values and sum(map(len, values)) > 0, f"Missing {key} at {h} ms")
        result[key] = np.concatenate(values)
    return result


def main(train=False):
    if train and (DEST / "model.json").exists():
        raise FileExistsError("Refit model already saved")
    plan = verify_plan()
    trace, hashes = fresh(plan)
    if not train:
        print(
            "Validated extraction. Review the original clip and trace before fitting."
        )
        print(json.dumps(hashes, indent=2))
        return
    review = read(DEST / "review.json")
    verify_review(review, hashes)
    groups, log = historical(plan)
    groups["pan2"] = [trace]
    mix = mixes(plan["coefficient_weight"])
    require(tuple(mix) == VARIANTS[2:], "Predictor interface changed")
    coef = {name: [] for name in mix}
    counts = {}
    for h in HORIZONS:
        grouped = samples(groups, h)
        counts[h] = {k: len(z) for k, z in grouped.items()}
        rows = {k: features(z, h, mirror=True) for k, z in grouped.items()}
        for name, weights in mix.items():
            coef[name].append((fit(rows, weights) * h * 0.4).tolist())
    model = dict(
        horizons=HORIZONS,
        coef=coef,
        mix=mix,
        samples=counts,
        fastpan2_sources=log,
        review=review,
        training_plan=plan,
        refit_sha256=sha(Path(__file__)),
        augmentation="mirror_guard",
        real_source="SoccerNet train game 4 only",
        fast_source="Reactor FastPAN2 cached tracks",
        pan2_source="One local PAN2 INT8 practice ball simulation, color estimates from a reviewed video",
    )
    serialized = json.dumps(model, allow_nan=False, sort_keys=True, indent=2)
    with (DEST / "model.json").open("x") as output:
        output.write(serialized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit", action="store_true", help="Requires a verified visual review"
    )
    try:
        main(parser.parse_args().fit)
    except (ValueError, OSError, KeyError, TypeError) as e:
        parser.exit(1, f"Refit withheld: {e}\n")
