"""Local streaming replay. Decode each frame once, never seek ahead for inference."""

import base64
import json
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from flask import Blueprint, Response, abort, request, send_file

from live_lock import Gate
from livehd import HORIZONS, SIZE, Stream

bp = Blueprint("livehd", __name__, url_prefix="/live")
BASE = Path(__file__).resolve().parent


SAMPLES = {
    "football": BASE / "results/rematch/m301.mp4",
    "basketball": BASE / "results/rematch/m46.mp4",
    "tennis": BASE / "results/rematch/m240.mp4",
}
for path in (BASE / "clips").glob("cricket*.url"):
    source = path.read_text().strip()
    if (
        "/Tarunsiddhu/Cricket_ball_tracking/" in source
        or "/hemanth-sunkireddy/Cricket-Ball-Tracking/" in source
    ):
        SAMPLES["cricket-" + Path(source).stem] = path.with_suffix(".mp4")


@bp.get("/samples")
def catalog():
    return dict(samples=list(SAMPLES))


def sample():
    key = request.args.get("sample", "football")
    if key not in SAMPLES:
        abort(404)
    return SAMPLES[key]


def encode(obj):
    return (
        json.dumps(
            obj, allow_nan=False, default=lambda x: x.tolist(), separators=(",", ":")
        )
        + "\n"
    )


@bp.get("")
def page():
    return send_file(BASE / "livehd.html")


AUDIT = BASE / "results/livehd"
SPORTS = ("football", "cricket", "indexed", "basketball", "tennis", "badminton")


@bp.get("/telemetry")
def telemetry():
    records = {}
    radii = AUDIT.parent / "motionfinal/radii.json"
    if radii.exists():
        records["radii"] = json.loads(radii.read_text())["horizons"]
    for name in ("browser", "camera", "camera-before", "people/report"):
        path = AUDIT / (name + ".json")
        if path.is_file():
            records[name] = json.loads(path.read_text())
    records["sustained"] = {
        p.stem: json.loads(p.read_text())
        for p in sorted((AUDIT / "sustained").glob("*.json"))
    }
    return records


@bp.get("/report")
def report():
    output = {"sports": {}, "details": {}, "pending": []}
    for sport in SPORTS:
        folder = AUDIT / ("run-" + sport)
        path = folder / "report.json"
        if not path.exists():
            output["pending"].append(sport)
            continue
        data = json.loads(path.read_text())
        output["sports"][sport] = data["sports"][sport]
        output["details"][sport] = data
    return output


@bp.get("/<key>")
def artifact(key):
    sport = request.args.get("sport", "football")
    if sport not in SPORTS or key not in [
        "report",
        "selection",
        "freeze",
        "predictions",
        "scores",
        "commit",
    ]:
        abort(404)
    if key == "selection" and sport in ("indexed", "cricket"):
        path = (
            BASE
            / "results/cricket_hd"
            / ("indexed_selection.json" if sport == "indexed" else "selection.json")
        )
    elif key in ("freeze", "selection"):
        path = AUDIT / (key + ".json")
    else:
        path = (
            AUDIT
            / ("run-" + sport)
            / (key + (".jsonl" if key == "predictions" else ".json"))
        )
    if not path.is_file():
        abort(404)
    return send_file(path)


@bp.get("/specialist")
def specialist():
    data = json.loads((BASE / "results/cricketnext/scores.json").read_text())
    data["rechecks"] = {}
    for sport in SPORTS:
        file = AUDIT / "adaptive" / sport / "report.json"
        if file.exists():
            data["rechecks"][sport] = json.loads(file.read_text())
    sources = BASE / "results/cricketfinal/scores.json"
    if sources.exists():
        data["motion"] = json.loads(sources.read_text())
    study = BASE / "results/ballnext/test-score.json"
    if study.exists():
        data["broadcast"] = {
            k: v["total"] for k, v in json.loads(study.read_text())["summary"].items()
        }
        repeat = AUDIT / "broadcast/report.json"
        if repeat.exists():
            data["continuous"] = json.loads(repeat.read_text())
    joint = AUDIT.parent / "ballfinal/score.json"
    if joint.exists():
        scores = json.loads(joint.read_text())["summary"]
        data["joint"] = {k: v["total"] for k, v in scores.items()}
    return data


@bp.get("/transfer")
def transfer_report():
    from hashlib import sha256

    root = AUDIT.parent / "transfer"
    for batch in ("pilot-remaining", "pilot"):
        score = root / f"{batch}-scores.json"
        if not score.exists():
            continue
        data = json.loads(score.read_text())
        if data["freeze"] != sha256((root / "freeze.json").read_bytes()).hexdigest():
            abort(409)
        return {
            "batch": batch,
            "clips": len(data["clips"]),
            "sports": data["aggregate"],
            "freeze": data["freeze"],
        }
    abort(404)


@bp.get("/basketball-report")
def basketball_report():
    path = AUDIT.parent / "basketflow" / "report.json"
    if not path.exists():
        abort(404)
    return json.loads(path.read_text())


@bp.get("/football-report")
def football_report():
    from hashlib import sha256

    folder = AUDIT.parent / "ballleague"
    if not (folder / "score.json").exists():
        abort(404)
    score = json.loads((folder / "score.json").read_text())
    lock = json.loads((folder / "prediction_lock.json").read_text())
    for key in ("predictions", "freeze"):
        if score[key] != lock[key] or lock[key] != sha256(
            (folder / f"{key}.json").read_bytes()
        ).hexdigest():
            abort(409)
    freeze = json.loads((folder / "freeze.json").read_text())
    return {k: score["summary"][freeze[k]] for k in ("baseline", "winner")}


@bp.get("/tennis-report")
def tennis_report():
    root = AUDIT.parent / "courthd" / "blind"
    seal = root / "report_commit.json"
    if not seal.is_file():
        abort(404)
    from hashlib import sha256

    hashes = json.loads(seal.read_text())
    output = {}
    for policy in ("literal", "report"):
        filename = policy + ".json"
        raw = (root / filename).read_bytes()
        if sha256(raw).hexdigest() != hashes[filename]:
            abort(409)
        scores = json.loads(raw)
        output[policy] = {key: score["aggregate"] for key, score in scores.items()}
        output[policy]["clips"] = {
            name: [
                scores[key]["videos"][name]["detection"] for key in ("before", "after")
            ]
            for name in scores["after"]["videos"]
        }
        for method in ("tennis_kalman", "tennis_reference", "tennis_tracknet"):
            directory = AUDIT.parent / method
            path = directory / "scores.json"
            if path.is_file():
                reference = json.loads(path.read_text())
                if (
                    reference.get("commit")
                    != sha256((directory / "commit.json").read_bytes()).hexdigest()
                ):
                    abort(409)
                output[policy][method] = reference[policy]["aggregate"]
    return output


@bp.get("/unified")
def unified_report():
    checks = {}
    for key in SPORTS:
        src = AUDIT / "unified" / key / "report.json"
        if src.exists():
            checks[key] = json.loads(src.read_text())
    courts = {}
    for key in (*SPORTS, "tennisfresh"):
        src = AUDIT.parent / "court/initial" / key / "report.json"
        if src.exists():
            data = json.loads(src.read_text())
            courts[key] = {k: data[k] for k in ("before", "after", "routes")}
    independent = {}
    for key, file in [
        ("football", "ballscale/score.json"),
        ("basketball", "hoopsfresh/report.json"),
        ("tennis", "tennisfresh/report.json"),
    ]:
        path = AUDIT.parent / file
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if key == "football":
            independent[key] = {k: v["total"] for k, v in data["summary"].items()}
        elif key == "basketball":
            independent[key] = {k: v["total"] for k, v in data.items()}
        else:
            independent[key] = {"Stream": data["before"], "Unified": data["after"]}
            if "tennisfresh" in courts:
                independent[key]["Court"] = courts["tennisfresh"]["after"]
    specialist = AUDIT.parent / "hoopsnext/report.json"
    if specialist.exists():
        heldout = json.loads(specialist.read_text())["heldout"]
        independent["hoopsnext"] = {k: v["total"] for k, v in heldout.items()}
    multi = {}
    for key in (*SPORTS, "tennisfresh", "hoopsfresh"):
        path = AUDIT / "multi" / key / "report.json"
        if path.exists():
            data = json.loads(path.read_text())
            multi[key] = {k: data[k] for k in ("after", "routes")}
    return dict(checks=checks, courts=courts, independent=independent, multi=multi)


def engine_type():
    if request.args.get("model") == "fastmulti":
        from hoopsfast import AcceleratedBasketballDetector
        from multisport import MultiSport

        def accelerated(fps):
            stream = MultiSport(fps)
            stream.by_sport["basket"] = AcceleratedBasketballDetector()
            return stream

        return accelerated
    if request.args.get("model") == "multi":
        from multisport import MultiSport

        return MultiSport
    if request.args.get("model") == "refined":
        from ballscale import Refined

        return lambda fps: Stream(fps, detector=Refined(guarded=True))
    if request.args.get("model") == "court":
        from court_gate import load
        from court_stream import CourtStream

        load()
        return CourtStream
    if request.args.get("model") == "unified":
        from cricketnext_gate import models
        from live_unified import Unified

        models()
        return Unified
    if request.args.get("model") in ("motion", "accelerated"):
        from cricketnext_gate import models
        from livehd_motion import AcceleratedMotion, CricketMotion

        models()
        return (
            AcceleratedMotion
            if request.args.get("model") == "accelerated"
            else CricketMotion
        )
    if request.args.get("model") == "broadcast":
        from broadcast_stream import BroadcastStream

        return BroadcastStream
    if request.args.get("model") == "adaptive":
        from cricketnext_gate import models
        from livehd_accel import LiveAdaptive

        models()
        return LiveAdaptive
    return Stream


def live_engine():
    # Retain the previous factory for reproducible, signed multi vs fastmulti runs.
    name = request.args.get("model")
    if name == "league":
        from studio_runtime import StudioLeague

        return StudioLeague
    if name in ("realtime", "rush"):
        from studio_realtime import Realtime, StudioRush

        return StudioRush if name == "rush" else Realtime
    if name in ("studiohd", "studiofast"):
        from studio_runtime import StudioFast, StudioHD

        return StudioHD if name == "studiohd" else StudioFast
    if name == "impact":
        from impact_stream import ImpactStream

        return ImpactStream
    return engine_type()


def preview(im):
    ok, jpg = cv.imencode(".jpg", cv.resize(im, SIZE), [cv.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise ValueError("Unable to encode frame.")
    return base64.b64encode(jpg).decode()


gates = {}


@bp.post("/control/<key>/<action>")
def control(key, action):
    gate = gates.get(key)
    if gate is None:
        abort(404)
    if not gate.command(action):
        abort(409)
    return "", 204


@bp.post("/pitch/<key>")
def inspect_pitch(key):
    gate = gates.get(key)
    snap = getattr(gate, "pitch", None)
    if not snap or gate.closed or not gate.waiting or not gate.receipt:
        abort(404)
    digest, frame, image, players = snap
    if digest != request.args.get("lock") or digest != gate.receipt["sha256"]:
        abort(409)
    from groundplane_live import project

    return {"frame": frame, **project(image, players)}, {"Cache-Control": "no-store"}


def stream(source, fast=False, engine_class=Stream, gate=None):
    cap = cv.VideoCapture(str(source))
    encoder = ThreadPoolExecutor(1)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 240:
            raise ValueError("Use a playable video with a valid frame rate.")
        engine = engine_class(fps)
        yield encode(
            dict(
                gate=gate.id if gate else None,
                fps=fps,
                horizons=HORIZONS,
                total=int(cap.get(cv.CAP_PROP_FRAME_COUNT)),
            )
        )
        deadline = time.perf_counter()
        while True:
            time.sleep(max(0, deadline - time.perf_counter()))
            deadline = max(deadline, time.perf_counter()) + 1 / (
                50 if fast else min(60, fps)
            )
            started = time.time_ns() / 1e6
            ok, im = cap.read()
            if not ok:
                break
            image = encoder.submit(preview, im)
            row = engine.step(im)
            if row["forecast"]:
                row["forecast"].pop("players", None)
            row["jpg"] = image.result()
            row["start"] = started
            paused = gate.annotate(row, fps) if gate else None
            if paused == "locked" and row.get("source") in ("Football", "Pitch"):
                gate.pitch = (
                    row["lock"]["sha256"],
                    row["frame"],
                    cv.resize(im, SIZE),
                    row["players"],
                )
                row["canMapPitch"] = True
            yield encode(row)
            if gate and (gate.closed or (paused and not gate.wait())):
                return
            if paused == "result":
                gate.pitch = None
        if not engine.index:
            raise ValueError("No readable frames.")
        yield encode(
            dict(
                done=engine.index,
                unresolved=bool(gate and gate.receipt),
                untriggered=bool(gate and gate.mode),
            )
        )
    finally:
        encoder.shutdown()
        cap.release()


@bp.post("/run")
def run():
    k = request.args.get("horizon", default=2, type=int)
    if k not in range(len(HORIZONS)):
        abort(400)
    gate = Gate("auto" if request.args.get("pause") == "1" else None, k)
    engine_class = live_engine()
    tmp = None
    if "video" in request.files:
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "video.mp4"
        request.files["video"].save(path)
    else:
        path = sample()
    fast = request.args.get("rate") == "max"

    def chunks():
        try:
            gates[gate.id] = gate
            yield from stream(path, fast, engine_class, gate)
        except ValueError as e:
            yield encode(dict(error=str(e)))
        finally:
            gates.pop(gate.id, None)
            if tmp:
                tmp.cleanup()

    response = Response(
        chunks(), mimetype="application/x-ndjson", headers={"Cache-Control": "no-store"}
    )
    if tmp:
        response.call_on_close(tmp.cleanup)
    return response


@bp.get("/still")
def still():
    cap = cv.VideoCapture(str(sample()))
    try:
        ok, im = cap.read()
        if not ok:
            abort(404)
        return Response(
            cv.imencode(".jpg", cv.resize(im, SIZE))[1].tobytes(), mimetype="image/jpeg"
        )
    finally:
        cap.release()


# Separate camera streams by ephemeral ID. Bound idle sessions and memory.
sessions = {}
guard = threading.Lock()


@bp.post("/camera")
def new_camera():
    fps = request.args.get("fps", type=float, default=30)
    if not 1 <= fps <= 120:
        abort(400)
    with guard:
        for k in list(sessions):
            if time.monotonic() - sessions[k][1] > 60:
                del sessions[k]
        if len(sessions) >= 4:
            abort(429)
        name = uuid.uuid4().hex
        sessions[name] = [live_engine()(fps), time.monotonic(), threading.Lock()]
    return dict(id=name)


@bp.post("/camera/<name>")
def frame(name):
    with guard:
        if request.args.get("stop"):
            sessions.pop(name, None)
            return "", 204
        item = sessions.get(name)
        if not item:
            abort(404)
        item[1] = time.monotonic()
    if (
        not 0 < (request.content_length or 0) < 4 * 1024 * 1024
        or request.mimetype != "image/jpeg"
    ):
        abort(400)
    im = cv.imdecode(np.frombuffer(request.get_data(), np.uint8), cv.IMREAD_COLOR)
    if im is None:
        abort(400)
    with item[2]:
        item[0].skip(min(10000, max(0, request.args.get("skip", type=int, default=0))))
        return Response(encode(item[0].step(im)), mimetype="application/json")
