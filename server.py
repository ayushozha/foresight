import json
import threading
import uuid
from pathlib import Path

import cv2 as cv
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file
from numpy.linalg import norm

from batch import simulate
from engine import analyse, forecast, plain
from football_web import bp as football_bp
from live_branch import bp as live_branch_bp
from livehd_web import bp as livehd_bp
from prep import encode, enrich
from realtime import packet, play, video_info

app = Flask(__name__, static_folder=None)
app.register_blueprint(football_bp)
app.register_blueprint(livehd_bp)
app.register_blueprint(live_branch_bp)
app.config["MAX_CONTENT_LENGTH"] = 180 * 1024 * 1024
base = Path(__file__).resolve().parent
res = base / "results"
clips = base / "clips"
samples = json.loads((res / "scores.json").read_text())
labels = json.loads((base / "labels.json").read_text())
uploads = {}
lock = threading.Lock()


@app.before_request
def local():
    if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(403)
    if request.method == "POST" and request.headers.get("X-Foresight") != "local":
        abort(403)


@app.get("/")
def home():
    return send_file(base / "index.html")


def read(n):
    if n not in samples and n not in uploads:
        abort(404)
    return samples.get(n) or uploads[n]


def info(n, r):
    path = res / n
    return dict(
        r,
        name=n,
        actual=labels.get(n),
        pan=(path / "run.json").exists(),
        sim=json.loads((path / "metrics.json").read_text())
        if (path / "metrics.json").exists()
        else None,
    )


@app.get("/samples")
def library():
    return jsonify([info(n, r) for n, r in samples.items()])


@app.get("/video/<n>/<kind>")
def media(n, kind):
    read(n)
    p = res / n / "output.mp4" if kind == "pan" else res / (n + ".mp4")
    if not p.is_file():
        abort(404)
    return send_file(p, conditional=True)


@app.post("/upload")
def upload():
    n = uuid.uuid4().hex
    path = clips / (n + ".mp4")
    request.files["file"].save(path)
    try:
        encode(path, res / (n + ".mp4"))
        try:
            r = analyse(path)
        except ValueError as e:
            import cv2

            cap = cv2.VideoCapture(str(path))
            r = dict(fps=cap.get(5), targets=[], status=str(e), updates=[])
        uploads[n] = enrich(path, r)
        return jsonify(info(n, plain(uploads[n])))
    except Exception:
        path.unlink(missing_ok=True)
        return jsonify(
            error="Use a readable local video with a visible pool table."
        ), 400


@app.post("/adjust/<n>")
def adjust(n):
    read(n)
    d = request.json
    q = np.array(d["corners"], float)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        abort(400)
    name = uuid.uuid4().hex
    path = clips / (n + ".mp4")
    try:
        r = analyse(path, q, d["mode"], int(d["offset"]))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    import os

    os.link(path, clips / (name + ".mp4"))
    os.link(res / (n + ".mp4"), res / (name + ".mp4"))
    uploads[name] = enrich(path, r)
    return jsonify(info(name, plain(uploads[name])))


@app.post("/pan/<n>")
def render(n):
    r = read(n)
    if "frame" not in r:
        return jsonify(error="No stroke detected."), 400
    try:
        with lock:
            simulate(n, r)
        return jsonify(info(n, plain(r)))
    except Exception:
        return jsonify(
            error="Reactor unavailable. Check credits and connectivity."
        ), 502


@app.post("/angle/<n>")
def angle(n):
    r = read(n)
    a = np.deg2rad(float(request.json["angle"]))
    p = np.array(r["start"])
    v = np.array(r["pt"]) - p
    u = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ v
    return jsonify(
        plain(
            forecast(p, p + u / norm(u), np.array(r["targets"]), np.array(r["pockets"]))
        )
    )


transfer = json.loads((res / "transfer.json").read_text())
weights = json.loads((res / "weights.json").read_text())


@app.get("/comparison")
def comparison():
    return send_file(res / "comparison.json")


@app.get("/cricket")
def catalog():
    return jsonify(data=transfer, weights=weights)


def file_for(n):
    if n in transfer:
        return clips / f"cricket{n}.mp4"
    if n in uploads or n in samples:
        return clips / (n + ".mp4")
    abort(404)


@app.get("/cricket/<n>")
def preview(n):
    if n not in transfer:
        abort(404)
    return send_file(res / f"cricket{n}" / "output.mp4", conditional=True)


@app.post("/motionfile")
def motionfile():
    n = uuid.uuid4().hex
    path = clips / (n + ".mp4")
    request.files["file"].save(path)
    try:
        uploads[n] = video_info(path)
        return jsonify(name=n, **uploads[n])
    except ValueError:
        path.unlink(missing_ok=True)
        return jsonify(error="Unreadable video"), 400


@app.get("/frame/<n>/<int:index>")
def still(n, index):
    v = cv.VideoCapture(str(file_for(n)))
    v.set(1, index)
    ok, f = v.read()
    if not ok:
        abort(404)
    return jsonify(image=packet(f))


@app.post("/stream/<n>")
def feed(n):
    d = request.json
    if n in transfer:
        r = transfer[n]
        j, g, rad, seeds, count = (
            r["start"],
            r["gap"],
            r["radius"],
            r["labels"][:2],
            len(r["labels"]) - 1,
        )
    else:
        j, g, rad, seeds, count = (
            int(d["start"]),
            int(d["gap"]),
            int(d["radius"]),
            d["seeds"],
            90,
        )
        if not (
            0 <= j and 1 <= g <= 10 and 2 <= rad <= 100 and np.shape(seeds) == (2, 2)
        ):
            abort(400)
    path = file_for(n)
    rate = float(d["rate"])
    if rate not in (0.125, 1):
        abort(400)

    def lines():
        for msg in play(path, j, g, rad, seeds, count, weights["gain"], rate):
            yield json.dumps(msg) + "\n"

    return Response(lines(), mimetype="application/x-ndjson")


@app.get("/world")
def world():
    return send_file(res / "horizon" / "benchmark.json")


@app.get("/world/<n>/<filename>")
def world_asset(n, filename):
    if not n.isalnum() or filename not in {
        "output.mp4",
        "input.png",
        *(f"{kind}{i}.jpg" for kind in ["real", "pan"] for i in range(4)),
    }:
        abort(404)
    path = res / "horizon" / n / filename
    if not path.is_file():
        abort(404)
    return send_file(path, conditional=True)


@app.post("/world/<n>")
def world_run(n):
    import os

    import horizon

    if n not in uploads or "frames" not in uploads[n]:
        abort(404)
    arg = request.json
    start, gap, rad = int(arg["start"]), int(arg["gap"]), int(arg["radius"])
    seeds = np.asarray(arg["seeds"], float)
    video = uploads[n]
    if (
        seeds.shape != (2, 2)
        or not np.isfinite(seeds).all()
        or not (
            0 <= start
            and 1 <= gap <= 10
            and 2 <= rad <= 100
            and start + gap + 1 < video["frames"]
        )
    ):
        abort(400)
    if (seeds < 0).any() or (seeds >= [video["width"], video["height"]]).any():
        abort(400)
    name = uuid.uuid4().hex
    os.link(file_for(n), clips / (name + ".mp4"))
    with lock:
        d = horizon.prepare(name, "sports ball", start + gap, gap, seeds, rad)
        horizon.render(d)
        rows = horizon.extract(d)
        horizon.actual(d)
    seed = json.loads((d / "seed.json").read_text())
    return jsonify(
        **seed,
        rows=rows,
        timestamps=json.loads((d / "timestamps.json").read_text()),
        seconds=json.loads((d / "run.json").read_text())["seconds"],
    )


@app.get("/field")
def match_data():
    from field import POINTS
    from scene_eval import NAMES, ROOT, audit, soccer_review

    cases = {}
    for name in NAMES:
        d = ROOT / name
        if (d / "tracks.json").is_file():
            cases[name] = dict(
                tracks=json.loads((d / "tracks.json").read_text()),
                meta=json.loads((d / "meta.json").read_text()),
            )
    return jsonify(audit=audit(), soccer=soccer_review(), cases=cases, points=POINTS)


@app.get("/field/<name>")
def match_media(name):
    from scene_eval import NAMES, ROOT
    from scene_rollouts import SOURCE

    if name == "original":
        return send_file(base / SOURCE, conditional=True)
    if name not in NAMES:
        abort(404)
    return send_file(base / ROOT / name / "output.mp4", conditional=True)


@app.post("/flow")
def flow():
    from field import track

    data = json.loads(request.form["points"])
    if not 1 <= len(data) <= 64 or np.shape(data) != (len(data), 2):
        abort(400)
    frames = [
        cv.imdecode(np.frombuffer(request.files[n].read(), np.uint8), 0)
        for n in ["a", "b"]
    ]
    if any(img is None or img.shape != (450, 800) for img in frames):
        abort(400)
    return jsonify(track(*frames, data))


@app.get("/auto/metrics")
def detection_scores():
    from auto_eval import summarize

    return jsonify(summarize())


@app.get("/auto/video/<int:n>")
def detection_video(n):
    if n not in (1, 9, 11, 2, 52, 54, 22):
        abort(404)
    return send_file(clips / f"sport{n}.mp4", conditional=True)


@app.get("/auto/paired")
def paired_scores():
    return send_file(res / "blind" / "scores.json")


@app.get("/auto/rematch/<name>")
def rematch_results(name):
    if name not in ("report", "validation", "review", "regression"):
        return jsonify({}), 404
    return send_file(res / "rematch" / (name + ".json"))


@app.get("/auto/joint-report")
def joint_report():
    root = res / "sprint"
    if not (root / "routed.json").exists():
        return jsonify({})
    return jsonify(
        **json.loads((root / "routed.json").read_text()),
        speed=json.loads((root / "speed.json").read_text()),
    )


@app.post("/auto/joint")
@app.post("/auto/detect")
def auto_detect():
    import time

    from ball import process

    start = time.perf_counter()

    def decode(key):
        frame = cv.imdecode(
            np.frombuffer(request.files[key].read(), np.uint8), cv.IMREAD_COLOR
        )
        if frame is None or frame.shape[:2] != (720, 1280):
            abort(400)
        return frame

    frame = decode("frame")
    old = decode("old") if "old" in request.files else None
    prev = json.loads(request.form["prev"])
    dt = float(request.form["dt"])
    t = float(request.form["t"])
    if len(prev) > 128 or (
        t not in (0.25, 0.5, 1) and not (request.path == "/auto/joint" and t == 0.125)
    ):
        abort(400)
    if not isinstance(prev, list) or not np.isfinite(dt):
        abort(400)
    try:
        if request.path == "/auto/joint":
            from sprint_live import process as joint_process

            found, shift = joint_process(
                frame, old, prev, dt, t, request.form.get("revision") == "specialist"
            )
            return jsonify(
                objects=found, shift=shift, ms=(time.perf_counter() - start) * 1000
            )
        found = process(frame, old, prev, dt, t)
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
        abort(400)
    return jsonify(objects=found, ms=(time.perf_counter() - start) * 1000)


@app.get("/hd")
def hd_replay():
    return send_file(base / "hd.html")


@app.get("/hd/<name>")
def hd_asset(name):
    folder = res / "hd"
    if name in ("test", "comparison", "decision"):
        return send_file(folder / (name + ".json"))
    if name == "real":
        return send_file(folder / "real.mp4")
    if name in ("cross", "line", "cross-matched", "line-matched"):
        return send_file(folder / name / "output.mp4")
    abort(404)


@app.post("/auto/simulate")
def automatic_render():
    import horizon

    im = cv.imdecode(
        np.frombuffer(request.files["frame"].read(), np.uint8), cv.IMREAD_COLOR
    )
    if im is None or im.shape[:2] != (720, 1280):
        abort(400)
    prompt = "Continue this sports scene at normal match speed, preserving the same camera framing, players, ball and playing surface. One continuous shot."
    if "motion" in request.form:
        x, y, vx, vy = map(float, json.loads(request.form["motion"]))
        prompt += f" Ball at {x / 1280:.0%} from left and {y / 720:.0%} from top. Velocity is {vx / 1280:+.0%} frame widths right and {vy / 720:+.0%} frame heights down per second."
    d = horizon.ROOT / uuid.uuid4().hex
    d.mkdir()
    cv.imwrite(
        str(d / "input.png"), cv.resize(im, (1248, 704), interpolation=cv.INTER_AREA)
    )
    (d / "seed.json").write_text(json.dumps(dict(prompt=prompt)))
    with lock:
        horizon.render(d)
    return jsonify(
        url=f"/world/{d.name}/output.mp4",
        seconds=json.loads((d / "run.json").read_text())["seconds"],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7841, threaded=True)
