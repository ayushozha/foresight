"""Local, explicit FastPAN2 requests from a numeric snapshot. No media input."""

import io
import json
import math
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np
import requests
from flask import Blueprint, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

bp = Blueprint("live_branch", __name__, url_prefix="/live/branch")
MAX_BODY = 4096
MAX_VIDEO = 12 * 1024**2
TIMEOUT = 300
RESERVE = 10.0
SECONDS = 5
CAPACITY = 5
SIZE = (1280, 720)
FIELDS = {"ball", "velocity", "angle", "players", "player", "offset"}
_lock = threading.Lock()
_jobs = {}


def number(x, low, high):
    return type(x) in (int, float) and low <= x <= high


def pair(value, low=0, high=1):
    return (
        type(value) is list
        and len(value) == 2
        and all(number(x, low, high) for x in value)
    )


def valid(data):
    if not isinstance(data, dict) or set(data) != FIELDS:
        return False
    players, i, delta = data["players"], data["player"], data["offset"]
    if not (
        type(players) is list
        and len(players) <= 32
        and all(map(pair, players))
        and pair(data["ball"])
        and pair(data["velocity"], -10, 10)
        and pair(delta, -0.5, 0.5)
        and number(data["angle"], -60, 60)
    ):
        return False
    if not players:
        return i is None and delta == [0, 0]
    return (
        type(i) is int
        and 0 <= i < len(players)
        and pair([v + d for v, d in zip(players[i], delta)])
    )


def diagram(data):
    if not valid(data):
        raise ValueError("Invalid lock context")
    width, height = SIZE
    board = np.full((height, width, 3), (41, 42, 18), np.uint8)
    line = (91, 97, 64)
    cv.rectangle(board, (20, 20), (width - 20, height - 20), line, 2, cv.LINE_AA)
    cv.line(board, (width // 2, 20), (width // 2, height - 20), line, 2, cv.LINE_AA)
    cv.circle(board, (width // 2, height // 2), 112, line, 2, cv.LINE_AA)

    def pixel(xy):
        return tuple(round(x * n) for x, n in zip(xy, SIZE))

    players = [tuple(p) for p in data["players"]]
    focus = data["player"]
    if players:
        players[focus] = tuple(v + d for v, d in zip(players[focus], data["offset"]))
    for i, p in enumerate(players):
        color = (53, 252, 208) if i == focus else (255, 216, 98)
        cv.circle(board, pixel(p), 16, (29, 45, 24), -1, cv.LINE_AA)
        cv.circle(board, pixel(p), 13, color, -1, cv.LINE_AA)
    ball = pixel(data["ball"])
    cv.circle(board, ball, 10, (24, 35, 19), -1, cv.LINE_AA)
    cv.circle(board, ball, 8, (255, 255, 255), -1, cv.LINE_AA)
    vx, vy = [v * n for v, n in zip(data["velocity"], SIZE)]
    angle = math.atan2(vy, vx) + math.radians(data["angle"])
    directions = (
        "right",
        "down-right",
        "down",
        "down-left",
        "left",
        "up-left",
        "up",
        "up-right",
    )
    direction = directions[round(4 * angle / math.pi) % len(directions)]
    prompt = (
        f"Locked overhead view of this flat sports tactics diagram. The single white ball "
        f"moves {direction} at a clockwise screen angle of {math.degrees(angle) % 360:.1f} degrees "
        f"from the right, initially moving {math.cos(angle):.3f} horizontally and {math.sin(angle):.3f} "
        "vertically per unit distance, positive down. "
    )
    if vx or vy:
        prompt += f"Initial speed is {math.hypot(vx, vy) / width:.3f} board widths per second. "
    if players:
        prompt += "The lime marker moves to receive it. "
        if len(players) > 1:
            prompt += "The cyan markers react. "
    return (
        board,
        prompt
        + "Keep the field and camera still, no people or text. One continuous five-second play.",
    )


def generate(data, folder):
    """Runs once in a bounded subprocess. Never retry a generation request."""
    import pan
    import reactor

    board, prompt = diagram(data)
    if not pan.balance() >= RESERVE:
        return 2
    start = folder / "formation.png"
    if not cv.imwrite(str(start), board):
        raise RuntimeError("Diagram encoding failed")
    gen = reactor.submit(
        prompt, seconds=SECONDS, seed=42, starting_frame=reactor.upload(start)
    )
    result = reactor.wait_for(gen, max_wait=180)
    url = next(f["url"] for f in result["files"] if f["name"] == "output.mp4")
    if urlsplit(url).scheme != "https":
        raise ValueError("Invalid output URL")
    movie = folder / "output.mp4"
    with requests.get(url, stream=True, timeout=30, allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError("Missing generation")
        with movie.open("xb") as f:
            for chunk in response.iter_content(65536):
                if f.tell() + len(chunk) > MAX_VIDEO:
                    raise ValueError("Output exceeds limit")
                f.write(chunk)
    cap = cv.VideoCapture(str(movie))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not (
            fps > 0
            and abs(cap.get(cv.CAP_PROP_FRAME_COUNT) / fps - SECONDS) < 0.25
            and cap.read()[0]
        ):
            raise ValueError("Unreadable generation")
    finally:
        cap.release()
    return 0


def run(job, data):
    output = {
        "status": "failed",
        "error": "FastPAN2 failed. Check Reactor before retrying.",
    }
    try:
        with TemporaryDirectory() as folder:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--generate"],
                cwd=folder,
                input=json.dumps(data, separators=(",", ":")).encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=TIMEOUT,
            )
            if proc.returncode == 2:
                output["error"] = "Reactor credit reserve reached."
            elif proc.returncode == 0:
                movie = Path(folder) / "output.mp4"
                if 0 < movie.stat().st_size <= MAX_VIDEO:
                    output = {"status": "ready", "bytes": movie.read_bytes()}
    except subprocess.TimeoutExpired:
        output["error"] = (
            "Timed out. Reactor may still be processing this request. Check before retrying."
        )
    except (OSError, subprocess.SubprocessError):
        pass
    finally:
        with _lock:
            _jobs[job] = output


@bp.before_request
def local_only():
    if (
        request.remote_addr not in ("127.0.0.1", "::1")
        or request.host.split(":")[0] not in ("localhost", "127.0.0.1")
        or request.headers.get("Origin", request.host_url.rstrip("/"))
        != request.host_url.rstrip("/")
        or request.headers.get("Sec-Fetch-Site") == "cross-site"
        or (
            request.endpoint != "live_branch.video"
            and request.headers.get("X-Foresight") != "local"
        )
    ):
        return jsonify(error="Local access only."), 403


@bp.post("")
def submit():
    if request.mimetype != "application/json":
        return jsonify(error="Expected JSON."), 415
    request.max_content_length = MAX_BODY
    try:
        data = request.get_json(silent=True)
    except RequestEntityTooLarge:
        return jsonify(error="Lock context too large."), 413
    except RecursionError:
        data = None
    if not valid(data):
        return jsonify(
            error="Invalid ball, velocity, passing angle or player coordinates."
        ), 400
    job = uuid.uuid4().hex
    with _lock:
        if any(j["status"] == "running" for j in _jobs.values()):
            return jsonify(error="A FastPAN2 generation is already running."), 409
        if len(_jobs) >= CAPACITY:
            _jobs.pop(next(iter(_jobs)))
        _jobs[job] = {"status": "running"}
        try:
            threading.Thread(target=run, args=(job, data), daemon=True).start()
        except RuntimeError:
            del _jobs[job]
            return jsonify(error="Cannot start FastPAN2."), 503
    return jsonify(id=job, status="queued"), 202


@bp.get("/<job>")
def status(job):
    with _lock:
        result = _jobs.get(job)
    if result is None:
        return jsonify(error="Unknown or expired generation."), 404
    state = {k: v for k, v in result.items() if k != "bytes"}
    if result["status"] == "ready":
        state["video"] = f"{bp.url_prefix}/{job}/video"
    return jsonify(id=job, **state)


@bp.get("/<job>/video")
def video(job):
    with _lock:
        payload = _jobs.get(job, {}).get("bytes")
    if not payload:
        return jsonify(error="Video unavailable."), 404
    return send_file(
        io.BytesIO(payload), mimetype="video/mp4", conditional=True, max_age=0
    )


if __name__ == "__main__" and sys.argv[1:] == ["--generate"]:
    raise SystemExit(
        generate(json.loads(sys.stdin.buffer.read(MAX_BODY + 1)), Path.cwd())
    )
