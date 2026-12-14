"""Local football replay, benchmark and upload scan."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Blueprint, abort, jsonify, request, send_file

from football import scan

bp = Blueprint("football", __name__, url_prefix="/football")
base = Path(__file__).resolve().parent
game = base / "results/football"
audit = base / "results/audit"


@bp.get("")
def page():
    return send_file(base / "football.html")


@bp.get("/media/<key>")
def asset(key):
    if key in ("wide", "steal", "turn"):
        return send_file(game / key / "output.mp4")
    if key == "match":
        return send_file(base / "results/rematch/m302.mp4")
    if key == "event":
        event = json.loads((game / "event.json").read_text())
        source = json.loads((base / "results/rematch/validation.json").read_text())[
            "games"
        ]["302"]
        label = source["labels384"][event["frame"] + 3 - source["start"]]
        event["target"] = [x * 1280 / 384 for x in label]
        return jsonify(event)
    if key == "score":
        return send_file(audit / "score.json")
    if key == "plan":
        return send_file(audit / "plan.json")
    abort(404)


@bp.get("/frame/<clip>/<int:n>")
def frame(clip, n):
    plan = json.loads((audit / "plan.json").read_text())
    if clip not in plan["clips"] or not any(
        j <= n < j + plan["frames"] for j in plan["windows"]
    ):
        abort(404)
    return send_file(audit / clip / f"{n:06d}.jpg")


@bp.post("/scan")
def find_play():
    with TemporaryDirectory() as d:
        source = Path(d) / "play.mp4"
        request.files["video"].save(source)
        event, _ = scan(source)
        return jsonify(event=event)
