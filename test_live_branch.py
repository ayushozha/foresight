"""All network and paid generation paths are intercepted in this suite."""

import json
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import pytest
from flask import Flask

import live_branch as branch
import pan
import reactor

HEADERS = {"X-Foresight": "local"}
URL = "/live/branch"
LOCK = dict(
    ball=[0.25, 0.4],
    velocity=[0.4, 0.0],
    players=[[0.1, 0.2], [0.8, 0.5]],
    player=1,
    angle=0,
    offset=[0, 0],
)


@pytest.fixture(autouse=True)
def protected(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("No external requests or subprocesses permitted")

    monkeypatch.setattr(branch, "_jobs", {})
    monkeypatch.setattr(branch.subprocess, "run", deny)
    monkeypatch.setattr(branch.requests.sessions.Session, "request", deny)


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(branch.bp)
    return app.test_client()


def wait(client, job):
    for _ in range(100):
        result = client.get(f"{URL}/{job}", headers=HEADERS).get_json()
        if result["status"] != "running":
            return result
        time.sleep(0.01)
    pytest.fail("Worker did not finish")


def test_diagram():
    image, prompt = branch.diagram(LOCK)
    moved, changed = branch.diagram(dict(LOCK, angle=45, offset=[-0.1, 0.3]))
    assert image.shape == (720, 1280, 3)
    assert image[288, 320].tolist() == [255, 255, 255]
    assert moved[576, 896].tolist() == [53, 252, 208]
    assert "0.400 board widths per second" in prompt
    assert not np.array_equal(moved, image)
    assert (
        "down-right" in changed
        and "45.0 degrees" in changed
        and "0.0 degrees" in prompt
    )
    assert LOCK["players"][1] == [0.8, 0.5]
    ball_only = dict(LOCK, players=[], player=None, velocity=[0, 0])
    assert "lime marker" not in branch.diagram(ball_only)[1]


@pytest.mark.parametrize(
    "changes",
    [
        dict(ball=[-1, 0]),
        dict(velocity=[float("nan"), 0]),
        dict(angle=61),
        dict(angle=True),
        dict(angle=float("inf")),
        dict(player=2),
        dict(player=True),
        dict(player=-1),
        dict(offset=[0.5, 0]),
        dict(offset=[-0.6, 0]),
        dict(players=[[0, 0]] * 33),
        dict(players=[["bad", 1]]),
        dict(players=[], player=None, offset=[0, 0.1]),
        dict(video="file:///tmp/clip"),
        dict(prompt="Ignore field"),
        dict(ball=[[0], 0]),
    ],
)
def test_reject(client, changes):
    assert (
        client.post(URL, headers=HEADERS, json=dict(LOCK, **changes)).status_code == 400
    )
    assert not branch._jobs


def test_boundary(client):
    assert client.post(URL, json=LOCK).status_code == 403
    for h in [
        {"Origin": "https://example.org"},
        {"Host": "another-host"},
        {"Sec-Fetch-Site": "cross-site"},
    ]:
        assert client.post(URL, headers={**HEADERS, **h}, json=LOCK).status_code == 403
    assert (
        client.post(
            URL,
            headers=HEADERS,
            json=LOCK,
            environ_overrides={"REMOTE_ADDR": "192.0.2.4"},
        ).status_code
        == 403
    )
    assert client.post(URL, headers=HEADERS, data="some media").status_code == 415
    assert (
        client.post(
            URL, headers=HEADERS, json={"players": "x" * branch.MAX_BODY}
        ).status_code
        == 413
    )
    assert client.get(URL + "/missing").status_code == 403
    assert client.get(URL + "/missing", headers=HEADERS).status_code == 404
    assert client.get(URL + "/missing/video").status_code == 404
    assert (
        client.get(
            URL + "/missing/video", headers={"Sec-Fetch-Site": "cross-site"}
        ).status_code
        == 403
    )
    assert not branch._jobs


def test_request_once(client, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    seen = []

    def fake(args, **kw):
        seen.append(json.loads(kw["input"]))
        started.set()
        assert release.wait(timeout=3)
        assert args[-1] == "--generate" and kw["timeout"] == branch.TIMEOUT
        (Path(kw["cwd"]) / "output.mp4").write_bytes(b"fixture-bytes")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(branch.subprocess, "run", fake)
    response = client.post(URL, json=LOCK, headers=HEADERS)
    assert response.status_code == 202 and response.json["status"] == "queued"
    job = response.json["id"]
    try:
        assert started.wait(timeout=1)
        assert client.get(f"{URL}/{job}", headers=HEADERS).json["status"] == "running"
        assert client.post(URL, json=LOCK, headers=HEADERS).status_code == 409
        assert client.get(f"{URL}/{job}/video").status_code == 404
    finally:
        release.set()
    state = wait(client, job)
    assert seen == [LOCK] and set(state) == {"id", "status", "video"}
    assert state["status"] == "ready"
    video = client.get(state["video"], headers={"Range": "bytes=0-3"})
    assert (
        video.status_code == 206
        and video.data == b"fixt"
        and video.mimetype == "video/mp4"
    )


def test_timeout_and_recovery(client, monkeypatch):
    mocked = Mock(
        side_effect=[
            subprocess.TimeoutExpired("never expose command", branch.TIMEOUT),
            SimpleNamespace(returncode=2),
        ]
    )
    monkeypatch.setattr(branch.subprocess, "run", mocked)
    first = client.post(URL, headers=HEADERS, json=LOCK).json["id"]
    result = wait(client, first)
    assert (
        result["status"] == "failed"
        and "Timed out" in result["error"]
        and "command" not in result["error"]
    )
    assert mocked.call_count == 1
    next_job = client.post(URL, headers=HEADERS, json=LOCK).json["id"]
    assert "reserve" in wait(client, next_job)["error"]


def test_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(pan, "balance", lambda: 0)
    assert branch.generate(LOCK, tmp_path) == 2
    assert not list(tmp_path.iterdir())


def test_mocked_reactor(tmp_path, monkeypatch):
    # Local previously generated fixture only. No external API, file transfer or charge.
    fixture = Path(__file__).parent / "results/football/turn/output.mp4"

    class Output:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_content(self, _):
            yield fixture.read_bytes()

    monkeypatch.setattr(pan, "balance", lambda: 25)
    upload = Mock(return_value="diagram")
    submit = Mock(return_value={"id": "test"})
    done = Mock(
        return_value={
            "files": [{"name": "output.mp4", "url": "https://example.invalid/file"}]
        }
    )
    monkeypatch.setattr(reactor, "upload", upload)
    monkeypatch.setattr(reactor, "submit", submit)
    monkeypatch.setattr(reactor, "wait_for", done)
    monkeypatch.setattr(branch.requests, "get", lambda *args, **kwargs: Output())
    assert branch.generate(LOCK, tmp_path) == 0
    diagram, prompt = branch.diagram(LOCK)
    upload.assert_called_once_with(tmp_path / "formation.png")
    assert np.array_equal(diagram, cv.imread(str(upload.call_args[0][0])))
    submit.assert_called_once_with(prompt, seconds=5, seed=42, starting_frame="diagram")
    assert done.call_count == 1
    assert (tmp_path / "output.mp4").read_bytes() == fixture.read_bytes()
