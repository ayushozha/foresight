"""Regression checks for the independent PAN2 training sources and download guard."""

import hashlib
import json

import cv2 as cv
import numpy as np
import pytest

import panhd_download as dl
from panhd import ROOT
from panhd_export import local_tracks, orange_ball, public_track
from panhd_local import inputs


def test_resume_and_verify(tmp_path, monkeypatch):
    data = b"0123456789abcdefgh"
    info = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(dl, "ROOT", tmp_path)
    monkeypatch.setattr(dl, "BLOCK", 4)
    monkeypatch.setattr(dl, "room", lambda *_: None)
    monkeypatch.setattr(
        dl, "request_range", lambda url, first, last, total: data[first : last + 1]
    )
    partial = tmp_path / "model.part"
    partial.write_bytes(data[:3])
    dl.fetch("model.safetensors", info)
    assert (tmp_path / "model.safetensors").read_bytes() == data
    assert not partial.exists()
    with pytest.raises(ValueError):
        dl.fetch("model.safetensors", dict(info, sha256="invalid"))


def test_low_disk_pauses_before_write(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dl.shutil, "disk_usage", lambda _: type("Disk", (), dict(free=dl.MINIMUM))()
    )
    with pytest.raises(OSError):
        dl.room(tmp_path, 1)


def test_inputs_separate_prompts_and_model():
    run = inputs(123)
    assert run["checkpoint"] == dl.MODEL and "fast" not in dl.MODEL
    assert run["frames"] == 73 and run["cfg"] == 2.5 and run["steps"] == 50
    assert run["negative"] != run["prompt"]
    assert json.loads((ROOT / "published.json").read_text()) == public_track()


def test_missing_and_ambiguous_foreground():
    canvas = np.zeros((288, 512, 3), np.uint8)
    assert orange_ball(canvas) is None
    cv.circle(canvas, (50, 60), 10, (0, 105, 245), -1)
    assert orange_ball(canvas) == [50.0, 60.0]
    cv.circle(canvas, (160, 60), 10, (0, 105, 245), -1)
    assert orange_ball(canvas) is None


def test_unverified_video_rejected(tmp_path):
    (tmp_path / "request.json").write_text(json.dumps(inputs(123)))
    (tmp_path / "output.mp4").write_bytes(b"corrupt")
    (tmp_path / "receipt.json").write_text(json.dumps(dict(sha256="invalid")))
    with pytest.raises(ValueError, match="Invalid video hash"):
        local_tracks(tmp_path)
