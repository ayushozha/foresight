"""Tests for the sealed external cohort and development rule."""

import hashlib
import json

import numpy as np
import pytest

import ballleague_audit as audit
import ballleague_train as train
from ballleague_dev import rank
from ballleague_overlap import fingerprint
from ballleague_score import bootstrap, centers
from ballleague_source import OUT, REV, SOURCE, VERSION, matches
from balltime_bench import summarize


def test_sealed_plan():
    doc = json.loads(audit.PLAN.read_text())
    assert (doc["holdout_source"], doc["version"], doc["train_version"]) == (
        SOURCE,
        VERSION,
        REV,
    )
    catalog = json.loads((OUT / "meta.json").read_text())
    intended = {
        r["rfilename"] for r in catalog["siblings"] if r["rfilename"].endswith(".jpg")
    }
    assert {r["image"] for r in doc["holdout"]} == intended
    assert (
        len(doc["holdout"]) == 1237 and len({r["clip"] for r in doc["holdout"]}) == 14
    )
    assert len(doc["train"]) == 607 and all(
        p.startswith("images/train/club_") for p in doc["train"]
    )
    seen = json.loads((train.DEST / "manifest.json").read_text())["images"]
    assert len(set(doc["train"]) | set(seen)) == 808


def test_ordinal_reset():
    rows = [{"clip": k, "n": i} for k, i in [("a", 1), ("a", 2), ("a", 4), ("b", 5)]]
    assert [(s, f) for _, s, f in audit.sequence(rows)] == [
        (1, True),
        (1, False),
        (4, True),
        (5, True),
    ]


def test_label_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "LOCK", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        audit.verify()


def test_validation_only_balanced_score():
    temporal = {
        "frames": 240,
        "labeled": 192,
        "hit32": 192,
        "consistent": 180,
        "wrong": 0,
        "mean_ms": 25,
    }
    still = {"frames": 72, "labeled": 56, "hit32": 0, "wrong": 56, "mean_ms": 35}
    assert rank(temporal, still)[0] == 0.5
    incomplete = {**temporal, "frames": 239}
    with pytest.raises(AssertionError):
        rank(incomplete, still)


def test_training_eligibility():
    frames = train.local_training()
    assert len(frames) == 645
    assert all(src.parent.name in train.TRAIN for src, _ in frames)
    for _, txt in frames:
        for line in txt.splitlines():
            assert centers(line.encode())


def test_raw_blob_verification():
    raw = b"football"
    meta = {"blobId": hashlib.sha1(b"blob 8\0" + raw).hexdigest(), "size": 8}
    assert matches(raw, meta) and not matches(b"footBall", meta)


def test_visual_hash():
    image = np.random.default_rng(123).integers(256, size=(360, 640, 3), dtype=np.uint8)
    a, b, c = fingerprint(image)
    assert (
        a == hashlib.sha256(image.tobytes()).hexdigest()
        and b.shape == (8,)
        and c.shape == (36, 64)
    )


def test_all_failures_and_unlabeled():
    assert centers(b"0 .5 .25 .1 .1\n") == [[640, 180]]
    assert centers(b"") == []
    rows = [
        {
            "ms": 1,
            "mode": "full",
            "point": point,
            "err": err,
            "clip": "x",
            "start": 0,
            "n": n,
            "labeled": n != 3,
        }
        for n, (point, err) in enumerate(
            [([640, 180], 0), ([120, 45], 525), (None, None), ([8, 1], None)]
        )
    ]
    stats = summarize(rows)
    assert stats["frames"] == 4 and stats["labeled"] == 3
    assert (
        stats["hit32"] == stats["wrong"] == stats["missing"] == stats["unverified"] == 1
    )
    assert stats["consistent"] == 0 and stats["pairs"] == 2
    assert np.allclose(bootstrap([stats, stats], np.array([[0, 1], [1, 1]])), 1 / 3)
