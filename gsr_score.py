"""Paired GSR benchmark. Commit all fresh PAN2 refit predictions before fetching labels."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import football_source
from gsr_predict import bind, freeze
from gsr_stage import ROOT, selection
from livehd_audit import digest, measure
from livehd_people import compare
from motionfinal import Predictor as ContextPredictor
from motionhd import Predictor
from unified_audit import DEST
from unified_audit import verify as verify_unified

MODEL = Path("results/panhd/refit/model.json")
NAMES = ("original", "broadcast", "unified")


def tracks(sequence):
    pairs = json.loads((ROOT / sequence / "predictions.json").read_text())["rows"]
    extra = json.loads((DEST / "gsr" / (sequence + ".json")).read_text())
    for a, b in zip(pairs, extra, strict=True):
        a["unified"] = b
    return pairs


def verify(plan):
    freeze()
    verify_unified()
    report = json.loads((DEST / "gsr/commit.json").read_text())
    assert report["freeze"] == digest(DEST / "freeze.json")
    assert set(report["outputs"]) == set(plan["sequences"])
    for name, sha in report["outputs"].items():
        assert digest(DEST / "gsr" / (name + ".json")) == sha
    saved = json.loads((ROOT / "commit.json").read_text())
    assert set(saved) == set(plan["sequences"])
    for seq, record in saved.items():
        folder = ROOT / seq
        assert digest(folder / "predictions.json") == record["predictions"]
        assert digest(folder / "inputs.json") == record["inputs"]
        for path, sha in json.loads((folder / "inputs.json").read_text()).items():
            assert digest(ROOT / path) == sha
        assert len(tracks(seq)) == plan["last"] - plan["first"] + 1


def replay(pairs, name, fps, weights=None):
    cls = ContextPredictor if name == "unified" and weights is None else Predictor
    model = cls(fps=fps, model=weights)
    out = []
    for pair in pairs:
        row = pair[name]
        f = model.update(
            row["ball"],
            players=row["people"],
            shift=row["shift"],
            confidence=row["score"],
        )
        variants = f["variants"] if f else {}
        if weights is None:
            if variants != row["variants"]:
                raise ValueError("Motion replay mismatch")
        out.append(
            dict(
                ball=row["ball"],
                score=row["score"],
                players=model.player_predictions,
                variants=variants,
            )
        )
    return out


def commit_refit(plan):
    verify(plan)
    weights = json.loads(MODEL.read_text())
    assert weights["refit_sha256"] == digest("panhd_refit.py")
    bind(
        ROOT / "refit-freeze.json",
        {
            str(p): digest(p)
            for p in (
                MODEL,
                ROOT / "commit.json",
                DEST / "gsr/commit.json",
                Path(__file__),
                Path("livehd_people.py"),
            )
        },
    )
    commits = {}
    for seq in plan["sequences"]:
        pairs = tracks(seq)
        p = ROOT / seq / "refit.json"
        outputs = {}
        for name in NAMES:
            replay(pairs, name, plan["fps"])
            outputs[name] = replay(pairs, name, plan["fps"], weights)
        bind(p, outputs)
        commits[seq] = digest(p)
    bind(ROOT / "refit-commit.json", commits)


def labels(data, plan):
    images = {r["file_name"]: r for r in data["images"]}
    ann = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in (1, 2, 4):
            ann[a["image_id"]].append(a)
    balls, people = [], []
    for j in range(plan["first"], plan["last"] + 1):
        image = images[f"{j:06d}.jpg"]
        assert image["is_labeled"]
        sx, sy = 1280 / image["width"], 720 / image["height"]
        ball, persons = {}, {}
        for row in ann[image["image_id"]]:
            key = row["track_id"]
            box = row["bbox_image"]
            xy = [sx * box["x_center"], sy * box["y_center"]]
            if row["category_id"] == 4:
                assert key not in ball
                ball[key] = xy
            else:
                assert key not in persons
                persons[key] = xy + [sx * box["w"], sy * box["h"]]
        balls.append(ball)
        people.append(persons)
    return balls, people


def score():
    z, plan = selection()
    commit_refit(plan)
    results = {}
    games = defaultdict(lambda: defaultdict(Counter))
    total = defaultdict(Counter)
    for seq in plan["sequences"]:
        path = ROOT / seq / "Labels-GameState.json"
        if not path.exists():
            raw = football_source.files(z, [f"{seq}/{path.name}"])[0]
            with path.open("xb") as f:
                f.write(raw)
        data = json.loads(path.read_text())
        info = data["info"]
        assert info["frame_rate"] == plan["fps"] and info["name"] == seq
        game = info["game_id"]
        balls, people = labels(data, plan)
        pairs = tracks(seq)
        refits = json.loads((ROOT / seq / "refit.json").read_text())
        counts = {}
        for name in NAMES:
            rows = [row[name] for row in pairs]
            counts[name] = measure(rows, balls, plan["fps"], plan["radius"])
            counts[name + "_refit"] = measure(
                refits[name], balls, plan["fps"], plan["radius"]
            )
            counts[name + "_players"] = compare(
                [r["players"] for r in refits[name]], people, plan["fps"]
            )
        for key, values in counts.items():
            games[game][key].update(values)
            total[key].update(values)
        results[seq] = dict(game=game, counts=counts, sha256=digest(path))
    bind(ROOT / "report.json", dict(total=total, games=games, sequences=results))


if __name__ == "__main__":
    score()
