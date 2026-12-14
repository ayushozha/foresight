"""Fine-tune and export a single-class ball detector from Ultralytics YOLO11n."""

import argparse
import json
import os
from pathlib import Path

from ballfinal_data import PLAN, ROOT, jobs, path_of, source

BASE = Path("results/detection/yolo11n.pt")


def materialize(extra):
    cfg = json.loads(PLAN.read_text())
    root = (ROOT / ("enriched" if extra else "action")).resolve()
    metadata = {s["filepath"]: s for s in source.samples()}
    groups = {
        "train": [p for _, _, p in jobs("train")],
        "val": [p for _, _, p in jobs("dev")],
    }
    if extra:
        groups["train"] += cfg["train_replay"]
    assert not set(groups["train"]) & set(groups["val"])
    for split, paths in groups.items():
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for key in paths:
            row = metadata[key]
            if (row["match"] in cfg["train_matches"]) != (split == "train"):
                raise ValueError("Incorrect split")
            src = path_of(key).resolve(strict=True)
            name = src.stem
            dest = images / (name + ".png")
            if not dest.exists():
                dest.symlink_to(src)
            assert dest.resolve() == src
            out = []
            for item in row["ground_truth"]["detections"]:
                if item["label"] == "Ball":
                    x, y, w, h = item["bounding_box"]
                    left, right = max(0, x), min(1, x + w)
                    top, bottom = max(0, y), min(1, y + h)
                    assert left < right and top < bottom
                    out.append(
                        f"0 {(left + right) / 2} {(top + bottom) / 2} {right - left} {bottom - top}"
                    )
            (labels / (name + ".txt")).write_text("\n".join(out))
        assert len(list(images.glob("*.png"))) == len(paths)
    (root / "fit.json").write_text(json.dumps(groups, indent=1))
    doc = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": ["ball"],
    }
    (root / "dataset.yaml").write_text(json.dumps(doc))
    return root / "dataset.yaml"


def setup():
    root = ROOT.resolve()
    os.environ.update(
        YOLO_CONFIG_DIR=str(root / "config"),
        MPLCONFIGDIR=str(root / "mpl"),
        TORCH_HOME=str(root / "torch"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_VERBOSE="false",
    )
    from ultralytics import YOLO

    return YOLO


def train(name, epochs, extra, initial):
    YOLO = setup()
    data = materialize(extra)
    model = YOLO(str(initial))

    def progress(trainer):
        print(
            "epoch",
            trainer.epoch + 1,
            "of",
            trainer.epochs,
            "elapsed",
            round(trainer.epoch_time, 1),
            flush=True,
        )

    model.add_callback("on_fit_epoch_end", progress)
    model.train(
        data=str(data),
        imgsz=1024,
        batch=12,
        device="mps",
        workers=0,
        cache="ram",
        epochs=epochs,
        project=str((ROOT / "runs").resolve()),
        name=name,
        exist_ok=False,
        seed=791,
        optimizer="AdamW",
        lr0=0.0008 if extra else 0.0014,
        lrf=0.05,
        nbs=24,
        warmup_epochs=1,
        rect=True,
        mosaic=0.0,
        close_mosaic=0,
        scale=0.28,
        translate=0.08,
        hsv_h=0.018,
        hsv_s=0.5,
        hsv_v=0.4,
        amp=False,
        plots=False,
        verbose=False,
        save_period=-1,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--initial", type=Path, default=BASE)
    ap.add_argument("--epochs", type=int, default=9)
    a = ap.parse_args()
    train(a.name, a.epochs, a.extra, a.initial)
