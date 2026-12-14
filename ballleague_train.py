"""Fine-tune the existing ball-only detector with disjoint amateur and HD game footage."""

import configparser
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from ballfinal_data import ROOT as BROADCAST
from ballhd_data import EXTRA, TRAIN, WINDOWS
from ballhd_data import ROOT as G4
from ballhd_extra import DEST, REPO, REV
from ballleague_source import HD, OUT, matches, metadata

DATA = (OUT / "training").resolve()
RUN = OUT / "runs" / "league" / "weights"
BASE = BROADCAST / "runs" / "expanded" / "weights" / "best.pt"
INPUT = (736, 1280)
EPOCHS = 7


def local_training():
    sources = []
    for key in TRAIN:
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read([G4 / key / "gameinfo.ini", G4 / key / "seqinfo.ini"])
        info = cfg["Sequence"]
        assert info["gameid"] == "4"
        ids = [
            int(k.split("_")[-1])
            for k, v in info.items()
            if k.startswith("trackletid_") and v.split(";")[0].strip() == "ball"
        ]
        table = np.loadtxt(G4 / key / "gt.txt", delimiter=",")
        table = table[np.isin(table[:, 1], ids)]
        width, height = int(info["imwidth"]), int(info["imheight"])
        starts = [n + d for n in WINDOWS for d in (0, 7, 15)] + [
            n + d for n in EXTRA for d in (1, 4)
        ]
        for n in starts:
            labels = []
            for x, y, w, h in table[table[:, 0] == n, 2:6]:
                x0, x1 = max(0, x), min(width, x + w)
                y0, y1 = max(0, y), min(height, y + h)
                if x1 > x0 and y1 > y0:
                    labels.append(
                        f"0 {(x0 + x1) / (2 * width)} {(y0 + y1) / (2 * height)} {(x1 - x0) / width} {(y1 - y0) / height}"
                    )
            sources.append((G4 / key / f"{n:06d}.jpg", "\n".join(labels)))
    return sources


def materialize():
    cfg = json.loads((OUT / "plan.json").read_text())
    source_metadata = metadata(REPO, REV, "clubmeta.json")
    source = json.loads((BROADCAST / "enriched" / "fit.json").read_text())
    assert not set(source["train"]) & set(source["val"])
    manifest = {}
    for split in ["train", "val"]:
        images = DATA / "images" / split
        labels = DATA / "labels" / split
        images.mkdir(exist_ok=True, parents=True)
        labels.mkdir(exist_ok=True, parents=True)
        files = []
        for path in source[split]:
            src = BROADCAST / "enriched" / "images" / split / Path(path).name
            annotation = BROADCAST / "enriched" / "labels" / split / (src.stem + ".txt")
            files.append((src, annotation.read_text()))
        if split == "train":
            files += local_training()
            for base, rows in [
                (DEST, json.loads((DEST / "manifest.json").read_text())["images"]),
                (HD, cfg["train"]),
            ]:
                for p in rows:
                    assert p.startswith("images/train/club_")
                    src = base / Path(p).name
                    txt = src.with_suffix(".txt")
                    reference = p.replace("images/", "labels/").replace(".jpg", ".txt")
                    assert matches(src.read_bytes(), source_metadata[p]) and matches(
                        txt.read_bytes(), source_metadata[reference]
                    )
                    files.append((src, txt.read_text()))
        manifest[split] = {}
        for src, txt in files:
            raw = src.resolve(strict=True)
            assert "sealed" not in raw.parts
            code = sha256(str(raw.relative_to(Path.cwd())).encode()).hexdigest()[:24]
            assert code not in manifest[split]
            dest = images / (code + src.suffix)
            if not dest.exists():
                dest.symlink_to(raw)
            assert dest.resolve() == raw
            (labels / (code + ".txt")).write_text(txt)
            manifest[split][code] = str(raw.relative_to(Path.cwd()))
        assert len(list(images.iterdir())) == len(files)
    assert not set(manifest["train"]) & set(manifest["val"])
    assert len(manifest["train"]) == 1386 + 645 + 808 and len(manifest["val"]) == 72
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        "train and development",
        len(manifest["train"]),
        len(manifest["val"]),
        flush=True,
    )
    cfg = DATA / "dataset.yaml"
    cfg.write_text(
        json.dumps(
            {
                "path": str(DATA),
                "train": "images/train",
                "val": "images/val",
                "names": ["ball"],
            }
        )
    )
    return cfg


def setup():
    root = OUT.resolve()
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


def train():
    config = materialize()
    detector = setup()(str(BASE))

    def progress(t):
        print("epoch", t.epoch + 1, "seconds", round(t.epoch_time, 2), flush=True)

    detector.add_callback("on_fit_epoch_end", progress)
    detector.train(
        data=str(config),
        imgsz=INPUT[1],
        batch=8,
        device="mps",
        workers=0,
        cache="ram",
        epochs=EPOCHS,
        project=str((OUT / "runs").resolve()),
        name=RUN.parent.name,
        exist_ok=False,
        seed=2028,
        optimizer="AdamW",
        lr0=0.0007,
        lrf=0.06,
        nbs=24,
        warmup_epochs=1,
        rect=True,
        mosaic=0.0,
        close_mosaic=0,
        scale=0.30,
        translate=0.06,
        hsv_h=0.018,
        hsv_s=0.5,
        hsv_v=0.40,
        amp=False,
        plots=False,
        verbose=False,
        save_period=-1,
    )


def export():
    detector = setup()(str(RUN / "best.pt"))
    assert detector.names == {0: "ball"}
    print(
        detector.export(
            format="onnx",
            imgsz=INPUT,
            dynamic=False,
            simplify=False,
            batch=1,
            device="cpu",
            opset=17,
        )
    )


if __name__ == "__main__":
    {"train": train, "export": export, "prepare": materialize}[sys.argv[1]]()
