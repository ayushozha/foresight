"""Record and lock the selected model before regression."""

import json
from pathlib import Path

OUT = Path("results/balltime")
METHODS = [
    "base",
    "joint-expanded",
    "guarded",
    "adaptive",
    "adaptive-guarded",
    "stagger",
    "stagger-guarded",
    "distilled",
    "distilled-guarded",
]


def select(scores):
    methods = [m for m, r in scores.items() if r["p50p95"][1] <= 1000 / 30]
    return max(
        methods,
        key=lambda m: (
            scores[m]["hit32"],
            scores[m]["consistent"],
            -scores[m]["wrong"],
            -scores[m]["mean_ms"],
        ),
    )


def report():
    scores = {
        m: json.loads((OUT / (m + ".json")).read_text())["summary"] for m in METHODS
    }
    winner = select(scores)
    lines = [
        "# Football detector development benchmark",
        "",
        f"**{winner}** won on the game 4 development split. These 240 HD images come from 15 sequential windows of 16 frames, spanning three clips from the same game used to train on separate clips. This does not measure new-match generalization.",
        "",
        "| Method | Hits / 192 | Wrong | Missing | Unverified / 48 | Adjacent correct / 180 | Mean ms | p95 ms | Under 33.33ms / 240 | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in scores.items():
        lines.append(
            f"| {name} | {r['hit32']} | {r['wrong']} | {r['missing']} | {r['unverified']} | {r['consistent']} | {r['mean_ms']:.2f} | {r['p50p95'][1]:.2f} | {r['deadline']} | {r['fps']:.2f} |"
        )
    lines.extend(
        [
            "",
            "A hit requires a center within 32 pixels at 1280×720 normalization. Every miss is counted. Adjacent correct requires two consecutive labeled frames in the same window and both predictions correct. Unverified denotes an output on a frame without a ball label. Timing covers all detector updates including misses and cold frames. Model loading, JPEG decoding, players, forecasting, transport and display are excluded.",
            "",
            "The adaptive method scans with a small three-frame CNN at every frame, adding the full detector periodically or after uncertainty. Staggered versions alternate box verification and wide context scans on separate frames. Guarded uses two scales around candidate positions on uncertain box frames. Distilled versions replace the small CNN with one fine-tuned for 900 updates on 2,460 training images with 80% label loss and 20% supervision from the broader visual context teacher. Training and development used the existing local assets only. None of these detector timings measure PAN model inference.",
            "",
            "Run .export/bin/python balltime_distill.py then .export/bin/python balltime_bench.py base joint:expanded guarded adaptive adaptive-guarded stagger stagger-guarded distilled distilled-guarded in a separate output copy. Hardware and concurrent workloads can change latency.",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:15]))
    return winner


if __name__ == "__main__":
    report()
