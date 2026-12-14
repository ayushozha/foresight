# Published TrackNet comparison

This was a repeat on the [same ten clips](courthd_replay.md) after the external reference rows were known. The model, input hashes and evaluation criteria were [frozen](results/tennis_tracknet/freeze.json) before this run. No parameters were fitted or adjusted. All 6,808 presentation timestamps were processed, including the first two frames of each video with no TrackNet output.

| Method | Published CSV coordinates | Excluding inferred corner markers | Wrong on noncorner | Missing on noncorner |
| --- | ---: | ---: | ---: | ---: |
| Dedicated TrackNet | 1,913/6,787 (28.19%) | 1,913/2,237 (85.52%) | 73 | 251 |
| Original automatic | 1,951/6,787 (28.75%) | 1,951/2,237 (87.22%) | 262 | 24 |
| HD automatic | 2,033/6,787 (29.95%) | 2,033/2,237 (90.88%) | 200 | 4 |

HD found 120 more balls than TrackNet on the inferred noncorner subset, gaining 5.36 percentage points. It also produced 127 more wrong positions. HD won eight clips and lost video3 (147 vs 150) and video10 (34 vs 63). Review the [aggregate results](results/tennis_tracknet/scores.json) and [per-video counts](results/tennis_tracknet/details.json).

The [PyTorch reimplementation](https://github.com/yastrebksv/TrackNet/tree/730ea17a324321c553c480179caa8ff13e4cf553) by yastrebksv uses an 18-layer encoder-decoder. We reimplemented its architecture locally, verified the [mirrored checkpoint](https://huggingface.co/kjfk/tracknet-tennis-ball-mirror/tree/1cd650376c405fed6ae5103bad704310a6e52dda) against the listed SHA-256 (`c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076`), and loaded it with PyTorch's weights-only mode. All 126 state entries matched, totaling 10,708,032 parameters. The mirror's attribution to the author could not be independently verified against a separate upstream checksum.

The comparison follows the author's causal inference logic. Inputs are current, previous and second previous BGR images at 640 × 360 divided by 255. The 256-channel argmax undergoes the original integer conversion, threshold and Hough circle extraction. The first circle center scales by two to 1280 × 720. We omitted future-aware outlier rejection and interpolation. TrackNet was applied directly to every clip as a dedicated tennis detector. The other systems routed each video automatically. The run used MPS float32. Timing in the first video includes a deliberate pause for a separate GPU job, so this comparison makes no speed claim.

Run `.runtime/bin/python tennis_tracknet_score.py` to recheck all commitments and score the saved predictions. Run `.runtime/bin/python -m pytest -q test_tennis_tracknet.py test_courthd.py test_courthd_display.py` to check the data contract and scorer. The original inference command is `.export/bin/python tennis_tracknet.py`. It reuses existing predictions and refuses mismatched inputs.
