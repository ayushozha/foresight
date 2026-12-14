# Fresh tennis evaluation

The frozen [selection](results/tennisfresh/selection.json) covers every exact venue/date/match/game name shared by [2026 court recordings](https://huggingface.co/datasets/yonggest/tennis-video-26/tree/aeb8575206245762765933deb5487679c7d63c08/games) and [reference frames](https://huggingface.co/datasets/yonggest/tennis-track-26/tree/cd20cde8788eeac9dfa12de46e5ed4a6d8521d3b). Three venue codes, four dates and four game identifiers are represented. The files are different from the earlier TrackNet release. We cannot establish the identities of every participant or rule out unknown foundation-model exposure. No license for redistribution was verified.

Each game supplies a 164-frame window centered on the midpoint of its first longest consecutive run of reference JPEG filenames. This uses reference availability and therefore measures annotated play, not arbitrary points in a match. No image content, label coordinates or detector results determined the windows. All four videos are 60000/1001 fps. The two frozen stacks start cold, receive every frame from the original MP4 and share no player, sport, venue or ball labels. The original predictions were committed before the COCO files were requested. The reference is the center of a unique annotated ball box scaled to 1280 × 720. Unannotated, empty or ambiguous references are reported separately. Ball identity across endpoints is inferred from the single-ball convention. A hit requires a correct start and endpoint within 32 px. Missing forecasts count as misses. At 59.94 FPS the 100, 250, 500, 1000 and 2000 ms horizons are 6, 15, 30, 60 and 120 frames.

## Reproduce the recorded scores

From the project root run the following. No network or generation is required when all committed artifacts are present.

```sh
.runtime/bin/python tennisfresh_verify.py
.runtime/bin/python -m pytest -q tennisfresh_test.py
```

Read [report.json](results/tennisfresh/report.json) for the original Stream (`before`) and Unified (`after`) results. [commit.json](results/tennisfresh/commit.json) binds prediction files to the original model and selection. The score command checks those hashes, recomputes all counts using `livehd_audit.measure`, and refuses to replace differing results.

## Compare another predictor as a repeat only

Use `tennisfresh_score.frames(row)`, which returns aligned BGR frames without the keyframe lead-in. Raw `results/tennisfresh/<key>.mp4` excerpts also contain unscored lead-in and trailing frames. Read `<key>.json` for timing and compressed source range hashes, `<key>.predictions.json` for the alignment offset, and `<key>.coco.json` for source labels. Keep new predictions and their hashes separate from these originals. Each repeat loses the original blind status.

```python
from livehd_audit import measure
from tennisfresh_score import frames, predictions, reference, windows

for row in windows():
    fps = predictions(row)["details"]["fps"]
    model = RepeatPredictor(fps)
    rows = []
    for im in frames(row):
        out = model.step(im)
        rows.append(dict(ball=out["ball"], score=out["score"],
                         variants=out["forecast"]["variants"] if out["forecast"] else {}))
    print(row["key"], measure(rows, reference(row), fps, 32))
```

The initial loader rejected a reordered video packet after the chosen frame interval. Checking continuity through two frames past the selected end fixed this. OpenCV also skipped three priming packets in the first file. Before any forecasts, the alignment search was widened to ±12 frames for all four sources, rejecting ties, boundary matches or grayscale RMSE over 8. The original selection and models were unchanged. Failed setup artifacts are preserved under `loader_attempt` and `alignment_attempt`. The separate `tennisfresh_align.py` check compares the earliest and latest reference JPEGs inside each chosen window against nearby frames. The `tennisfresh_overlap.py` check compares one anchor per game with cached reference images from prior projects, including a sample of each rematch video.

## Results

Both models missed all 148 unique ball labels. The four games contributed 47, 30, 34 and 37 scorable observations. The other 508 frames comprise 486 without reference images and 22 with multiple ball boxes. Unified chose Cricket on 328 frames and Court motion on 328. Of its incorrect detections, 119 had scores of at least 0.8. Stream had 148 such errors. No end-to-end forecasts succeeded among 76, 56, 41 and 16 eligible pairs at 100, 250, 500 and 1000 ms. The 2-second horizon had zero eligible pairs. This result cannot distinguish the motion models because no starting detections were correct.

All eight timing checks found zero drift. The closest prior image among 1,274 samples had an RGB root mean square difference of 45.16 on a 0–255 scale. This sampled check cannot rule out all overlap.

The original scorer's file writer compares Python tuples with JSON arrays on a second run, so it rejects even an identical report. The verification command above checks the original scorer hash and compares its JSON output in memory. It leaves every original file unchanged.
