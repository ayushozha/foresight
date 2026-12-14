# Football ground-plane projection

Standalone training diagnostics only. The models and scoring in the app, the sealed GSR partition and pending evaluation sets are untouched.

## Integration

```python
from groundplane import PitchDetector, fit
from groundplane_size import estimate

detect = PitchDetector("results/groundplane/pitch.onnx")  # once
points = detect(frame_bgr)
dimensions = estimate(points)  # optional experimental diagnostic
plane = fit(points)  # or fit(points, (known_length_m, known_width_m))
positions = plane.players(people) if plane is not None else []
```

Input is 32 × (pixel x, pixel y, confidence) in [Roboflow order](https://github.com/roboflow/sports/blob/main/sports/configs/soccer.py). The train labels use 14–17 for the halfway line and 31–32 for the sides of the centre circle as confirmed by the first label. The separate model-card diagram uses a different ordering. Template geometry uses [IFAB Law 1](https://www.theifab.com/laws/latest/the-field-of-play/) with penalty arc intersections, and defaults to an assumed 105 × 68 m. Supply the known venue dimensions if available.

Each person needs centre x, centre y and height h in the same pixel coordinate system as the frame. Feet are approximated by the lower midpoint, so a cropped or jumping player is unreliable. The origin is the far-left corner, x runs rightward and y towards the camera. Each output retains the input id if supplied. A missing plane means insufficient geometry. A missing xy_m means an invalid or off-pitch point. Only display positions with supported=true for a conservative overlay. Other mapped points extrapolate beyond the area enclosed by the reliable markings. Recompute after camera motion. Never use the plane for an airborne ball.

## Reproduction

From the project root use the .runtime Python interpreter to run groundplane_data.py, groundplane_check.py, groundplane_size.py and pytest -q groundplane_test.py. The optional [Roboflow ONNX export](https://huggingface.co/SzymonKulpinski/football-pitch-detection-onnx) is AGPL-3.0, local only. [Football project, football-field-detection](https://universe.roboflow.com/football-project-pifbc/football-field-detection-f07vi-d0ele), mirrored by [martinjolif](https://huggingface.co/datasets/martinjolif/football-pitch-detection) under CC BY 4.0, supplied the training coordinates converted from normalized values into pixels. See sources.json for pinned URLs and SHA-256 hashes. No training data or model is part of the pitch deck.

## What the measurements mean

The predeclared protocol.md omits one annotated landmark at a time and projects it from the remaining marks. All 255 training views fit with full annotations. Of 3,879 omitted points, 3,875 returned and 3,744 (96.5% of all) were within 2 m of the template. Median 0.356 m, p90 1.100 m and maximum 21.89 m apply only to returned points. See residuals.json for all attempts. These errors measure landmark consistency under the assumed template. They cannot measure player error or accuracy on new matches.

The separate exploratory size calculation fits only fixed penalty markings. Twice the inferred distance from the goal line to midfield gives length. Twice the lateral offset from the pitch axis to either touchline gives width. A median needs two votes, which may be correlated. From 255 training views, 197 gave a length (median 105.13 m, p10–90 101.99–110.98 m) and 202 a width (median 67.04 m, p10–90 64.82–68.67 m). Three lengths and one width exceeded regulation bounds, with maxima of 163.68 m and 102.40 m. All estimates are retained in sizes.json. No actual surveyed dimensions exist here, so use this only as a diagnostic. The projector does not substitute inferred dimensions silently.

## Automatic coverage on game 4

The first available frame of each of 15 training sequences yielded 13 accepted fits. Of 286 annotated player, goalkeeper and referee boxes, 246 projected onto the template, but only 60 (21.0% of all boxes) landed inside the area bounded by reliable landmarks. No verified player metre labels exist. Median CPU detection and fit took 11.24 seconds per frame under concurrent machine load, excluding initialization. This is for paused inspection only. See game4.json for every frame and report.json for totals.

For app integration call groundplane_live.project(image_bgr, people) with 1280 × 720 BGR uint8 and motionhd.players_step centre boxes. It returns a JSON-compatible object with players, size_m, estimates, inliers, fit_rms_m and latency_ms. A failed fit returns no players and no size. Unreliable positions retain id and foot_px but xy_m is null. Model initialization and lock waiting are included in this helper's latency. Neither fit residual nor coverage measures player-position accuracy.
