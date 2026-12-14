# Causal motion study

The model takes screen observations up to and including the current frame. It waits for three observations and resets after long gaps or implausible jumps. Every output contains five predictions at 100, 250, 500, 1000 and 2000 ms. Coordinates are in source pixels. These are alternative screen paths. A single moving broadcast camera cannot directly establish depth, spin rate, or a player's intent.

## Training evidence

- Real labels come only from [SoccerNet Tracking](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023), training game 4, sequences 060–074. All 18 labeled ball identities stay separate. The diagnostic uses later sequences 075–077 of that game.
- The FastPAN2 source comprises 10 saved generations at 24 fps from `results/horizon`, seeded from seven basketball clips and three other ball clips. OpenCV template matching yielded 1,133 positions. The first 37 positions from each match the earlier extraction. A repeated texture can confuse the tracker and some trajectories have large jumps.
- PAN 2 motion comes from 320 tracked visual features in the [official IFM demo](https://huggingface.co/IFM/PAN2/blob/main/assets/video.mp4) and two ball traces from a [published third-party PAN 2 NVFP4 video](https://huggingface.co/BennyDaBall/PAN2-NVFP4-ComfyUI/blob/main/assets/PROMPTS.md). Both are indirect sources. The official features include moving background patches after median motion subtraction. Neither source demonstrates fresh PAN 2 inference on a match.
- The real data term has weight 1. The FastPAN2 term adds 0.20. The PAN 2 term adds 0.16 from the official demo and 0.04 from the published ball example. Each group is normalized by its number of windows. Weighted robust regression fits each horizon and each source combination independently. No generator weights changed.
- The history contains projected positions at 160, 80, 40 and 0 ms before the forecast. It uses linear interpolation when observations are available and extrapolates the earliest slope at startup. Training adds up to 2 px standard deviation of Gaussian measurement noise. Training windows must have valid points for all history and target timestamps.
- Five-fold validation on the 15 training sequences groups three clips per fold. The criterion is average Euclidean endpoint error across four students and five horizons with equally weighted horizons. The original fit scored 62.22 px, removing possible template identity swaps scored 62.61, horizontal reflection scored 61.77, and both changes scored 62.01. Reflection was best for every student separately. The identity filter truncates a synthetic track at a jump greater than 40 px. Validation used no downstream test clips.
- `sources.json` records the tracks and hashes. `model.json` includes per-horizon counts before horizontal duplication. Counts within clips are correlated. `initial/` preserves the earlier data without the third-party PAN 2 sample and the earlier development diagnostic.

## Reading the results

The six variants share observations. Linear uses the last three observations to estimate constant screen velocity. Physics uses camera-compensated velocity, brief acceleration, drag and estimated player collisions. Real, FastPAN2, PAN 2 and Both are the four fitted students. Both is always the default forecast. Flight and spin overlays are separate illustrative branches. They use projected gravity, surface bounce and a hypothetical angular turn rate of ±0.32 rad/s. The physics assumptions cannot verify actual spin or collisions. The confidence value discounts detector confidence for inconsistent motion. It is uncalibrated.

The player model matches centers to nearby prior detections with motion compensation. Crossing players can exchange IDs. The surface estimator uses the largest connected region of the dominant central color. Visible size is in pixels and the optional approximate width in meters assumes a standing height of 1.78 m near the measured row. This cannot establish full regulation pitch dimensions when the camera clips the field.

`dev.json` measures prediction from exact labeled ball histories without camera or player input. Every labeled start and same-identity endpoint pair enters the denominator, including cold starts. Endpoints use linear interpolation to nominal timestamps. Distances are reported only for issued predictions. This is a same-game diagnostic. Use the independent live pipeline report for end-to-end performance.

## Reproducibility

Run from the project root in a copy containing the original inputs. Extraction, cross-validation, fitting and development scoring overwrite derived artifacts. Keep the frozen workspace unchanged.

```sh
.runtime/bin/python motionhd_data.py
.runtime/bin/python motionhd_validate.py
.runtime/bin/python motionhd_fit.py
.runtime/bin/python motionhd_dev.py
```

Run `.runtime/bin/python -m pytest -q motionhd_test.py` in place to verify inference and reproduce all 20 coefficient matrices without overwriting any weights.
