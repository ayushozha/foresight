# Independent basketball sequence audit

**Purpose.** Test the two previously frozen automatic pipelines on a new source without retraining, direct ball initialization or a sport hint. This checks the designated target in basketball drills and street play. The four clips do not represent four broadcast matches.

**Source.** [Fan et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Fan_LaSOT_A_High-Quality_Benchmark_for_Large-Scale_Single_Object_Tracking_CVPR_2019_paper.pdf) provide per-frame manual boxes. The [LaSOT mirror](https://huggingface.co/datasets/l-lt/LaSOT/tree/a97464600e8c1ab91eb91a47332a20732830585e) archive is pinned by revision in selection.json. The split follows the [PyTracking LaSOT evaluator](https://github.com/visionml/pytracking/blob/master/pytracking/evaluation/lasotdataset.py). Byte ranges recover the selected JPEGs and labels and ZIP CRCs verify their contents.

**Window.** The first 120 frames of each of the four test sequences, in numeric order, were fixed before downloading frame data. There is no warm-up or dropped prediction. All 480 target boxes were valid. Source labels were checked for alignment after selection and before inference. review.jpg shows frames 1, 40, 80, 120 in each sequence with the reference centers circled. The first clip includes several balls and other clips can include a second ball. A prediction on another real ball can count as a wrong target. No initial box, natural-language hint or label enters either stream. Both are reset at each sequence boundary.

**Scoring.** The original livehd_audit.measure scores each frame within 32 reference pixels at 1280 × 720. A forecast must start with a valid detection and land on the same target. Missing forecasts count as misses. Offsets are 3, 8, 15, 30 and 60 frames at a nominal 30 fps. The JPEG archive has no timestamps. Interpret frame offsets as primary and elapsed times as approximate. Consecutive frames are correlated.

**Evidence.** Run hoopsfresh_data.py, hoopsfresh_overlap.py, hoopsfresh.py in order in a clean output directory. Selection is written before staging. The existing unified freeze is rechecked. lock.json hashes inputs and code before inference. commit.json hashes both pipelines' outputs before scoring. Recheck existing artifacts with python -m pytest -q hoopsfresh_test.py. overlap.json screens all local sprint basketball tensors, prior available livehd basketball frames and all local rematch MP4s. This cannot rule out unseen portions of the original footage or overlap with external pretrained weights.

## Results

No frame pair met the duplicate screen of 6 differing bits or fewer across 480 × 38,747 comparisons. Minimum distance was 12 bits. Within the new set the closest cross-sequence pair was 14 bits apart.

| Measure | Stream | Unified |
|---|---:|---:|
| Target found | 30/480 | 36/480 |
| Wrong position | 424 | 444 |
| Missing | 26 | 0 |
| Wrong at reported score ≥0.8 | 129/138 | 323/333 |
| Combined hits +3 frames | 25/468 | 23/468 |
| +8 | 14/448 | 11/448 |
| +15 | 4/420 | 6/420 |
| +30 | 0/360 | 3/360 |
| +60 | 0/240 | 1/240 |

All target hits came from clip 6 for both models. Unified routed 406 frames to Cricket. This result does not support reliable transfer to the new source. Counter keys omitted from report.json represent zero counts. All 17 tests from hoopsfresh_test.py, test_livehd.py and test_rematch.py passed.
