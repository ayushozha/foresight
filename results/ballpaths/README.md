# Multi-path football detector

## Development

These 240 frames use 15 windows from clips 075–077 of game 4. Motion thresholds were fitted from 2,051 consecutive pairs in different clips of that same game. No camera shift, movement or occlusion labels are needed to run the detector. Each update compares up to five candidate patches with their appearances in the current frame. It measures local similarity for both the ball and its surroundings. Concurrent workloads were uncontrolled, so latency comparisons are approximate.

| Variant | Correct within 32px | Wrong | Missing | Unverified | Adjacent correct | Mean ms | p95 ms | Within 33.33ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stagger-guarded | 159/192 (82.81%) | 29 | 4 | 35/48 | 145/180 | 15.61 | 31.23 | 231/240 |
| paths | 169/192 (88.02%) | 22 | 1 | 40/48 | 156/180 | 16.50 | 33.10 | 229/240 |
| dual | 168/192 (87.50%) | 18 | 6 | 43/48 | 156/180 | 21.81 | 37.74 | 209/240 |
| large | 171/192 (89.06%) | 13 | 8 | 37/48 | 157/180 | 25.09 | 39.48 | 187/240 |

Paths uses the staggered detector with local patch checks. Dual averages an additional 540p CNN. Large uses that second CNN at 720p. The predeclared rule selected Large before historical replay.

## Historical replay

A prior benchmark had already used these 39 sequences from two games. This comparison cannot prove generalization to new matches. Each frame matched the previous SHA-256 digest and both models used the same historical label set. All predictions were written before scoring. Timings cover detector calls only. The two detectors ran separately.

| Variant | Correct within 32px | Wrong | Missing | Unverified | Adjacent correct | Mean ms | p95 ms | Within 33.33ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stagger-guarded | 2680/3766 (71.16%) | 1063 | 23 | 131/134 | 2541/3718 | 15.12 | 34.80 | 3664/3900 |
| large | 2526/3766 (67.07%) | 1230 | 10 | 130/134 | 2434/3718 | 29.00 | 54.67 | 2778/3900 |

Large recovered 201 prior failures, lost 355 prior successes and shared 885 failures with the baseline. Labels without a prediction count as failures. Unverified outputs occurred on images without ball annotations. Accuracy uses the nearest labeled center at normalized 1280×720. Adjacent success requires both consecutive labeled frames to be correct in the same sequence.

| Game | Clip | Ball-labeled | Staggered guarded | Large |
|---|---|---:|---:|---:|
| 6 | SNMOT-097 | 100 | 54 | 49 |
| 6 | SNMOT-098 | 98 | 63 | 58 |
| 6 | SNMOT-099 | 100 | 91 | 73 |
| 6 | SNMOT-100 | 100 | 92 | 93 |
| 6 | SNMOT-101 | 100 | 38 | 31 |
| 6 | SNMOT-102 | 100 | 57 | 78 |
| 6 | SNMOT-103 | 100 | 68 | 83 |
| 6 | SNMOT-104 | 96 | 92 | 96 |
| 6 | SNMOT-105 | 100 | 54 | 27 |
| 6 | SNMOT-106 | 100 | 31 | 0 |
| 6 | SNMOT-107 | 100 | 21 | 16 |
| 6 | SNMOT-108 | 97 | 67 | 75 |
| 6 | SNMOT-109 | 95 | 75 | 67 |
| 6 | SNMOT-110 | 100 | 84 | 91 |
| 6 | SNMOT-111 | 100 | 86 | 87 |
| 6 | SNMOT-112 | 97 | 71 | 60 |
| 6 | SNMOT-113 | 100 | 100 | 100 |
| 6 | SNMOT-114 | 100 | 77 | 59 |
| 6 | SNMOT-115 | 100 | 7 | 1 |
| 9 | SNMOT-151 | 100 | 89 | 99 |
| 9 | SNMOT-152 | 100 | 100 | 100 |
| 9 | SNMOT-153 | 100 | 80 | 75 |
| 9 | SNMOT-154 | 100 | 78 | 53 |
| 9 | SNMOT-155 | 100 | 87 | 52 |
| 9 | SNMOT-156 | 0 | 0 | 0 |
| 9 | SNMOT-157 | 100 | 96 | 96 |
| 9 | SNMOT-158 | 100 | 100 | 98 |
| 9 | SNMOT-159 | 98 | 61 | 10 |
| 9 | SNMOT-160 | 100 | 92 | 100 |
| 9 | SNMOT-161 | 99 | 67 | 76 |
| 9 | SNMOT-162 | 94 | 79 | 76 |
| 9 | SNMOT-163 | 100 | 49 | 61 |
| 9 | SNMOT-164 | 100 | 94 | 92 |
| 9 | SNMOT-165 | 100 | 90 | 97 |
| 9 | SNMOT-166 | 98 | 79 | 89 |
| 9 | SNMOT-167 | 94 | 29 | 31 |
| 9 | SNMOT-168 | 100 | 76 | 70 |
| 9 | SNMOT-169 | 100 | 92 | 84 |
| 9 | SNMOT-170 | 100 | 14 | 23 |

## Evidence

Freeze SHA-256 `7d97093931e525b32be8c378ecfa660d5ed9b3d72d486c18ebb06c8646186e71`
Prediction SHA-256 `b3bc4d3d1979eb13f9d66a74c479a471219ed5d8bc2e321a5e91f1859c0601b9`

See [protocol](PROTOCOL.md), [frozen plan](freeze.json), [every scored frame](historical.json).

## Interpretation

The development gain did not transfer to the historical matches. The existing deployed detector was left in place. A stronger test requires entire matches from independent competitions held aside before training, with blind center annotations and an explicit category for out-of-frame or occluded balls. Reserve separate matches from the new sources for model development. Score once after freezing, keep every failure, and publish results per match.
