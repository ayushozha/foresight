# Foresight live tracking

Start the local Flask app with `.runtime/bin/python server.py` in this folder. Open [Live HD](http://127.0.0.1:7841/live) or [a random cricket delivery](http://127.0.0.1:7841/live?sport=cricket). Select a sample, upload a file or grant camera access. Choose a horizon to see the ball forecast, alternative flights, straight-line baseline and player paths. The next observation updates the prediction. The chart compares old forecasts with later detections. A tracker can be consistently wrong, so that comparison does not establish accuracy.

## Frozen study

The [model hashes](results/livehd/freeze.json) cover the detector, training artifacts, motion predictor, source adapters and scoring code. Input hashes and forecasts are recorded separately for each cohort. The scorer requires a matching prediction commit and the original hashes. These are local integrity checks. Independent third-party attestations and knowledge of foundation-model training data are unavailable.

The [sampling plan](results/livehd/selection.json) fixes the same windows and denominator policy for all variants. Score every frame, including cold starts. A 32-pixel tolerance on a 1280 × 720 grid is wider than many actual balls. The UI also reports a stricter 8-pixel localization check. Wrong starts, missing predictions and identity failures count against forecasts. An unlabeled frame is unknown. A forecast can be scored only when the same identity has labels at both timestamps. Offsets use the nearest frame, rounding ties forward. The live code has no access to future frames or labels.

| Cohort | Protocol |
|---|---|
| Football | [SoccerNet](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023). All 39 sequences from games 6 and 9, frames 325 through 424. No selection using labels or detector success. Separate game 4 for training and development. The second detector also uses amateur training stills. |
| Cricket video | [15 complete deliveries](results/cricket_hd/selection.json). External machine coordinates measure agreement only. Six files were used in older explorations. Score at nearest recorded time using variable timestamps. |
| Cricket images | [Roboflow by cricket-rodct](https://universe.roboflow.com/cricket-rodct/cricket-oqrza/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Map 416-square annotations to 720p, split at every frame-number gap. [Source details](results/cricket_hd/README.md). |
| Tennis and basketball | [TrackNet tennis](https://huggingface.co/datasets/alekcode/tracknet) and [TrackNet basketball](https://huggingface.co/datasets/scoutaitpf/TrackNetBasketball). New segments from previously sampled games. Collapse duplicate overlapping frames. [Use BGR input](results/livehd/tensor-policy.json) to match OpenCV after checking training colors. Preserve raw RGB bytes. These are 512 × 288 inputs, with no verified timebase. |
| Badminton | [Badminton360](https://huggingface.co/datasets/aissur320/Badminton360-Shuttlecock). No badminton training. One panoramic video at three fixed positions. Report time in frame offsets. |

### Results to date

On the same 3,766 labeled football positions, the previous detector found 1,216 and the HD ensemble found 2,357. Game 6 scored 1,084/1,883, game 9 scored 1,273/1,883. Across games 1,407 were wrong locations and 2 were missing. There were 134 outputs without labels. These results cannot be generalized to a league or compared directly to a different sample. The 85% goal remains unmet.

| Football endpoint | Eligible | Straight line | Physics | Real only | + FastPAN2 | + PAN 2 examples | + Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120 ms | 3,626 | 2,050 | 2,050 | 2,039 | 2,040 | 2,045 | 2,042 |
| 240 ms | 3,501 | 1,750 | 1,721 | 1,764 | 1,762 | 1,767 | 1,765 |
| 520 ms | 3,238 | 930 | 838 | 1,037 | 1,048 | 1,045 | 1,050 |
| 1 s | 2,795 | 413 | 385 | 520 | 483 | 514 | 474 |
| 2 s | 1,866 | 172 | 162 | 198 | 193 | 198 | 188 |

At 520 ms adding both sources gained 13 hits overall against real-only training. It lost 16 hits on game 6 and gained 29 on game 9. Temporal overlap makes adjacent errors correlated. Two matches cannot establish a consistent effect. [Raw football results](results/livehd/run-football/report.json).

[Cricket annotations](results/livehd/run-indexed/report.json) give 286/842 correct positions. The combined predictor hit 112/385 at three frames, 15/208 at 15 frames and 0/31 at 60 frames. Among 775 unlabeled frames it issued 747 positions. The 15-video [agreement check](results/livehd/run-cricket/report.json) gives 127/1,500. This figure is unsuitable as a ground-truth hit rate.

[Player tracking](results/livehd/people/report.json) uses one-to-one bounding-box assignments at 50% intersection over union on the same football images. All players and goalkeepers count. Referees do not count as players. Unmatched person boxes reduce precision. Consecutive identity changes are counted only when both detections matched. At 520 ms 24,040 of 47,679 eligible centers were within 32 pixels, compared with 24,134 for constant velocity.

## Runtime and limits

[Development replay timings](results/livehd/browser.json) include decode, local HTTP, browser decode and canvas drawing. Frame rate is throughput. Wall-clock delay starts at decode and ends at canvas draw. [Camera checks](results/livehd/camera.json) use a temporary 30 Hz Y4M capture device with prerecorded footage for 5.2 seconds per sport. Run `.runtime/bin/python livehd_camera_check.py` against the local server. The browser reads frames and overlaps JPEG encoding with inference. Skips are estimated from frame timestamps. Sensor latency and buffering before the browser reads a frame are outside the measurement. This is a short browser test, not validation of a physical camera under sustained load.

[Motion training](results/motionhd/README.md) uses real trajectories, cached FastPAN2 samples and published PAN 2 motion. The live path does not run diffusion. The main forecast is a lightweight regression. Curved flight, spin, bounce and possible contacts are hypothetical branches in screen coordinates. Scale comes from visible player height. Broadcast crops do not reveal full pitch dimensions, exact depth or true spin.

[Full PAN 2 status](panhd.md) and [independent refit plan](panhd_refit.md) remain separate. An INT8 checkpoint download or hardware test is insufficient to claim new PAN 2 generation. Both simulation sources require a fresh evaluation before claiming improved transfer.

## Cricket specialist

The [optional cricket detector](http://127.0.0.1:7841/live?sport=cricket&model=adaptive) uses image content to route frames. The choice of video name has no effect on detection. Training on a separate [cricket dataset v4 by cricket-ball-tracking-dataset](https://universe.roboflow.com/cricket-ball-tracking-dataset/cricket-dataset-z2wkt/dataset/4), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), used 1,636 training stills and 44 development frames. [Protocol](results/cricketnext/README.md).

The [paired still-image evaluation](results/cricketnext/scores.json) covered 286 frames from five unseen source groups. Original automatic detection scored 98/286 and the new automatic variant scored 108/286. With a manual cricket hint the diagnostic was 111/286. The automatic version found 8/13, 14/18, 6/19, 0/17 and 80/219 by source. The comparison does not measure match duration or prove sequence-level performance.

The [accelerator check](results/livehd/accelerator.json) replayed these same 286 images through Apple's Core ML execution provider. It preserved all 108 hits. The largest change between emitted coordinates was 0.28 pixels. Rechecks are useful for regression testing and are not new evidence of generalization.

## HD football option

Select [HD football](http://127.0.0.1:7841/live?sport=football&model=broadcast) to run the [SoccerNet V3 detector](results/ballnext/PROTOCOL.md) on automatically recognized pitch frames. Six separate fixtures yielded 94/137 hits against 48/137 for the previous detector on stills. Anonymous match identifiers prevent ruling out all overlap with other SoccerNet collections.

Run `.runtime/bin/python broadcast_check.py` for the [continuous repeat check](results/livehd/broadcast/report.json). With the same live predictor, the detector improved from 2,357 to 2,880 hits in 3,766 labeled frames. The new version returned 883 wrong locations and 3 misses plus 134 unverified predictions. At 520 ms, the combined student gained 159 hits on 3,238 eligible starts, from 1,050 to 1,209. At two seconds both achieved 188/1,866. These repeat measurements cannot establish generalization. The original benchmark and default detector remain unchanged.

## Lock, reveal and change the play

Open [the four-sport experiment](http://127.0.0.1:7841/live?sport=football&model=court&pause=1). Choose the horizon before playback. Start a local example or upload a recording. The same model can stay selected while switching sports. The automatic pause uses a predicted closing gap between player feet and the ball, so it can stop on a false contact or never trigger. **Lock next forecast** works without a click on any player or ball. Camera mode streams continuously and does not offer a replay.

The server pauses the decode loop at the forecast frame. A saved JSON receipt contains all six predicted locations and the target frame. SHA-256 of the exact UTF-8 payload in the receipt verifies integrity locally. Click **Reveal recording**. The lime point remains fixed, the orange point is the original linear estimate, and cyan indicates the later detection. Missing detections and a clip that ends too soon leave an unresolved result. These distances measure disagreement with another observation. They are unsuitable for a ground-truth score. The benchmark reports use separate labels. A stopped or abandoned pause expires after three minutes.

**Change the play** opens an anonymous diagram from the locked frame. Select one player and shift their initial position, or rotate the pass. The change takes effect locally until **Generate with FastPAN2**. This button submits the diagram and movement instructions to Reactor, uses credits and can return an unscored five-second video. The uploaded recording and player images stay local. The server rejects concurrent jobs and retains up to five results in memory. The request path has mocked tests. The dynamic paid result remains unverified.

[Camera measurements](results/livehd/sustained) use a 30 Hz, file-backed Chrome stream over 30 seconds per run. The HD football stream delivered 900 frames with one estimated skip and 44.3 ms p95 delay. The accelerated cricket run delivered 901 frames with zero estimated skips and 28.8 ms p95. A dashboard refresh during a server update interrupted the first basketball test. The rerun delivered 700 frames with 203 estimated skips under load. [Cricket accelerator comparison](results/livehd/motion-accel.json) retained the CPU hit counts but one position changed by 288.6 pixels.

## New detector comparisons

[Joint detector](results/ballfinal/PROTOCOL.md) combines box evidence and a motion heatmap. Against HD football on a different six-game sample it improved 124/162 to 132/162. The live [all-sport stack](live_unified.py) also uses the [motion update](results/motionfinal/README.md) and cricket specialist. Repeat runs are recorded under [unified](results/livehd/unified). The 1,200-frame [GSR comparison](results/gsr/selection.json) has a separate scoring path. Run `.runtime/bin/python gsr_score.py` after the reviewed PAN 2 refit. The scorer checks the saved predictions for all three detectors and commits the refit before retrieving ball and player labels.

The additional court version uses a four-way scene classifier and a small tennis network trained with synthetic motion augmentation and 60 source frames from five TrackNet training games. Selection used 24 frames from two other training games. [Repeat tennis comparison](results/court/initial/tennis/report.json) uses all 578 previously evaluated frames. [Separate 2026 comparison](results/court/initial/tennisfresh) uses the original four-game window selection. Its extra model was locked before the primary labels became available. All scripted model scores include wrong positions and missing measurements.

## Automatic selection

[Open football with automatic detection](http://127.0.0.1:7841/live?sport=football&model=multi&pause=1). The [frozen model](results/livehd/multi/freeze.json) classifies frames at cuts and every 15 frames. One of four detectors runs on each frame. The model never receives the sample name. Its scene confidence measures the choice of sport only. The four-way classifier cannot recognize an unknown sport as a fifth category.

Run `.runtime/bin/python multisport_audit.py monitor` to process the predefined cohorts and verify the locks. Predictions are recorded before scoring each cohort. The earlier 2026 tennis and LaSOT clips are repeat tests here. The first untrained-sport check uses [300 frames of one badminton video](results/livehd/run-badminton/report.json). The original detector located the shuttle within 32 px on 21 of 282 labeled frames and missed the target on 261. All 14 high-score positions were wrong. At the nominal half-second horizon the combined forecast hit 4/237, compared with 2/237 for basic physics. One video cannot establish transfer across matches.
