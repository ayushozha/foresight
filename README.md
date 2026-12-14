# Foresight

What if the pass had gone wide? Foresight lets coaches freeze a match, lock a forecast and compare it with what actually happened. In Second Chance, move a player or change the direction of the pass. FastPAN2 animates that alternative from a tactical diagram.

Built for IFM PAN 2 World Model Build Day.

## Run a forecast

Use Python 3.12. This example runs the included lightweight model on four illustrative screen positions. No API key, video or model download is needed.

```sh
python3 -m venv .runtime
source .runtime/bin/activate
python -m pip install numpy
python - <<'PY'
from motionimpact import Predictor
p = Predictor(fps=25)
for x in (400, 409, 419, 430):
    call = p.update((x, 340))
for ms, point in zip((100, 250, 500, 1000, 2000), call["variants"]["both"]):
    print(ms, "ms", [round(v, 1) for v in point])
PY
```

For the core regression tests, install the runtime dependencies with `python -m pip install -r requirements.txt` and run `python -m pytest -q test_transfer.py test_studio_realtime.py`.

## What runs during playback

- [Match Studio](livehd.html) draws the tracks, forecasts and telemetry. [The streaming engine](studio_realtime.py) revises the forecast as observations arrive.
- [The predictor](motionimpact.py) runs locally. Its offline training used real tracks, FastPAN2 simulations and published PAN 2 examples. The comparison switches between training inputs. It does not run the full PAN 2 model on every frame.
- [Second Chance](live_branch.py) uses [Reactor](reactor.py) for a separate FastPAN2 generation. A generated alternative cannot be scored against a play that never happened. Generation requires an exported REACTOR_API_KEY, sends the prompt and image to Reactor and can incur charges.

## Evidence

[Football](results/ballleague/README.md) · [Basketball](results/basketflow/video/README.md) · [Tennis](courthd_replay.md) · [Cricket](results/cricketfinal/README.md) · [Forecast evaluation](motionimpact.md) · [Camera timing logs](results/livehd/sustained)

A detection hit means the estimate is within 32 pixels at 720p for the HD tests. Misses count. Frame rate and prediction accuracy measure different things. Performance varies with the camera and sport.

This source release includes predictor weights and selected evaluation records. The [local workspace guide](WORKSPACE.md) describes the development machine. Full video playback, retraining and live detection also require local datasets, detector exports, platform-specific tools and cached media. These large assets, source broadcasts and credentials are excluded.
