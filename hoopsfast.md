# Accelerated basketball detector

Use `from hoopsfast import AcceleratedBasketballDetector` in place of the original detector constructor. The update and reset interface is unchanged. Warm the detector before starting playback. The [recorded run](results/hoopsfast/timing.json) took 2.60 s to initialize both CoreML sessions and process a first image. Models and session caches are shared across instances. The point, velocity and optical flow history are local to each instance.

The implementation follows [ONNX Runtime CoreML options](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) and the local cricket accelerator. The 640 × 640 two-scale basketball model and 512 × 288 sports ball model use the same weights as the CPU path. The original ranker, threshold and optical flow fallback are unchanged. Binding width, height and batch removes most dynamic-shape operations. The general model uses its original CPU path if the padded input would have a different shape. Both models use their original CPU paths when the CoreML provider is unavailable. CoreML can change numerical precision.

| Detector input | CPU FPS | CoreML FPS | CoreML median | CoreML p95 | Correct, unique frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 288 | 14.18 | 89.97 | 10.99 ms | 14.13 ms | 10/12 on both |
| Same images resized to 1920 × 1080 | 14.97 | 79.97 | 11.72 ms | 17.51 ms | 10/12 on both |

These are detector-only timings on train-basket-5-1, the original development shard. All 12 frames were processed in order on four alternating passes per resolution and backend. Repeats measure timing, and provide no extra accuracy evidence. Both missed the same two labels on the first pass. Maximum disagreement on ball centers was 0.171 native pixels and 0.647 resized pixels. All warm accelerated calls finished inside 33.33 ms. Native HD, other games, decoding, sport routing, motion models and rendering were outside the benchmark. Local load affects these timings.

Run `.runtime/bin/python -m pytest -q hoopsfast_test.py` to verify fallback, reset and decoder equivalence. Run `.runtime/bin/python hoopsfast_bench.py` to replace the local timing report.
