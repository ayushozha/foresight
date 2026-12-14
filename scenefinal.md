# Four-sport visual routing

`scenefinal.predict(frame)` takes one BGR image and returns `label`, `probabilities`, `confidence`, and `uncertain`. `scenefinal.route(frame)` returns only the top label. Labels are `cricket`, `football`, `tennis` and `basket`. A top score under 0.65 or top-two gap under 0.25 flags uncertainty. Scores are relative class weights. Unknown sports can still receive a confident label. Use a scene cut or periodic check to limit CPU cost.

The model uses the existing [torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) ImageNet weights. It applies RGB normalization after resizing the whole image to 224 × 224. The frozen network outputs a 576-value vector. A logistic classifier fitted to unit-length vectors gives equal training weight to each sport, then each source within that sport. Augmentation varies crop, flip, hue and brightness.

Training used all 2,383 frames returned by `court_gate.records()` with dev false, plus 429 train photos from [Sports Image Classification](https://huggingface.co/datasets/HES-XPLAIN/SportsImageClassification/tree/2cdb92b3e2dcb5d1da1137a9ba32529c7db97937). Only tennis, basketball and cricket were extracted from its train and validation folders. Its football category was omitted because the label does not specify association football. Validation used all 48 local dev records, all 44 `cricketnext_data` dev images and 15 validation photos. No exact image hashes crossed train and validation. Unknown ImageNet or photo overlap cannot be ruled out. Video frames can be highly correlated.

The [dev report](results/scenefinal/report.json) records 87/92 local and 15/15 additional correct classifications. All five errors were cricket frames classified as tennis. The uncertainty flag caught three errors and flagged seven correct frames. This measures sport recognition only. Local CPU latency was 6.89 ms median, 16.85 ms p95 on a warmed backbone.

## Reproduce

These steps require the local train/dev caches and pretrained weights. The two export and fit commands replace the local model artifacts. To inspect a frozen run without rewriting it, run only the test command.

```sh
mkdir -p results/scenefinal
.runtime/bin/python scenefinal_data.py
.export/bin/python scenefinal_export.py
.runtime/bin/python scenefinal_train.py
.runtime/bin/python -m pytest -q scenefinal_test.py
```
