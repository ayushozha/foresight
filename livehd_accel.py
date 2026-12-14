"""Run the same cricket network on Apple's accelerator when available."""

from functools import lru_cache

import onnxruntime as ort

from cricketnext import ROOT
from livehd_next import AdaptiveStream


@lru_cache(maxsize=2)
def accelerated_cricket(root=ROOT):
    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(root / "model.onnx"),
        opts,
        providers=[
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "NeuralNetwork",
                    "MLComputeUnits": "CPUAndNeuralEngine",
                },
            ),
            "CPUExecutionProvider",
        ],
    )


class LiveAdaptive(AdaptiveStream):
    def __init__(self, fps):
        super().__init__(fps)
        model = accelerated_cricket()
        if model is not None:
            self.cricket.model = model
