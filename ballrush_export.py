"""Retarget the frozen appearance verifier to fewer simultaneous proposals."""

from pathlib import Path

import onnx

ROOT = Path("results/ballrush")


def export():
    model = onnx.load("results/ballscale/ranker.onnx")
    for n in (4, 8, 12):
        for v in (model.graph.input[0], model.graph.output[0]):
            v.type.tensor_type.shape.dim[0].dim_value = n
        onnx.checker.check_model(model)
        onnx.save(model, ROOT / f"verifier{n}.onnx")


if __name__ == "__main__":
    export()
