"""Retarget the fully convolutional diverse CNN for higher resolution inference."""

from pathlib import Path

import onnx

from ballhd import ROOT


def export():
    graph = onnx.load(ROOT / "diverse.onnx")
    for tensor, h, w in [
        (graph.graph.input[0], 720, 1280),
        (graph.graph.output[0], 180, 320),
    ]:
        shape = tensor.type.tensor_type.shape.dim
        shape[2].dim_value = h
        shape[3].dim_value = w
    onnx.checker.check_model(graph)
    onnx.save(graph, Path("results/ballpaths/diverse720.onnx"))


if __name__ == "__main__":
    export()
