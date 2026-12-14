"""Replace equivalent unsupported ONNX ops for fewer CoreML CPU boundaries."""

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from ballnext_data import ROOT


def pack(name):
    original = ROOT / (name + ".onnx")
    target = ROOT / (name + "_packed.onnx")
    model = onnx.load(original)
    nodes = []
    pre = np.zeros((3, 5, 1, 1), np.float32)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    pre[np.arange(3), [2, 1, 0], 0, 0] = 0.5 / std
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(pre, "normalize_w"),
            numpy_helper.from_array((0.5 - mean) / std, "normalize_b"),
        ]
    )
    assert [n.op_type for n in model.graph.node[:16]] == ["Constant"] * 4 + [
        "Slice"
    ] + ["Constant"] * 4 + ["Slice", "Constant", "Add", "Constant", "Mul", "Sub", "Div"]
    nodes.append(
        helper.make_node(
            "Conv",
            ["clip", "normalize_w", "normalize_b"],
            list(model.graph.node[15].output),
            kernel_shape=[1, 1],
        )
    )
    for n in model.graph.node[16:]:
        if n.op_type == "HardSwish":
            gate = n.output[0] + "_gate"
            nodes.extend(
                [
                    helper.make_node(
                        "HardSigmoid", list(n.input), [gate], alpha=1 / 6, beta=0.5
                    ),
                    helper.make_node("Mul", [n.input[0], gate], list(n.output)),
                ]
            )
        else:
            nodes.append(n)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {p for n in nodes for p in n.input}
    for v in list(model.graph.initializer):
        if v.name not in used:
            model.graph.initializer.remove(v)
    onnx.checker.check_model(model)
    onnx.save(model, target)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    pair = (
        np.random.default_rng(71)
        .uniform(-1, 1, size=(1, 5, 540, 960))
        .astype(np.float32)
    )
    preds = [
        ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(
            None, {"clip": pair}
        )[0]
        for path in [original, target]
    ]
    gap = np.max(np.abs(preds[0] - preds[1]))
    print("max CPU logit gap", gap)
    assert gap < 0.001


if __name__ == "__main__":
    pack(sys.argv[1])
