"""Export torchvision's frozen ImageNet MobileNet v3 small for CPU inference."""

import hashlib
from pathlib import Path

import torch
from torchvision.models import mobilenet_v3_small

from scenefinal_data import ROOT

WEIGHTS = Path("results/ballnext/mobilenet_v3_small-047dcff4.pth")

if __name__ == "__main__":
    if not hashlib.sha256(WEIGHTS.read_bytes()).hexdigest().startswith("047dcff4"):
        raise ValueError("Unexpected pretrained weights")
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.classifier = torch.nn.Identity()
    model.eval()
    torch.set_num_threads(2)
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 224, 224),
        str(ROOT / "backbone.onnx"),
        input_names=["frame"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
