"""Static 16:9 single-class YOLO export for direct ONNX Runtime inference."""

import sys
from pathlib import Path

from ballfinal_data import ROOT
from ballfinal_yolo import setup

if __name__ == "__main__":
    run = sys.argv[1]
    model = setup()(str(ROOT / "runs" / run / "weights" / "best.pt"))
    print(model.names)
    assert model.names == {0: "ball"}
    out = model.export(
        format="onnx",
        imgsz=(576, 1024),
        dynamic=False,
        simplify=False,
        batch=1,
        device="cpu",
        opset=17,
    )
    print(Path(out).resolve())
