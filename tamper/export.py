"""Turn a trained model into a file that runs in a web browser.

    pip install onnx onnxscript onnxruntime
    python -m tamper.export --model runs/v2/best.pt --out web/tamper.onnx

Weights are stored in half precision to halve the download and widened to full
precision when the file is loaded, so the calculations stay in full precision.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from .predict import load_model


class Scores(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, page):
        return torch.sigmoid(self.net(page))


def shrink(model):
    casts = []
    for t in list(model.graph.initializer):
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 1000:
            half = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_half")
            model.graph.initializer.remove(t)
            model.graph.initializer.append(half)
            casts.append(helper.make_node("Cast", [half.name], [t.name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("runs/default/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("web/tamper.onnx"))
    a = ap.parse_args()
    net, ck = load_model(a.model, "cpu")
    net = Scores(net).eval()
    dim = torch.export.Dim
    sizes = {2: 32 * dim("rows", min=2, max=80), 3: 32 * dim("cols", min=2, max=80)}
    torch.onnx.export(net, (torch.rand(1, 3, 256, 320),), str(a.out), input_names=["page"], output_names=["score"],
                      dynamic_shapes={"page": sizes}, opset_version=18, external_data=False)
    onnx.save(shrink(onnx.load(str(a.out))), str(a.out))
    x = torch.rand(1, 3, 640, 480)
    with torch.inference_mode():
        gap = np.abs(ort.InferenceSession(str(a.out)).run(None, {"page": x.numpy()})[0] - net(x).numpy()).max()
    a.out.with_suffix(".json").write_text(json.dumps({"threshold": round(float(ck["threshold"]), 4)}) + "\n")
    print(f"saved {a.out} ({a.out.stat().st_size / 1e6:.0f} MB), largest difference from PyTorch {gap:.4f}")


if __name__ == "__main__":
    main()
