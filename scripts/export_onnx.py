# exports the models to onnx so the web app can run them in the browser
import json
import os
import sys

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pengpt.classifier import CLASSIFIER, load_classifier
from pengpt.model import load
from pengpt.train import CKPT

OUT = os.path.join(os.path.dirname(__file__), "..", "web", "public", "models")


class Start(nn.Module):
    # first lstm state for each category

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, cls):
        e = self.m.embed(cls)
        hc = torch.tanh(self.m.init_state(e)).view(e.size(0), 2, self.m.layers, -1)
        return hc[:, 0].transpose(0, 1), hc[:, 1].transpose(0, 1)


class Step(nn.Module):
    # one pen step, with the lstm cell written out by hand

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = [(getattr(m.lstm, f"weight_ih_l{k}"), getattr(m.lstm, f"weight_hh_l{k}"),
                   getattr(m.lstm, f"bias_ih_l{k}") + getattr(m.lstm, f"bias_hh_l{k}"))
                  for k in range(m.layers)]
        for k, (wi, wh, b) in enumerate(self.w):
            self.register_buffer(f"wi{k}", wi.detach().t().contiguous())
            self.register_buffer(f"wh{k}", wh.detach().t().contiguous())
            self.register_buffer(f"b{k}", b.detach())

    def forward(self, x, cls, h, c):
        inp = torch.cat([x, self.m.embed(cls)], -1)
        hs, cs = [], []
        for k in range(self.m.layers):
            g = inp @ getattr(self, f"wi{k}") + h[k] @ getattr(self, f"wh{k}") + getattr(self, f"b{k}")
            i, f, gg, o = g.chunk(4, -1)
            ck = torch.sigmoid(f) * c[k] + torch.sigmoid(i) * torch.tanh(gg)
            hk = torch.sigmoid(o) * torch.tanh(ck)
            hs.append(hk)
            cs.append(ck)
            inp = hk
        return self.m.head(inp), torch.stack(hs), torch.stack(cs)


class Classify(nn.Module):

    def __init__(self, clf):
        super().__init__()
        self.clf = clf

    def forward(self, img):
        return torch.softmax(self.clf(img), -1)


def export(module, args, path, inputs, outputs, dynamic, int8=False):
    tmp = path + ".tmp"
    torch.onnx.export(module, args, tmp, input_names=inputs, output_names=outputs,
                      dynamic_axes=dynamic, opset_version=17, dynamo=False)
    if int8:
        # int8 weights make the file 4x smaller and the drawings look the same
        quantize_dynamic(tmp, path, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
        os.remove(tmp)
    else:
        os.replace(tmp, path)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def main():
    os.makedirs(OUT, exist_ok=True)
    model, ckpt = load(CKPT)
    model = model.float().eval()
    L, H = model.layers, model.config["hidden"]
    B = 3
    cls = torch.zeros(B, dtype=torch.long)
    with torch.no_grad():
        export(Start(model), (cls,), f"{OUT}/start.onnx", ["cls"], ["h", "c"],
               {"cls": {0: "b"}, "h": {1: "b"}, "c": {1: "b"}}, int8=True)
        h, c = torch.zeros(L, B, H), torch.zeros(L, B, H)
        export(Step(model), (torch.zeros(B, 5), cls, h, c), f"{OUT}/step.onnx",
               ["x", "cls", "h", "c"], ["y", "h_out", "c_out"],
               {"x": {0: "b"}, "cls": {0: "b"}, "h": {1: "b"}, "c": {1: "b"},
                "y": {0: "b"}, "h_out": {1: "b"}, "c_out": {1: "b"}}, int8=True)
        clf, cck = load_classifier(CLASSIFIER)
        export(Classify(clf.eval()), (torch.zeros(B, 1, 64, 64),), f"{OUT}/classifier.onnx",
               ["img"], ["probs"], {"img": {0: "b"}, "probs": {0: "b"}})
    meta = {"categories": ckpt["categories"], "scale": ckpt["scale"], "max_len": ckpt["max_len"],
            "n_mix": model.n_mix, "layers": L, "hidden": H,
            "classifier_categories": cck["categories"]}
    with open(f"{OUT}/meta.json", "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    main()
