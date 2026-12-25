"""Offline contract test with real MTCNN and a small stand-in classifier."""
import torch
from torch import nn
from PIL import Image
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import detector_api as api
from image_xai import predict_image_xai, _render


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.block11 = nn.AdaptiveAvgPool2d((16, 16))
        self.last_linear = nn.Linear(3, 2)
        with torch.no_grad():
            self.last_linear.weight.fill_(0.25)

    def features(self, x):
        return self.block11(x).relu_()

    def classifier(self, x):
        return self.last_linear(x.mean((2, 3)))


def run(photo):
    torch.set_num_threads(2)
    det = api.XceptionDetector(Fixture()).eval()
    det.device = torch.device("cpu")
    assert predict_image_xai(det, Image.new("RGB",(512,512))) is None
    assert _render(np.zeros((16,16)),photo) is None
    for bias, label, names in [(-2,"REAL",{"REAL"}),(2,"FAKE",{"FAKE"}),
                               (0,"INCONCLUSIVE",{"REAL","FAKE"})]:
        with torch.inference_mode():
            det.backbone.last_linear.bias.copy_(torch.tensor([0.,bias]))
            out = predict_image_xai(det, photo)
        assert out and out["label"] == label and set(out["maps"]) == names
        for view in out["maps"].values():
            assert view["overlay"].size == (256,256)
            assert view["heatmap"].shape == (256,256)
            assert np.isfinite(view["heatmap"]).all()
        assert not det.backbone.block11._forward_hooks
        assert all(p.grad is None for p in det.parameters())
        print(label, out["box"], "passed")
    print("Adapter checks passed. No trained Xception weights used.")


if __name__ == "__main__":
    run(Image.open(sys.argv[1]).convert("RGB"))
