"""
Stand-in for the trained detector, used by the demo mode and the tests.

It has the same interface as detector_api.XceptionDetector (2 logits, backbone.bn4 for Grad-CAM),
but its score only follows the brightness of the crop. It says NOTHING about deepfakes.
"""
import torch
import torch.nn as nn


class DemoDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.backbone = nn.Module()
        self.backbone.bn4 = nn.Conv2d(3, 1, kernel_size=32, stride=32)   # 256x256 -> 8x8 map
        nn.init.constant_(self.backbone.bn4.weight, 1 / (3 * 32 * 32))
        nn.init.zeros_(self.backbone.bn4.bias)
        self.eval()

    def forward(self, x):
        m = 3 * self.backbone.bn4(x).mean(dim=(1, 2, 3))
        return torch.stack([-m, m], dim=1)
