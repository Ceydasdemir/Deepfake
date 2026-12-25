"""Offline checks without FF++ data, trained weights or Drive."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from masking import layer_maps, masks_for, passed, perturb
from pairs import pixel_auc
from sbi import iou, score, self_blend


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block2 = torch.nn.AvgPool2d(8)
        self.block11 = torch.nn.AvgPool2d(2)
        self.block12 = torch.nn.AvgPool2d(2)
        self.last_linear = torch.nn.Linear(3, 2)
        torch.nn.init.ones_(self.last_linear.weight)

    def features(self, x):
        return self.block12(self.block11(self.block2(x)))

    def forward(self, x):
        return self.last_linear(self.features(x).relu().mean((2, 3)))


class Metrics(unittest.TestCase):
    def test_masks(self):
        row = SimpleNamespace(x1=0, y1=0, x2=128, y2=256)
        heat = np.arange(256 * 256).reshape(256, 256)
        masks = masks_for(heat, row, np.random.default_rng(4))
        self.assertEqual(masks.shape, (11, 256, 256))
        self.assertTrue((masks.sum((1, 2)) == round(0.2 * 128 * 256)).all())
        self.assertFalse(masks[:, :, :64].any() or masks[:, :, 192:].any())
        self.assertTrue(passed(0.9, np.array([0.4, 0.6, 0.8])))
        self.assertFalse(passed(0.9, np.array([0.5, 0.5, 0.5])))
        self.assertFalse(passed(0.3, np.array([0.4, 0.6, 0.8])))

    def test_scores(self):
        mask = np.eye(5, dtype=bool)
        self.assertEqual(iou(mask, mask), 1)
        self.assertEqual(iou(~mask, mask), 0)
        heat = mask.astype(float)
        self.assertEqual(score(heat, heat * 0.25, 1)[0]["iou"], 1)
        self.assertEqual(score(heat * 0, heat, 1)[0]["iou"], 0)
        self.assertEqual(pixel_auc(heat, mask, np.ones_like(mask)), 1)
        self.assertEqual(pixel_auc(heat * 0, mask, np.ones_like(mask)), 0.5)

    def test_blend(self):
        points = [(30, 30), (155, 30), (120, 190), (60, 205)]
        img = np.random.default_rng(9).integers(0, 256, (220, 180, 3), dtype=np.uint8)
        a, b = [self_blend(img, points, np.random.default_rng(42)) for _ in range(2)]
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        self.assertTrue(0 < a[1].max() <= 1 and a[1].min() == 0)

    def test_cam(self):
        net = TinyNet().eval()
        det = SimpleNamespace(backbone=net, device="cpu")

        class Wrapper:
            backbone = net
            device = det.device

            def __call__(self, x):
                return net(x)

        x = torch.linspace(0, 1, 256 * 256).reshape(1, 1, 256, 256).expand(1, 3, -1, -1)
        maps, _ = layer_maps(Wrapper(), x, 1)
        self.assertEqual(len(maps), 10)
        np.testing.assert_allclose(
            maps["bn4_relu", "Grad-CAM"], maps["bn4_relu", "HiResCAM"], atol=1e-5
        )
        self.assertFalse(net.block11._forward_hooks)
        p, _ = perturb(
            Wrapper(), x[0], np.zeros((2, 256, 256), bool), "grey", 7, None, 1
        )
        self.assertEqual(len(p), 2)


if __name__ == "__main__":
    unittest.main()
