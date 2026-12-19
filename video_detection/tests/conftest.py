"""Test setup: puts both src folders on the path and replaces MTCNN with a stub, so the tests run
on CPU without face-model weights. Frames whose mean brightness is below 10 have "no face"."""
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "video_detection/src"), str(ROOT / "image_detection/src")]


class FakeMTCNN:
    def __init__(self, *a, **k):
        pass

    def _one(self, img):
        a = np.asarray(img)
        if a.mean() < 10:
            return None, None
        h, w = a.shape[:2]
        return np.array([[w * 0.25, h * 0.2, w * 0.75, h * 0.8]]), np.array([0.99])

    def detect(self, imgs):
        if isinstance(imgs, list):
            out = [self._one(i) for i in imgs]
            return [o[0] for o in out], [o[1] for o in out]
        return self._one(imgs)


fake = types.ModuleType("facenet_pytorch")
fake.MTCNN = FakeMTCNN
sys.modules["facenet_pytorch"] = fake
