# Image detector API for the Grad-CAM module

Owner of the detector: Emine Eda Çelik · For: Ceyda Daşdemir (image XAI)

## Files

| File | What it does |
|---|---|
| `detector_api.py` | Loads the Xception detector, runs the full image pipeline, gives the Grad-CAM target layer |
| `face_preprocessing.py` | MTCNN face detection, 15 % margin, 256 × 256 crop, normalization to [−1, 1] (same as training) |
| `xception_initialized.pth` | Model with ImageNet weights, same architecture. Use it **now** to build and test the integration |
| `xception_best.pth` | Trained model. Comes after training; only the file name changes in your code |

## Setup in Colab

```python
!pip -q install facenet-pytorch grad-cam

from pathlib import Path
REPO = Path("/content/DeepfakeBench")
COMMIT = "f188b1c105465e2e5377eb536a95022ae0e4522d"   # same commit as training
if not REPO.exists():
    !git init -q {REPO}
    !git -C {REPO} remote add origin https://github.com/SCLBD/DeepfakeBench.git
    !git -C {REPO} fetch -q --depth 1 origin {COMMIT}
    !git -C {REPO} checkout -q FETCH_HEAD

import sys; sys.path.insert(0, "/content/drive/MyDrive/<folder with the .py files>")
```

## Prediction + Grad-CAM

```python
import numpy as np
from PIL import Image
import detector_api as api
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

det = api.load_detector(REPO, "xception_initialized.pth")   # later: "xception_best.pth"
r = api.predict_image(det, Image.open("test.jpg"))
if r is None:
    print("No reliable face found")                         # FR13
else:
    print(r["label"], round(r["p_fake"], 3))   # REAL / FAKE / INCONCLUSIVE
    cam = GradCAM(model=det, target_layers=[api.gradcam_target_layer(det)])
    heat = cam(input_tensor=r["tensor"].to(det.device),
               targets=[ClassifierOutputTarget(api.FAKE_CLASS)])[0]       # 256 x 256, values 0–1
    rgb = np.asarray(r["face"].resize((256, 256)), dtype=np.float32) / 255
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
```

## Also available

- `api.decide(p_fake)` -> "REAL", "FAKE" or "INCONCLUSIVE" (P(fake) in [0.40, 0.60) is inconclusive).
- `api.predict_video(det, "clip.mp4")` -> video score (mean of 32 sampled frames with face tracking),
  plus `frame_p_fake` per used frame and the face boxes.

## Details you need

- **Input:** 1 × 3 × 256 × 256, RGB, normalized with mean = std = 0.5, i.e. values in [−1, 1].
- **Output:** 2 logits; class 0 = Real, class 1 = Fake. `p_fake` = softmax of class 1.
- **Target layer:** `det.backbone.bn4`, the last 2048-channel feature map (8 × 8). `det.backbone.block12` is an alternative with the same 8 × 8 size.
- **Why a wrapper:** DeepfakeBench `Xception.forward()` returns `(logits, features)`. Grad-CAM needs logits only, so `load_detector` returns a wrapper whose `forward()` gives logits.
- **Heatmaps with `xception_initialized.pth` mean nothing yet.** The classifier is not trained. Use it only to check that the code runs; judge explanations with `xception_best.pth`.
- **Dataset:** use the test split crops (`metadata.csv`, `split == "test"`) for explanation examples, so the images were not seen in training. Keep FF++ images private (dataset licence).
