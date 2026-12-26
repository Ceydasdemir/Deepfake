"""
face_preprocessing.py  (v2)

Shared face detection and preprocessing module.
- Images and video frames use the SAME crop / resize rule.
- Backward compatible with v1: preprocess_face(image) still returns (face, tensor).

New in v2:
- expand_box / crop_face: crop logic lives in one place
- preprocess_face(..., return_box=True): also returns localization info (bounding box)
- detect_faces_batch: batched MTCNN detection for video frames
- select_tracked_face: follows the same face across frames using IoU (FR8)
"""

import numpy as np
import torch
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN
from torchvision import transforms

# ---------------------------------------------------------------------------
# Fixed settings (must be IDENTICAL for training and inference)
# ---------------------------------------------------------------------------
IMAGE_SIZE = 256        # DeepfakeBench Xception resolution
MARGIN = 0.15           # 15% margin per side -> ~1.3x box in total
THRESHOLD = 0.90        # MTCNN confidence threshold
PAD_COLOR = (0, 0, 0)   # Black padding, aspect ratio preserved

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

mtcnn = MTCNN(keep_all=True, device=device)

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


# ---------------------------------------------------------------------------
# Crop helpers
# ---------------------------------------------------------------------------
def expand_box(box, width, height, margin=MARGIN):
    """Expands an MTCNN box by the margin and clips it to the image.
    Returns None for an invalid box."""
    x1, y1, x2, y2 = [float(v) for v in box]
    dx = (x2 - x1) * margin
    dy = (y2 - y1) * margin

    x1 = max(0, int(x1 - dx))
    y1 = max(0, int(y1 - dy))
    x2 = min(width, int(x2 + dx))
    y2 = min(height, int(y2 + dy))

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_face(image, box, image_size=IMAGE_SIZE, margin=MARGIN):
    """Expands and crops the box, then pads it to image_size keeping the aspect ratio.
    Returns (face_pil, expanded_box) or None."""
    expanded = expand_box(box, image.width, image.height, margin)
    if expanded is None:
        return None

    face = image.crop(expanded)
    face = ImageOps.pad(
        face,
        (image_size, image_size),
        method=Image.Resampling.BILINEAR,
        color=PAD_COLOR,
    )
    return face, expanded


# ---------------------------------------------------------------------------
# Single image processing — same behaviour as v1
# ---------------------------------------------------------------------------
def preprocess_face(image, image_size=IMAGE_SIZE, threshold=THRESHOLD,
                    return_box=False):
    """Finds the most confident face, crops it and converts it to a normalized tensor.

    Returns:
        return_box=False -> (face_pil, tensor)            [v1 compatible]
        return_box=True  -> (face_pil, tensor, info)
            info contains the crop box, confidence, face count and five landmarks.
        No face / confidence below threshold -> None
    """
    image = image.convert("RGB")

    boxes, probs, landmarks = mtcnn.detect(image, landmarks=True)
    if boxes is None:
        return None

    best_idx = int(np.argmax(probs))
    if probs[best_idx] < threshold:
        return None

    out = crop_face(image, boxes[best_idx], image_size)
    if out is None:
        return None
    face, expanded = out

    tensor = preprocess(face)

    if return_box:
        info = {
            "box": expanded,
            "landmarks": landmarks[best_idx] if landmarks is not None else None,
            "prob": float(probs[best_idx]),
            "num_faces": int(sum(p >= threshold for p in probs)),
        }
        return face, tensor, info
    return face, tensor


# ---------------------------------------------------------------------------
# Batched detection + face tracking for video frames
# ---------------------------------------------------------------------------
def detect_faces_batch(frames, batch_size=16):
    """Batched MTCNN detection on PIL frames of equal size.
    Returns (boxes, probs) per frame; (None, None) when no face is found."""
    all_boxes, all_probs = [], []
    for i in range(0, len(frames), batch_size):
        chunk = frames[i:i + batch_size]
        boxes, probs = mtcnn.detect(chunk)
        for b, p in zip(boxes, probs):
            if b is None:
                all_boxes.append(None)
                all_probs.append(None)
            else:
                all_boxes.append(np.asarray(b))
                all_probs.append(np.asarray(p))
    return all_boxes, all_probs


def box_iou(a, b):
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def select_tracked_face(boxes, probs, prev_box=None, threshold=THRESHOLD,
                        min_iou=0.3):
    """Selects the face to follow in one frame.

    - First frame (no prev_box): the most confident face.
    - Later frames: the face with the highest IoU to the previous box (same person).
    - If IoU < min_iou (face lost / scene cut): the most confident face.
    Returns (box, prob) or (None, None).
    """
    if boxes is None:
        return None, None

    keep = [i for i, p in enumerate(probs) if p is not None and p >= threshold]
    if not keep:
        return None, None

    if prev_box is not None:
        ious = [box_iou(boxes[i], prev_box) for i in keep]
        j = int(np.argmax(ious))
        if ious[j] >= min_iou:
            i = keep[j]
            return boxes[i], float(probs[i])

    i = max(keep, key=lambda k: probs[k])
    return boxes[i], float(probs[i])
