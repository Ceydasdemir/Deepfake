"""
Inference API of the image deepfake detector (FR1 + FR9) for the XAI module.

Owner: Emine Eda Çelik. Used by: Grad-CAM / image XAI (Ceyda Daşdemir).

What it gives you:
    det = load_detector(DFB_REPO, "xception_best.pth")   # or xception_initialized.pth for now
    r = predict_image(det, Image.open("face.jpg"))
    r["tensor"]   -> 1x3x256x256 input tensor, normalized to [-1, 1] (same as training)
    r["face"]     -> 256x256 PIL face crop (use it as the RGB image under the heatmap)
    r["box"]      -> face box in the original image (x1, y1, x2, y2)
    r["p_fake"]   -> probability of class "Fake"
    r["label"]    -> "REAL", "FAKE" or "INCONCLUSIVE" (see decide())
    Returns None when no reliable face is found (FR13).

    v = predict_video(det, "clip.mp4")           # evenly sampled frames + face tracking
    v["p_fake"]        -> video score = mean of the frame scores
    v["frame_p_fake"]  -> one score per used frame (input for video XAI / suspicious frames)

Grad-CAM:
    target_layers = [gradcam_target_layer(det)]      # Xception bn4, last 2048-channel map (8x8)
    target class  = FAKE_CLASS (1)

Notes:
    - The DeepfakeBench Xception forward() returns (logits, features). Grad-CAM libraries
      need a model that returns logits only, so use the wrapper returned by load_detector.
    - The model architecture is fixed. Today you can work with xception_initialized.pth;
      when training is finished, only the checkpoint file changes to xception_best.pth.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import face_preprocessing as fp

CLASS_NAMES = {0: "Real", 1: "Fake"}
FAKE_CLASS = 1
THRESHOLD = 0.5
INCONCLUSIVE = (0.40, 0.60)   # P(fake) in [0.40, 0.60) -> INCONCLUSIVE (interim presentation)


def decide(p_fake, band=INCONCLUSIVE):
    """REAL / FAKE / INCONCLUSIVE decision from the fake probability."""
    lo, hi = band
    if p_fake >= hi:
        return "FAKE"
    if p_fake < lo:
        return "REAL"
    return "INCONCLUSIVE"


class XceptionDetector(nn.Module):
    """DeepfakeBench Xception whose forward() returns logits only."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return self.backbone.classifier(self.backbone.features(x))


def _xception_class(repo_path):
    repo_path = Path(repo_path)
    sys.path.insert(0, str(repo_path / "training"))
    spec = importlib.util.spec_from_file_location(
        "deepfakebench_xception", repo_path / "training/networks/xception.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Xception


def load_detector(repo_path, checkpoint, device=None):
    """Builds the Xception, loads a checkpoint saved by notebook 02 or 04, sets eval mode."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # our own checkpoint files; they also contain the training history (plain Python objects)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    backbone = _xception_class(repo_path)(ckpt["backbone_config"])
    backbone.load_state_dict(ckpt["model_state_dict"])
    det = XceptionDetector(backbone).to(device).eval()
    det.device = device
    return det


def gradcam_target_layer(det):
    """Last convolutional feature map of Xception (2048 x 8 x 8 for a 256 x 256 input)."""
    return det.backbone.bn4


@torch.no_grad()
def predict_tensor(det, tensor):
    """tensor: 3x256x256 or Nx3x256x256 normalized input -> P(fake) as a float or a list."""
    x = tensor.unsqueeze(0) if tensor.dim() == 3 else tensor
    probs = torch.softmax(det(x.to(det.device)), dim=1)[:, FAKE_CLASS].cpu()
    return probs.item() if probs.numel() == 1 else probs.tolist()


def predict_image(det, image, band=INCONCLUSIVE):
    """Full image pipeline: MTCNN face -> crop -> normalize -> Xception."""
    out = fp.preprocess_face(image, return_box=True)
    if out is None:
        return None  # no reliable face (FR13)
    face, tensor, info = out
    p_fake = predict_tensor(det, tensor)
    return {
        "face": face,
        "tensor": tensor.unsqueeze(0),
        "box": info["box"],
        "det_prob": info["prob"],
        "p_fake": p_fake,
        "label": decide(p_fake, band),
    }


def read_video_frames(video_path, n_frames=32):
    """n evenly spaced frames of a video as RGB PIL images (sequential grab/retrieve,
    which is exact for H.264, unlike seeking)."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return [], []
    wanted = sorted(set(np.linspace(0, total - 1, min(n_frames, total)).round().astype(int).tolist()))
    wanted_set, last = set(wanted), wanted[-1]
    frames, idx, i = [], [], 0
    while i <= last and cap.grab():
        if i in wanted_set:
            ok, bgr = cap.retrieve()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                idx.append(i)
        i += 1
    cap.release()
    return frames, idx


def predict_video(det, video_path, n_frames=32, batch_size=16, band=INCONCLUSIVE):
    """Video pipeline: sampled frames -> MTCNN + IoU face tracking -> crops -> Xception
    -> video score as the mean of the frame scores (same rule as the evaluation)."""
    frames, idx = read_video_frames(video_path, n_frames)
    if not frames:
        return None  # unreadable video
    boxes, probs = fp.detect_faces_batch(frames, batch_size)
    tensors, used_idx, used_boxes, prev = [], [], [], None
    for frame, i, b, p in zip(frames, idx, boxes, probs):
        box, _ = fp.select_tracked_face(b, p, prev)
        if box is None:
            continue
        out = fp.crop_face(frame, box)
        if out is None:
            continue
        face, expanded = out
        prev = box
        tensors.append(fp.preprocess(face))
        used_idx.append(i)
        used_boxes.append(expanded)
    if not tensors:
        return None  # no reliable face in any sampled frame (FR13)
    frame_p = []
    for k in range(0, len(tensors), batch_size):
        p = predict_tensor(det, torch.stack(tensors[k:k + batch_size]))
        frame_p.extend(p if isinstance(p, list) else [p])
    p_video = float(np.mean(frame_p))
    return {
        "p_fake": p_video,
        "label": decide(p_video, band),
        "frame_index": used_idx,
        "frame_p_fake": frame_p,
        "boxes": used_boxes,
        "frames_used": len(used_idx),
        "frames_sampled": len(idx),
    }


if __name__ == "__main__":
    # Smoke test: python detector_api.py <DeepfakeBench repo> <checkpoint> <image or .mp4>
    from PIL import Image
    det = load_detector(sys.argv[1], sys.argv[2])
    if sys.argv[3].lower().endswith(".mp4"):
        v = predict_video(det, sys.argv[3])
        print("no reliable face" if v is None else {k: v[k] for k in ("label", "p_fake", "frames_used", "frames_sampled")})
    else:
        r = predict_image(det, Image.open(sys.argv[3]))
        print("no reliable face" if r is None else {k: r[k] for k in ("label", "p_fake", "box", "det_prob")})
