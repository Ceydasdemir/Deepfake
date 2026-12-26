"""HiResCAM explanations for the team Xception detector."""
import cv2
import numpy as np
import torch
from PIL import Image
import detector_api as api

METHOD = "HiResCAM"
LAYER = "block11"


def _heatmap(raw, size):
    heat = np.maximum(raw, 0).astype(np.float32)
    if not np.isfinite(heat).all():
        raise ValueError("Non-finite HiResCAM values")
    heat -= heat.min()
    if heat.max() <= 1e-10:
        return None
    heat /= heat.max() + 1e-7
    heat = cv2.resize(heat, size)
    heat /= heat.max() + 1e-7
    return heat


@torch.inference_mode(False)
@torch.enable_grad()
def heatmaps(det, tensor):
    """Run Xception once. Return the score and one map per relevant class."""
    if det.training:
        raise ValueError("Load the detector in evaluation mode.")
    x = tensor.detach().clone().to(det.device).requires_grad_(True)
    saved = []

    def capture(module, inputs, output):
        saved.append(output)
        return output.clone()  # Protect features from the next in-place ReLU.

    layer = getattr(det.backbone, LAYER)
    handle = layer.register_forward_hook(capture)
    try:
        logits = det(x)
    finally:
        handle.remove()

    activation, = saved
    fake = api.FAKE_CLASS
    score = logits.detach().softmax(1)[0, fake].item()
    label = api.decide(score)
    classes = {"REAL": 1 - fake, "FAKE": fake}
    targets = list(classes) if label == "INCONCLUSIVE" else [label]
    maps = {}
    for name in targets:
        target = logits[0, classes[name]]
        grad, = torch.autograd.grad(target, activation, retain_graph=name != targets[-1])
        raw = (activation.detach() * grad).sum(1)[0].cpu().numpy()
        maps[name] = _heatmap(raw, (x.shape[-1], x.shape[-2]))
    return score, maps


# Keep the notebook API. The web app renders its own colours.
def _overlay(heat, face):
    if heat is None:
        return None
    rgb = np.asarray(face.convert("RGB"), dtype=np.float32)
    alpha = 0.65 * heat[..., None]
    overlay = rgb * (1 - alpha) + np.array([255, 85, 20]) * alpha
    return {"heatmap": heat, "overlay": Image.fromarray(overlay.astype(np.uint8))}


def _render(raw, face):
    return _overlay(_heatmap(raw, face.size), face)


def explain(det, prediction):
    if prediction is None:
        return None
    p, maps = heatmaps(det, prediction["tensor"])
    if not np.isclose(p, prediction["p_fake"], atol=1e-4, rtol=0):
        raise ValueError("The crop and detector prediction do not match.")
    return {"p_fake": p, "label": api.decide(p),
            "maps": {name: _overlay(heat, prediction["face"]) for name, heat in maps.items()}}


def predict_image_xai(det, image):
    prediction = api.predict_image(det, image.convert("RGB"))
    if prediction is None:
        return None
    result = explain(det, prediction)
    result.update(box=tuple(int(v) for v in prediction["box"]),
                  face=prediction["face"], detector_label=prediction["label"])
    return result
