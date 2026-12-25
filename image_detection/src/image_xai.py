"""HiResCAM on Xception block11. Run with the team's detector_api module."""
import cv2
import numpy as np
import torch
from PIL import Image
import detector_api as api


def _render(raw, face):
    heat = np.maximum(raw, 0).astype(np.float32)
    if not np.isfinite(heat).all():
        raise ValueError("Non-finite HiResCAM values")
    heat -= heat.min()
    if heat.max() <= 1e-10:
        return None
    heat /= heat.max() + 1e-7
    heat = cv2.resize(heat, face.size)
    heat /= heat.max() + 1e-7
    rgb = np.asarray(face.convert("RGB"), dtype=np.float32)
    alpha = 0.65 * heat[..., None]
    overlay = rgb * (1 - alpha) + np.array([255, 85, 20]) * alpha
    return {"heatmap": heat, "overlay": Image.fromarray(overlay.astype(np.uint8))}


@torch.inference_mode(False)
@torch.enable_grad()
def explain(det, prediction):
    """Pass the result of api.predict_image. Return None if no face was detected."""
    if prediction is None:
        return None
    if det.training:
        raise ValueError("Load the detector in evaluation mode.")
    x = prediction["tensor"].detach().clone().to(det.device).requires_grad_(True)
    model = det.backbone
    saved = []

    def capture(module, inputs, output):
        saved.append(output)
        return output.clone()  # Preserve the original before the next in-place ReLU.

    handle = model.block11.register_forward_hook(capture)
    try:
        features = model.features(x).relu()
    finally:
        handle.remove()
    logits = model.last_linear(features.mean((2, 3)))
    activation, = saved
    fake = api.FAKE_CLASS
    p = logits.detach().softmax(1)[0, fake].item()
    if not np.isclose(p, prediction["p_fake"], atol=1e-4, rtol=0):
        raise ValueError("The crop and detector prediction do not match.")
    p = float(prediction["p_fake"])
    targets = {"REAL": 1 - fake, "FAKE": fake}
    label = "REAL" if p <= 0.40 else "FAKE" if p >= 0.60 else "INCONCLUSIVE"
    names = list(targets) if label == "INCONCLUSIVE" else [label]
    maps = {}
    for i, name in enumerate(names):
        gradient, = torch.autograd.grad(logits[0, targets[name]], activation,
                                        retain_graph=i + 1 < len(names))
        raw = (activation.detach() * gradient).sum(1)[0].cpu().numpy()
        maps[name] = _render(raw, prediction["face"])
    return {"p_fake": p, "label": label, "maps": maps}


def predict_image_xai(det, image):
    """Return the decision, face box, PIL crop and explanation maps."""
    prediction = api.predict_image(det, image.convert("RGB"))
    if prediction is None:
        return None
    result = explain(det, prediction)
    result.update(box=tuple(int(v) for v in prediction["box"]),
                  face=prediction["face"], detector_label=prediction["label"])
    return result
