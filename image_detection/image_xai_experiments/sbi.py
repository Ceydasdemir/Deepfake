"""Self-blended image localization. Project adaptation of Shiohara et al. (2022)."""

import cv2
import numpy as np
from PIL import Image
from tqdm.auto import tqdm


def self_blend(img, points, rng):
    h, w = img.shape[:2]
    adjusted = np.clip(
        img.astype("float32") * rng.uniform(0.9, 1.1) + rng.uniform(-16, 16, 3), 0, 255
    ).astype("uint8")
    if rng.random() < 0.5:
        small = cv2.resize(adjusted, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        adjusted = cv2.resize(small, (w, h))
    else:
        adjusted = cv2.addWeighted(
            adjusted, 1.6, cv2.GaussianBlur(adjusted, (5, 5), 1), -0.6, 0
        )
    source, target = (adjusted, img) if rng.random() < 0.5 else (img, adjusted)
    sx, sy = rng.uniform(0.91, 1.09, 2)
    dx, dy = rng.uniform(-0.03, 0.03, 2)
    matrix = np.float32(
        [[sx, 0, w * ((1 - sx) / 2 + dx)], [0, sy, h * ((1 - sy) / 2 + dy)]]
    )
    source = cv2.warpAffine(source, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    hull = cv2.convexHull(np.int32(points))
    mask = cv2.fillConvexPoly(np.zeros((h, w), np.float32), hull, 1)
    mask = cv2.warpAffine(mask, matrix, (w, h))
    y, x = np.indices((h, w), dtype=np.float32)
    offsets = cv2.resize(
        rng.normal(0, 4, (6, 6, 2)).astype("float32"),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    mask = cv2.remap(mask, x + offsets[:, :, 0], y + offsets[:, :, 1], cv2.INTER_LINEAR)
    k1, k2 = map(int, rng.choice([5, 9, 13, 17, 21], 2))
    core = (cv2.GaussianBlur(mask, (k1, k1), 0) >= 1 - 1e-6).astype("float32")
    soft = cv2.GaussianBlur(core, (k2, k2), 0)
    if soft.max() <= 0:
        return None
    alpha = soft / soft.max() * float(rng.choice([0.25, 0.5, 0.75, 1, 1, 1]))
    mixed = (
        np.rint(source * alpha[..., None] + target * (1 - alpha[..., None]))
        .clip(0, 255)
        .astype("uint8")
    )
    if np.array_equal(mixed, target):
        return None
    return mixed, alpha


def top20(scores, seed):
    k = round(scores.size * 0.20)
    order = np.lexsort(
        (np.random.default_rng(seed).random(scores.size), -scores.ravel())
    )
    mask = np.zeros(scores.size, bool)
    mask[order[:k]] = True
    return mask.reshape(scores.shape)


def iou(a, b):
    assert a.shape == b.shape and b.any()
    return int((a & b).sum()) / int((a | b).sum())


def score(heat, alpha, seed):
    ref = alpha >= 0.5 * alpha.max()
    assert alpha.max() > 0 and ref.any() and ref.shape == heat.shape
    valid = bool(np.ptp(heat) > 1e-8)
    cam = top20(heat, seed) if valid else np.zeros_like(ref)
    half = heat >= 0.5 * heat.max() if valid else np.zeros_like(ref)
    y, x = np.indices(ref.shape)
    h, w = ref.shape
    center = top20(-((y - (h - 1) / 2) ** 2 + (x - (w - 1) / 2) ** 2), seed)
    k, n = round(ref.size * 0.2), int(ref.sum())
    info = {
        "usable": valid,
        "iou": iou(cam, ref),
        "center_iou": iou(center, ref),
        "half_peak_iou": iou(half, ref),
        "area_ceiling": min(k, n) / max(k, n),
        "opacity": float(alpha.max()),
        "reference_pixels": n,
        "cam_pixels": int(cam.sum()),
    }
    assert info["iou"] <= info["area_ceiling"] + 1e-10
    return info, ref, cam


def evaluate(det, crops, predictor_path):
    import detector_api as api
    import dlib
    import face_preprocessing as fp

    from masking import layer_maps

    detect = dlib.get_frontal_face_detector()
    landmarks = dlib.shape_predictor(str(predictor_path))
    scores = []
    for i, row in enumerate(tqdm(crops.real.itertuples(), total=len(crops.real))):
        img = np.array(crops.read(row))
        l, t, r, b = crops.box(row)
        face = img[t:b, l:r].copy()
        rects = detect(face, 1)
        if not rects:
            continue
        shape = landmarks(face, max(rects, key=lambda rect: rect.area()))
        if shape.num_parts != 81:
            raise ValueError("Use an 81-point predictor")
        seed = 2026 + i
        blend = self_blend(
            face, [(p.x, p.y) for p in shape.parts()], np.random.default_rng(seed)
        )
        if blend is None:
            continue
        mixed, alpha = blend
        img[t:b, l:r] = mixed
        # The application chooses its target by label. The study always uses FAKE.
        tensor = fp.preprocess(Image.fromarray(img))[None].to(det.device)
        maps, _ = layer_maps(det, tensor, api.FAKE_CLASS)
        heat = maps["block11", "HiResCAM"]
        heat = np.zeros_like(alpha) if heat is None else heat[t:b, l:r]
        scores.append(score(heat, alpha, seed)[0])
        if len(scores) == 100:
            break
    if len(scores) != 100:
        raise ValueError("Fewer than 100 valid blends. No target decision.")
    return scores
