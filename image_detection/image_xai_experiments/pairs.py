"""Matched-frame localization with estimated change masks."""

import cv2
import numpy as np
from scipy.stats import rankdata
from tqdm.auto import tqdm

from masking import layer_maps


def pad_geometry(w, h, size=256):
    """Where a w x h crop ends up inside the size x size image produced by PIL ImageOps.pad.
    Returns (sx, sy, ox, oy, new_w, new_h): crop (x, y) -> (x * sx + ox, y * sy + oy)."""
    ratio = w / h
    if ratio > 1:
        nw, nh = size, max(1, round(h / w * size))
    elif ratio < 1:
        nw, nh = max(1, round(w / h * size)), size
    else:
        nw = nh = size
    ox, oy = round((size - nw) * 0.5), round((size - nh) * 0.5)
    return nw / w, nh / h, ox, oy, nw, nh


def centre_prior(valid, sigma_frac=0.25):
    """Gaussian blob in the middle of the valid (non-padding) area: the "faces are centred" reference map.
    A map has to beat this blob, not just random noise, to show it knows more than where faces usually are."""
    ys, xs = np.nonzero(valid)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sig = sigma_frac * min(x2 - x1, y2 - y1)
    yy, xx = np.mgrid[0 : valid.shape[0], 0 : valid.shape[1]]
    blob = np.exp(
        -(((xx - (x1 + x2 - 1) / 2) / sig) ** 2 + ((yy - (y1 + y2 - 1) / 2) / sig) ** 2)
        / 2
    )
    return blob.astype(np.float32)


def align_real_to_fake(real_crop, real_box, fake_box):
    """Warp the real 256 x 256 crop into the coordinate system of the fake crop of the same frame.
    Boxes are (x1, y1, x2, y2) in frame coordinates. Returns (aligned uint8 H x W x 3, valid bool H x W), where
    valid marks pixels that lie inside both crops (outside the black padding of either)."""
    S = 256
    fsx, fsy, fox, foy, fnw, fnh = pad_geometry(
        fake_box[2] - fake_box[0], fake_box[3] - fake_box[1]
    )
    rsx, rsy, rox, roy, rnw, rnh = pad_geometry(
        real_box[2] - real_box[0], real_box[3] - real_box[1]
    )
    u, v = np.meshgrid(np.arange(S, dtype=np.float64), np.arange(S, dtype=np.float64))
    cx = (
        fake_box[0] + (u + 0.5 - fox) / fsx
    )  # fake crop pixel centre -> frame coordinate
    cy = fake_box[1] + (v + 0.5 - foy) / fsy
    ru = (cx - real_box[0]) * rsx + rox - 0.5  # frame coordinate -> real crop pixel
    rv = (cy - real_box[1]) * rsy + roy - 0.5
    img = np.asarray(real_crop.convert("RGB"))
    aligned = cv2.remap(
        img,
        ru.astype(np.float32),
        rv.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_real = (
        (ru >= rox) & (ru <= rox + rnw - 1) & (rv >= roy) & (rv <= roy + rnh - 1)
    )
    valid_fake = (u >= fox) & (u <= fox + fnw - 1) & (v >= foy) & (v <= foy + fnh - 1)
    return aligned, valid_real & valid_fake


def refine_alignment(fake_crop, aligned, valid, max_shift=6.0):
    """Remove the residual translation that is left after aligning with the metadata boxes.

    A shift of one pixel makes every strong edge (hair, jaw line) light up in the difference image, which looks like a
    manipulation at the face outline. The shift is estimated with ECC (translation only, so a local manipulation
    cannot be absorbed) on the grey images inside the valid area and undone. Implausible shifts (> max_shift pixels)
    are ignored. Returns (aligned, valid, (dx, dy))."""
    S = 256
    g_fake = cv2.cvtColor(
        np.asarray(fake_crop.convert("RGB")), cv2.COLOR_RGB2GRAY
    ).astype(np.float32)
    g_real = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            g_fake,
            g_real,
            warp,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
            inner_mask(valid).astype(np.uint8),
            5,
        )
    except cv2.error:
        return aligned, valid, (0.0, 0.0)
    dx, dy = float(warp[0, 2]), float(warp[1, 2])
    if max(abs(dx), abs(dy)) > max_shift:
        return aligned, valid, (0.0, 0.0)
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(
        aligned,
        warp,
        (S, S),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    moved = cv2.warpAffine(
        valid.astype(np.uint8),
        warp,
        (S, S),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
    ).astype(bool)
    return out, valid & moved, (dx, dy)


def inner_mask(valid, rim=8):
    """`valid` without a `rim`-pixel border. Along the border of the overlap the two crops disagree for reasons that
    have nothing to do with the manipulation (padding edges, resampling), which shows up as thin bright lines."""
    k = 2 * rim + 1
    return cv2.erode(valid.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def change_map(fake_crop, aligned_real, valid, sigma=3.0):
    """Blurred mean absolute RGB difference (0..255 scale), zero outside inner_mask(valid).
    The blur is normalised by the blurred mask, so the border does not darken or leak into the interior."""
    inner = inner_mask(valid)
    d = np.abs(
        np.asarray(fake_crop.convert("RGB"), np.float32)
        - aligned_real.astype(np.float32)
    ).mean(axis=2)
    w = inner.astype(np.float32)
    num, den = (
        cv2.GaussianBlur(d * w, (0, 0), sigma),
        cv2.GaussianBlur(w, (0, 0), sigma),
    )
    out = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0).astype(np.float32)
    out[~inner] = 0.0
    return out


def top_mask(change, inner, q=0.2):
    """The strongest `q` of the change map inside `inner`, as a binary mask of what was manipulated."""
    return (change >= np.quantile(change[inner], 1 - q)) & inner


def pixel_auc(score, mask, inner):
    """ROC AUC of `score` for telling mask pixels from the other pixels of `inner` (0.5 = no better than chance)."""
    y, sc = mask[inner], score[inner]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(sc)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def box(row):
    return row.x1, row.y1, row.x2, row.y2


def evaluate(det, crops):
    import detector_api as api
    import face_preprocessing as fp

    real = {
        (str(r.video_name).zfill(3), r.frame_idx): r
        for r in crops.meta[crops.meta.label == 0].itertuples()
    }
    rows = []
    for f in tqdm(crops.meta[crops.meta.label == 1].itertuples()):
        key = (str(f.video_name).split("_")[0], f.frame_idx)
        if key not in real:
            continue
        r = real[key]
        fake = crops.read(f)
        aligned, valid = align_real_to_fake(crops.read(r), box(r), box(f))
        aligned, valid, _ = refine_alignment(fake, aligned, valid)
        inner = inner_mask(valid)
        if inner.mean() < 0.2:
            continue
        mask = top_mask(change_map(fake, aligned, valid), inner)
        maps, _ = layer_maps(
            det, fp.preprocess(fake)[None].to(det.device), api.FAKE_CLASS
        )
        scores = {"Centre": pixel_auc(centre_prior(inner), mask, inner)}
        for method in ["Grad-CAM", "LayerCAM"]:
            heat = maps["bn4_relu", method]
            scores[method] = (
                pixel_auc(heat, mask, inner) if heat is not None else np.nan
            )
        rows.append(scores)
    return rows
