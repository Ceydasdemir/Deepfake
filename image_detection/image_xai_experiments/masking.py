"""Paired layer, CAM, perturbation and spatial comparisons."""

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm.auto import tqdm


def cam_maps(a, g):
    # Same activation tensor for all four methods.
    g2 = g**2
    alpha = g2 / (2 * g2 + a.sum((2, 3), keepdim=True) * g2 * g + 1e-6)
    weights = (alpha * g.relu()).sum((2, 3), keepdim=True)
    return {
        "Grad-CAM": (a * g.mean((2, 3), keepdim=True)).sum(1),
        "Grad-CAM++": (a * weights).sum(1),
        "LayerCAM": (a * g.relu()).sum(1),
        "HiResCAM": (a * g).sum(1),
    }


def normalize_map(raw):
    heat = raw[0].relu().cpu().numpy()
    if not np.isfinite(heat).all():
        raise ValueError("Non-finite activation")
    heat -= heat.min()
    if heat.max() <= 1e-10:
        return None
    heat /= heat.max() + 1e-7
    heat = cv2.resize(heat, (256, 256))
    return heat / (heat.max() + 1e-7)


def layer_maps(det, x, fake_class):
    model = det.backbone
    saved = {}
    handles = []

    def capture(name):
        def hook(module, inputs, output):
            saved[name] = output
            # Protect the saved block output from the next in-place ReLU.
            return output.clone()

        return hook

    with torch.no_grad():
        reference = det(x)
    with torch.enable_grad():
        try:
            for name in ("block2", "block11", "block12"):
                module = getattr(model, name)
                handles.append(module.register_forward_hook(capture(name)))
            last = model.features(x.detach().requires_grad_(True)).relu()
        finally:
            for handle in handles:
                handle.remove()
        logits = model.last_linear(last.mean((2, 3)))
        torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-4)
        layers = {"bn4_relu": last, **saved}
        assert set(layers) == {"bn4_relu", "block2", "block11", "block12"}
        grads = torch.autograd.grad(logits[0, fake_class], tuple(layers.values()))
    maps = {}
    for (name, a), g in zip(layers.items(), grads):
        methods = cam_maps(a.detach(), g)
        if name not in ("bn4_relu", "block11"):
            methods = {"Grad-CAM": methods["Grad-CAM"]}
        for method, raw in methods.items():
            maps[name, method] = normalize_map(raw)
    return maps, logits.detach().softmax(1)[0, fake_class].item()


def masks_for(heat, row, rng):
    w, h = int(row.x2 - row.x1), int(row.y2 - row.y1)
    if w <= 0 or h <= 0:
        raise ValueError("Invalid face box")
    # Use the same padding geometry as the team, without using image colour.
    valid = ImageOps.pad(Image.new("L", (w, h), 255), (256, 256), color=0)
    left, top, right, bottom = valid.getbbox()
    region = heat[top:bottom, left:right]
    if not np.isfinite(region).all() or np.ptp(region) <= 1e-8:
        return None
    k = max(1, round(region.size * 0.20))
    order = np.lexsort((rng.random(region.size), -region.ravel()))
    mask = np.zeros(region.size, dtype=bool)
    mask[order[:k]] = True
    mask = mask.reshape(region.shape)
    masks = np.zeros((11, 256, 256), dtype=bool)
    shifts = [0, *rng.choice(region.size - 1, size=10, replace=False) + 1]
    for i, shift in enumerate(shifts):
        offset = divmod(int(shift), region.shape[1])
        masks[i, top:bottom, left:right] = np.roll(mask, offset, axis=(0, 1))
    return masks


def spatial_metrics(heat, valid):
    """Enrichment = fraction of heat divided by fraction of area."""
    y, x = np.where(valid)
    height, width = np.ptp(y) + 1, np.ptp(x) + 1
    yy, xx = np.indices(valid.shape)
    radius = np.maximum(
        abs((xx - x.min() + 0.5) / width - 0.5),
        abs((yy - y.min() + 0.5) / height - 0.5),
    )
    center = valid & (radius <= 0.25)
    edge = valid & (radius >= 0.40)
    out = {
        "pad_area_pct": 100 * (~valid).mean(),
        "usable": False,
        "center_ratio": np.nan,
        "edge_ratio": np.nan,
        "pad_ratio": np.nan,
        "pad_heat_pct": np.nan,
    }
    if heat is None or heat.sum() <= 0:
        return out
    heat = heat.astype(float)
    out["pad_heat_pct"] = 100 * heat[~valid].sum() / heat.sum()
    if (~valid).any():
        out["pad_ratio"] = heat[~valid].mean() / heat.mean()
    if np.ptp(heat[valid]) > 1e-8 and center.any() and edge.any():
        out.update(
            usable=True,
            center_ratio=heat[center].mean() / heat[valid].mean(),
            edge_ratio=heat[edge].mean() / heat[valid].mean(),
        )
    return out


def perturb(det, x, masks, mode, seed, imputer, fake_class):
    m = torch.from_numpy(masks)[:, None]
    if mode == "ROAD":
        batch = torch.stack(
            [fill(imputer, x, mask, seed + j) for j, mask in enumerate(masks)]
        )
    else:
        replacement = 0.0
        if mode == "blur":
            from torchvision.transforms.functional import gaussian_blur

            replacement = gaussian_blur(x, [31, 31], [10.0, 10.0])
        batch = torch.where(m, replacement, x)
    with torch.no_grad():
        logits = det(batch.to(det.device)).cpu()
    p = logits.softmax(1)[:, fake_class].numpy().astype(float)
    margin = (logits[:, fake_class] - logits[:, 1 - fake_class]).numpy()
    if not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    return p, margin


def passed(original, scores):
    return bool(scores[0] < min(original, scores[1:].mean()))


def evaluate(det, crops, controls=False):
    import detector_api as api
    import face_preprocessing as fp

    fake_class = api.FAKE_CLASS
    imputer = None
    if controls:
        from pytorch_grad_cam.metrics.road import NoisyLinearImputer

        imputer = NoisyLinearImputer(noise=0.01)
    records = []
    spatial = []
    for fake, rows in [(True, crops.fake), (False, crops.real.iloc[:100])]:
        for i, row in enumerate(tqdm(rows.itertuples(), total=len(rows))):
            img = crops.read(row)
            x = fp.preprocess(img).contiguous()
            maps, p = layer_maps(det, x[None].to(det.device), fake_class)
            l, t, r, b = crops.box(row)
            valid = np.zeros((256, 256), bool)
            valid[t:b, l:r] = True
            final = maps["bn4_relu", "Grad-CAM"]
            stats = spatial_metrics(final, valid)
            padded = np.pad(
                np.array(img)[t:b, l:r],
                ((t, 256 - b), (l, 256 - r), (0, 0)),
                mode="edge",
            )
            with torch.no_grad():
                q = (
                    det(fp.preprocess(Image.fromarray(padded))[None].to(det.device))
                    .softmax(1)[0, fake_class]
                    .item()
                )
            spatial.append(
                dict(group="fake" if fake else "real", abs_delta=abs(q - p), **stats)
            )
            seed = 2026 + i
            if not fake:
                if not controls:
                    continue
                maps = {("bn4_relu", "random"): None}
            for (layer, method), heat in maps.items():
                baseline = layer == "bn4_relu" and method in ("Grad-CAM", "random")
                if controls and not baseline:
                    continue
                rng = np.random.default_rng(seed)
                if not fake:
                    heat = cv2.resize(rng.random((8, 8)).astype(np.float32), (256, 256))
                masks = None if heat is None else masks_for(heat, row, rng)
                for mode in ["grey", "blur", "ROAD"] if controls else ["grey"]:
                    rec = {
                        "layer": layer,
                        "method": method,
                        "mode": mode,
                        "usable": masks is not None,
                        "original": p,
                        "success": False,
                        "margin_pass": False,
                    }
                    records.append(rec)
                    if masks is None:
                        continue
                    edits = masks if fake else masks[1:]
                    scores, margins = perturb(
                        det,
                        x,
                        edits,
                        mode,
                        1000 * seed + 100 * int(fake),
                        imputer,
                        fake_class,
                    )
                    if fake:
                        rec["success"] = passed(p, scores)
                        if mode == "ROAD":
                            with torch.no_grad():
                                z = det(x[None].to(det.device))[0]
                            rec["margin_pass"] = passed(
                                float(z[fake_class] - z[1 - fake_class]), margins
                            )
                    else:
                        rec["edited"] = scores.mean()
    return records, spatial


def fill(imputer, x, mask, seed):
    keep = torch.from_numpy(~mask)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        edited = imputer(x, keep.float())
    if not torch.isfinite(edited).all() or not torch.equal(edited[:, keep], x[:, keep]):
        raise ValueError("Imputation failed the retained-pixel check")
    return edited
