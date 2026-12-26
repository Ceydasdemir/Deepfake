"""Describe the strongest visible point in a heatmap, using MTCNN landmarks."""
import numpy as np

# Distances are fractions of the distance between the eyes.
MAX_DISTANCE = 0.33
MIN_GAP = 0.055
MAX_PEAK_SPAN = 0.06


def nearest_feature(peak, landmarks):
    """Return a nearby feature only when the closest match is clear."""
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    eye1, eye2, nose, corner1, corner2 = points
    distance = np.linalg.norm
    scale = distance(eye2 - eye1)
    if scale < 5:
        return None

    # The mouth is the segment between its two corners.
    line = corner2 - corner1
    if not 0.2 <= distance(line) / scale <= 1.6:
        return None
    t = np.clip((peak - corner1) @ line / (line @ line), 0, 1)
    mouth = corner1 + t * line
    candidates = sorted([
        (min(distance(peak - eye1), distance(peak - eye2)), "near an eye"),
        (distance(peak - nose), "near the nose"),
        (distance(peak - mouth), "near the mouth"),
    ])
    best, name = candidates[0]
    if best > MAX_DISTANCE * scale or candidates[1][0] - best < MIN_GAP * scale:
        return None
    return name


def describe_peak(visible_heat, box, landmarks):
    """Map an unpadded heatmap peak back to the original photo."""
    heat = np.asarray(visible_heat)
    if heat.ndim != 2 or not heat.size or not np.isfinite(heat).all() or np.ptp(heat) < 1e-8:
        return None
    y, x = np.where(heat == heat.max())
    height, width = heat.shape
    if max(np.ptp(x) / width, np.ptp(y) / height) > MAX_PEAK_SPAN:
        return None

    u, v = (x.mean() + 0.5) / width, (y.mean() + 0.5) / height
    left, top, right, bottom = box
    peak = np.array([left + u * (right-left), top + v * (bottom-top)]) - 0.5
    feature = nearest_feature(peak, landmarks)
    if feature:
        return feature
    grid = (("upper left", "upper centre", "upper right"),
            ("middle left", "centre", "middle right"),
            ("lower left", "lower centre", "lower right"))
    return f"in the {grid[int(v * 3)][int(u * 3)]} of the face crop"
