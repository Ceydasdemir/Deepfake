"""
tall.py  (skeleton, Semester 2 step 2)

TALL-style input for the temporal model (report Section 2.3.3, TALL [21]): the face crops of
consecutive frames are put into one "thumbnail" image as a grid, so a 2D image backbone sees the
change between frames in a single image.

Only the data side is here: building thumbnails from the crops that video_pipeline.analyze_video
already produces. The backbone and its training come next; the plug-in point is the TALLModel class,
which follows video_pipeline.TemporalModel, so analyze_video(det, path, temporal_model=TALLModel(...))
works without other changes.

Check against the TALL paper/code before training: clip length, grid size, thumbnail resolution
and the backbone used in the paper.
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def split_clips(frame_index: List[int], clip_len=4):
    """Groups positions of consecutive frame indices into clips of clip_len.
    Works with video_pipeline.sample_indices(..., mode="clips"). Incomplete clips are dropped."""
    clips, cur = [], []
    for pos, idx in enumerate(frame_index):
        if cur and idx != frame_index[cur[-1]] + 1:
            cur = []
        cur.append(pos)
        if len(cur) == clip_len:
            clips.append(cur)
            cur = []
    return clips


def make_thumbnail(crops: torch.Tensor, grid=2, out_size=256):
    """crops: T x 3 x H x W with T == grid * grid (in time order) -> 3 x out_size x out_size.
    Each frame is resized to out_size / grid and placed row by row."""
    t = crops.shape[0]
    if t != grid * grid:
        raise ValueError(f"need {grid * grid} frames, got {t}")
    cell = out_size // grid
    small = F.interpolate(crops, size=(cell, cell), mode="bilinear", align_corners=False)
    rows = [torch.cat(list(small[r * grid:(r + 1) * grid]), dim=2) for r in range(grid)]
    return torch.cat(rows, dim=1)


def video_thumbnails(crops: torch.Tensor, frame_index: List[int], clip_len=4, out_size=256):
    """All thumbnails of one video: N_clips x 3 x out_size x out_size."""
    grid = int(round(clip_len ** 0.5))
    clips = split_clips(frame_index, clip_len)
    if not clips:
        return crops.new_zeros((0, 3, out_size, out_size))
    return torch.stack([make_thumbnail(crops[c], grid, out_size) for c in clips])


class TALLModel:
    """TemporalModel wrapper: thumbnails -> 2D classifier (2 logits, class 1 = Fake) -> mean P(fake).
    The classifier is still to be chosen and trained (Semester 2)."""

    name = "tall"

    def __init__(self, classifier: nn.Module, clip_len=4, out_size=256, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classifier = classifier.to(self.device).eval()
        self.clip_len, self.out_size = clip_len, out_size

    @torch.no_grad()
    def predict(self, crops, frame_index):
        thumbs = video_thumbnails(crops, frame_index, self.clip_len, self.out_size)
        if len(thumbs) == 0:
            raise ValueError("no complete clip of consecutive frames; use sampling='clips'")
        p = torch.softmax(self.classifier(thumbs.to(self.device)), dim=1)[:, 1]
        return float(p.mean())
