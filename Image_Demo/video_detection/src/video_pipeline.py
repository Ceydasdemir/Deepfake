"""
video_pipeline.py

Video deepfake detection pipeline (FR2) with a slot for a temporal model (FR3).

Owner: Aysu Temizer. Reuses, without changes, the face module and the image detector of
image_detection/src (Emine Eda Çelik): face_preprocessing.py, detector_api.py, ffpp_dataset_prep.py.

Stages (report Section 2.3.2):
    1. Validation       C9: MP4, at most 30 s and 100 MB; otherwise an FR13 error.
    2. Frame sampling   N <= 32 frames (Equation 2.4, evenly spaced) or 8 clips x 4 consecutive
                        frames for the temporal model ("clips" mode).
    3. Face tracking    MTCNN (tau = 0.90) + IoU tracking (Algorithm 2.1). Frames where the face is
                        lost are recorded for a tracking warning.
    4. Frame scoring    every 256x256 crop -> image model -> p_f (fake probability of frame f).
    5. Video decision   baseline: mean of p_f (Equation 2.11). If a temporal model is given,
                        its output is the video score (Section 2.3.4).
    Output also has the K = 5 most suspicious frames for the video XAI module (SC5, Eq. 2.13).

Usage:
    import detector_api as api, video_pipeline as vp
    det = api.load_detector(DFB_REPO, "xception_best.pth")
    r = vp.analyze_video(det, "clip.mp4")
    r["p_fake"], r["label"], r["top_frames"], r["warnings"]

A temporal model (TALL later) is any object with
    name: str
    predict(crops: Tensor[T, 3, 256, 256], frame_index: list[int]) -> float   # P(fake)
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Protocol

import numpy as np
import torch

import detector_api as api
import face_preprocessing as fp
import ffpp_dataset_prep as fpp

# ---------------------------------------------------------------------------
# Settings (report: C9, NFR4, SC5)
# ---------------------------------------------------------------------------
MAX_SECONDS = 30.0
MAX_MB = 100.0
ALLOWED_EXT = (".mp4",)
N_FRAMES = 32           # NFR4: 30 s video analysed in <= 60 s
CLIP_LEN = 4            # "clips" mode: 8 clips x 4 consecutive frames = 32 frames
TOP_K = 5               # SC5: five most suspicious frames


class VideoError(Exception):
    """FR13 error with a short code the interface can map to a message."""

    MESSAGES = {
        "bad_format": "Only MP4 videos are accepted.",
        "too_large": "The video is larger than 100 MB.",
        "too_long": "The video is longer than 30 seconds.",
        "unreadable": "The video could not be read.",
        "no_face": "No detectable face was found in the video.",
    }

    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{self.MESSAGES.get(code, code)} {detail}".strip())


class TemporalModel(Protocol):
    name: str

    def predict(self, crops: torch.Tensor, frame_index: List[int]) -> float: ...


# ---------------------------------------------------------------------------
# 1) Validation
# ---------------------------------------------------------------------------
def video_info(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if total <= 0 or fps <= 0:
        return None
    return {"total_frames": total, "fps": fps, "duration_s": total / fps, "width": w, "height": h}


def validate_video(video_path, max_seconds=MAX_SECONDS, max_mb=MAX_MB):
    """C9 check. Returns video_info(); raises VideoError otherwise."""
    path = Path(video_path)
    if path.suffix.lower() not in ALLOWED_EXT:
        raise VideoError("bad_format", path.suffix)
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise VideoError("too_large", f"({size_mb:.1f} MB)")
    info = video_info(path)
    if info is None:
        raise VideoError("unreadable")
    if max_seconds is not None and info["duration_s"] > max_seconds + 1e-6:
        raise VideoError("too_long", f"({info['duration_s']:.1f} s)")
    info["size_mb"] = size_mb
    return info


# ---------------------------------------------------------------------------
# 2) Frame sampling
# ---------------------------------------------------------------------------
def sample_indices(total_frames, n_frames=N_FRAMES, mode="uniform", clip_len=CLIP_LEN):
    """uniform: Equation 2.4 (same rule as the image dataset).
    clips: n_frames // clip_len clips of clip_len consecutive frames, clip starts evenly spaced.
    Consecutive frames are what a temporal model needs to see flicker between frames."""
    if total_frames <= 0:
        return []
    if mode == "uniform":
        return fpp.sample_frame_indices(total_frames, n_frames)
    if mode == "clips":
        n_clips = max(1, n_frames // clip_len)
        if total_frames < clip_len:
            return list(range(total_frames))
        starts = np.linspace(0, total_frames - clip_len, n_clips).round().astype(int)
        return sorted({int(s) + j for s in starts for j in range(clip_len)})
    raise ValueError(f"unknown sampling mode: {mode}")


# ---------------------------------------------------------------------------
# 3) Face tracking
# ---------------------------------------------------------------------------
@dataclass
class TrackedFaces:
    frame_index: List[int] = field(default_factory=list)   # frames with a tracked face
    timestamps: List[float] = field(default_factory=list)  # seconds
    faces: list = field(default_factory=list)              # 256x256 PIL crops
    tensors: list = field(default_factory=list)            # 3x256x256, [-1, 1]
    boxes: list = field(default_factory=list)              # expanded boxes in the frame
    det_probs: List[float] = field(default_factory=list)
    lost_index: List[int] = field(default_factory=list)    # sampled frames without a face
    sampled: int = 0


def track_faces(frames, frame_index, fps, batch_size=16):
    """MTCNN + IoU tracking on already decoded frames (same rule as detector_api.predict_video)."""
    out = TrackedFaces(sampled=len(frames))
    boxes, probs = fp.detect_faces_batch(frames, batch_size)
    prev = None
    for frame, i, b, p in zip(frames, frame_index, boxes, probs):
        box, prob = fp.select_tracked_face(b, p, prev)
        crop = fp.crop_face(frame, box) if box is not None else None
        if crop is None:
            out.lost_index.append(int(i))
            continue
        face, expanded = crop
        prev = box
        out.frame_index.append(int(i))
        out.timestamps.append(round(i / fps, 3) if fps else float("nan"))
        out.faces.append(face)
        out.tensors.append(fp.preprocess(face))
        out.boxes.append(expanded)
        out.det_probs.append(prob)
    return out


# ---------------------------------------------------------------------------
# 4) Frame scoring
# ---------------------------------------------------------------------------
def score_frames(det, tensors, batch_size=16):
    scores = []
    for k in range(0, len(tensors), batch_size):
        p = api.predict_tensor(det, torch.stack(tensors[k:k + batch_size]))
        scores.extend(p if isinstance(p, list) else [p])
    return [float(s) for s in scores]


# ---------------------------------------------------------------------------
# 5) Video decision + suspicious frames
# ---------------------------------------------------------------------------
def frame_average(frame_p):
    """Baseline video score (Equation 2.11)."""
    return float(np.mean(frame_p))


def top_k_frames(frame_index, timestamps, frame_p, k=TOP_K):
    """K frames with the highest fake probability (Equation 2.13), highest first."""
    order = np.argsort(-np.asarray(frame_p), kind="stable")[:min(k, len(frame_p))]
    return [{"rank": r + 1, "pos": int(j), "frame_index": int(frame_index[j]),
             "time_s": float(timestamps[j]), "p_fake": float(frame_p[j])}
            for r, j in enumerate(order)]


def analyze_video(det, video_path, temporal_model: Optional[TemporalModel] = None,
                  n_frames=N_FRAMES, sampling="uniform", top_k=TOP_K,
                  band=api.INCONCLUSIVE, validate=True, max_seconds=MAX_SECONDS,
                  batch_size=16, keep_faces=True,
                  progress: Optional[Callable[[str, dict], None]] = None):
    """Full video pipeline. Raises VideoError (FR13) for invalid input or no face."""
    def report(stage, **info):          # FR10: stage status for the interface
        if progress:
            progress(stage, info)

    report("validation")
    info = validate_video(video_path, max_seconds) if validate else video_info(video_path)
    if info is None:
        raise VideoError("unreadable")

    report("sampling", n_frames=n_frames, mode=sampling)
    indices = sample_indices(info["total_frames"], n_frames, sampling)
    frames, got = fpp.read_frames(video_path, indices)
    if not frames:
        raise VideoError("unreadable")

    report("tracking", frames=len(frames))
    tr = track_faces(frames, got, info["fps"], batch_size)
    if not tr.tensors:
        raise VideoError("no_face")

    report("scoring", faces=len(tr.tensors))
    frame_p = score_frames(det, tr.tensors, batch_size)
    baseline = frame_average(frame_p)

    temporal_p = None
    if temporal_model is not None:
        report("temporal", model=temporal_model.name)
        temporal_p = float(temporal_model.predict(torch.stack(tr.tensors), tr.frame_index))

    p_video = temporal_p if temporal_p is not None else baseline
    warnings = []
    if tr.lost_index:
        warnings.append({"code": "tracking_lost", "frames": tr.lost_index,
                         "message": f"The face was not tracked in {len(tr.lost_index)} "
                                    f"of {tr.sampled} sampled frames."})
    report("done", p_fake=p_video)
    result = {
        "p_fake": p_video,
        "label": api.decide(p_video, band),
        "method": temporal_model.name if temporal_model is not None else "frame_average",
        "p_fake_baseline": baseline,
        "p_fake_temporal": temporal_p,
        "frame_index": tr.frame_index,
        "timestamps": tr.timestamps,
        "frame_p_fake": frame_p,
        "boxes": tr.boxes,
        "top_frames": top_k_frames(tr.frame_index, tr.timestamps, frame_p, top_k),
        "frames_used": len(tr.frame_index),
        "frames_sampled": tr.sampled,
        "lost_index": tr.lost_index,
        "warnings": warnings,
        "video_info": info,
    }
    if keep_faces:
        result["faces"] = tr.faces      # crops for the video XAI module (Grad-CAM on top frames)
    return result
