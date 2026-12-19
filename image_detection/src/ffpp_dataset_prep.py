"""
ffpp_dataset_prep.py

Builds a face-crop dataset from FaceForensics++ (c23) videos.

Pipeline:
  1) Read the official train/val/test splits (720 / 140 / 140 videos)
  2) List real + 4 manipulation-method videos for each split
  3) Sample N evenly spaced frames per video
  4) MTCNN face detection + IoU-based tracking (same person)
  5) Crop with face_preprocessing.crop_face (256x256, 15% margin, black padding)
  6) Save as PNG + write metadata.csv / failures.csv

Output layout:
  OUT_ROOT/{split}/{real|fake}/{method}/{video_name}/{frame_idx:04d}.png
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import face_preprocessing as fp

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
SPLITS = ["train", "val", "test"]
LABELS = {"real": 0, "fake": 1}          # class_names = {0: "Real", 1: "Fake"}


# ---------------------------------------------------------------------------
# 1-2) Splits and video list
# ---------------------------------------------------------------------------
def load_splits(splits_dir):
    """train.json / val.json / test.json -> {split: [[id_a, id_b], ...]}"""
    splits = {}
    for s in SPLITS:
        with open(Path(splits_dir) / f"{s}.json") as f:
            splits[s] = json.load(f)
    return splits


def build_video_list(ffpp_root, splits, compression="c23", methods=METHODS):
    """Returns a DataFrame with one row per video.
    Real: original_sequences/youtube/{c}/videos/{id}.mp4
    Fake: manipulated_sequences/{m}/{c}/videos/{a}_{b}.mp4 and {b}_{a}.mp4
    """
    root = Path(ffpp_root)
    rows = []
    for split, pairs in splits.items():
        for a, b in pairs:
            # Real videos (both identities)
            for vid in (a, b):
                path = root / "original_sequences/youtube" / compression / "videos" / f"{vid}.mp4"
                rows.append(dict(split=split, label=LABELS["real"], kind="real",
                                 method="original", video_name=vid,
                                 source_ids=vid, video_path=str(path)))
            # Fake videos (target_source, both directions)
            for m in methods:
                for name in (f"{a}_{b}", f"{b}_{a}"):
                    path = root / "manipulated_sequences" / m / compression / "videos" / f"{name}.mp4"
                    rows.append(dict(split=split, label=LABELS["fake"], kind="fake",
                                     method=m, video_name=name,
                                     source_ids=f"{a},{b}", video_path=str(path)))
    df = pd.DataFrame(rows)
    df["exists"] = df["video_path"].map(os.path.isfile)
    return df


def check_identity_leakage(splits):
    """Checks that no identity (video id) appears in two different splits."""
    ids = {s: {x for pair in pairs for x in pair} for s, pairs in splits.items()}
    problems = []
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            common = ids[s1] & ids[s2]
            if common:
                problems.append((s1, s2, sorted(common)[:10]))
    return problems


# ---------------------------------------------------------------------------
# 3) Frame sampling
# ---------------------------------------------------------------------------
def sample_frame_indices(total_frames, n_frames):
    """n evenly spaced frame indices in [0, total)."""
    if total_frames <= 0:
        return []
    n = min(n_frames, total_frames)
    return sorted(set(np.linspace(0, total_frames - 1, n).round().astype(int).tolist()))


def read_frames(video_path, indices):
    """Reads the requested frames sequentially as RGB PIL images.
    (Seeking with CAP_PROP_POS_FRAMES can be inaccurate for H.264; grab/retrieve is safe.)"""
    cap = cv2.VideoCapture(str(video_path))
    wanted = set(indices)
    last = max(indices) if indices else -1
    frames, got_idx = [], []
    i = 0
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                got_idx.append(i)
        i += 1
    cap.release()
    return frames, got_idx


def video_frame_count(video_path):
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


# ---------------------------------------------------------------------------
# 4-6) Single video processing
# ---------------------------------------------------------------------------
def process_video(row, out_root, n_frames, image_size=fp.IMAGE_SIZE,
                  threshold=fp.THRESHOLD, batch_size=16):
    """Produces face crops for one video.
    Returns (list of records, error message or None). If the video was already
    processed, reads meta.json instead (resumable)."""
    out_dir = Path(out_root) / row["split"] / row["kind"] / row["method"] / row["video_name"]
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        return meta["records"], meta.get("error")

    total = video_frame_count(row["video_path"])
    indices = sample_frame_indices(total, n_frames)
    frames, got_idx = read_frames(row["video_path"], indices)
    if not frames:
        return [], "could not read video"

    boxes_list, probs_list = fp.detect_faces_batch(frames, batch_size=batch_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    records, prev_box = [], None
    for frame, idx, boxes, probs in zip(frames, got_idx, boxes_list, probs_list):
        box, prob = fp.select_tracked_face(boxes, probs, prev_box, threshold)
        if box is None:
            continue
        out = fp.crop_face(frame, box, image_size)
        if out is None:
            continue
        face, expanded = out
        prev_box = box

        img_path = out_dir / f"{idx:04d}.png"
        face.save(img_path)
        records.append(dict(
            split=row["split"], label=int(row["label"]), kind=row["kind"],
            method=row["method"], video_name=row["video_name"],
            frame_idx=int(idx), det_prob=round(prob, 4),
            x1=expanded[0], y1=expanded[1], x2=expanded[2], y2=expanded[3],
            path=str(img_path.relative_to(out_root)),
        ))

    error = None if records else "no reliable face found"
    with open(meta_path, "w") as f:
        json.dump({"total_frames": total, "sampled": len(frames),
                   "saved": len(records), "error": error,
                   "records": records}, f)
    return records, error


def prepare_dataset(video_df, out_root, frames_per_video, **kwargs):
    """Processes the whole video list; writes metadata.csv and failures.csv.
    frames_per_video: e.g. {"real": 32, "fake": 8} (for class balance)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    todo = video_df[video_df["exists"]].reset_index(drop=True)

    all_records, failures = [], []
    for _, row in tqdm(todo.iterrows(), total=len(todo), desc="Videos"):
        try:
            recs, err = process_video(row, out_root, frames_per_video[row["kind"]], **kwargs)
        except Exception as e:                       # one bad video must not stop the run
            recs, err = [], f"exception: {e}"
        all_records.extend(recs)
        if err:
            failures.append(dict(split=row["split"], method=row["method"],
                                 video_name=row["video_name"], error=err))

    meta = pd.DataFrame(all_records)
    meta.to_csv(out_root / "metadata.csv", index=False)
    pd.DataFrame(failures, columns=["split", "method", "video_name", "error"]).to_csv(
        out_root / "failures.csv", index=False)
    return meta, pd.DataFrame(failures)


def summarize(meta):
    """Frame and video counts per split x class x method."""
    frames = meta.pivot_table(index="method", columns="split", values="path",
                              aggfunc="count", fill_value=0)
    videos = meta.groupby(["split", "method"])["video_name"].nunique().unstack(0).fillna(0).astype(int)
    by_label = meta.pivot_table(index="label", columns="split", values="path",
                                aggfunc="count", fill_value=0)
    return frames, videos, by_label


# ---------------------------------------------------------------------------
# Split-aware subset selection and download
# ---------------------------------------------------------------------------
EU2_BASE_URL = "http://kaldir.vc.in.tum.de/faceforensics/v3/"


def select_pairs(splits, n_pairs):
    """Keeps the FIRST n pairs of each split (deterministic).
    A larger n later is always a superset, so finished work is reused.
    n_pairs: e.g. {"train": 180, "val": 70, "test": 70}; None = all pairs."""
    out = {}
    for s, pairs in splits.items():
        n = n_pairs.get(s) if n_pairs else None
        out[s] = pairs if n is None else pairs[:n]
    return out


def _download_one(url, out_path):
    import tempfile
    import urllib.request
    out_path = Path(out_path)
    if out_path.is_file():
        return "skipped"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh, tmp = tempfile.mkstemp(dir=out_path.parent, suffix=".part")
    os.close(fh)
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, out_path)              # atomic: no half-written .mp4
        return "downloaded"
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return f"error: {e}"


def download_videos(video_df, ffpp_root, base_url=EU2_BASE_URL, workers=4):
    """Downloads every video in video_df that is not on disk yet.
    URL layout is the same as faceforensics_download_v4.py:
        {base_url}{dataset_path}/{compression}/videos/{name}.mp4
    Returns a DataFrame with the status of each video."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(ffpp_root)
    jobs = []
    for p in video_df["video_path"]:
        rel = Path(p).relative_to(root).as_posix()
        jobs.append((base_url + rel, p))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        statuses = list(tqdm(ex.map(lambda j: _download_one(*j), jobs),
                             total=len(jobs), desc="Download"))

    result = video_df[["split", "method", "video_name"]].copy()
    result["status"] = statuses
    return result
