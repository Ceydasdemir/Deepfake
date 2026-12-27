"""
evaluate_video.py

Video-level evaluation of the pipeline on the official FF++ c23 test split (report Table 2.7).

The image notebook 04 already reports a video-level AUC, but it averages the *stored crops*
(32 frames per real video, 8 per fake video). Here every test video goes through the full
pipeline (decode -> 32 frames -> MTCNN + tracking -> Xception), which is what the system does at
run time. This gives the frame-averaging baseline that the temporal model must beat.

Results are appended to a CSV after every video, so a Colab disconnect loses nothing: running
again skips the videos that are already done.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train_utils as tu
import video_pipeline as vp

COLUMNS = ["method", "video_name", "label", "prob", "prob_baseline", "prob_temporal",
           "frames_used", "frames_sampled", "duration_s", "frame_index", "frame_p_fake",
           "error", "seconds"]


def _read(out_csv):
    # video names such as "000" or "000_003" must stay strings
    return pd.read_csv(out_csv, dtype={"video_name": str, "method": str, "error": str})


def evaluate(det, videos: pd.DataFrame, out_csv, temporal_model=None, n_frames=vp.N_FRAMES,
             sampling="uniform", max_videos=None):
    """videos: rows of ffpp_dataset_prep.build_video_list (split == 'test', exists == True).
    FF++ videos are often longer than 30 s, so the C9 length limit is not applied here."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.is_file():
        prev = _read(out_csv)
        done = set(zip(prev["method"], prev["video_name"]))
    todo = [r for r in videos.itertuples() if (r.method, r.video_name) not in done]
    if max_videos:
        todo = todo[:max_videos]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for k, r in enumerate(todo, 1):
        t0 = time.perf_counter()
        row = dict(method=r.method, video_name=r.video_name, label=int(r.label))
        try:
            res = vp.analyze_video(det, r.video_path, temporal_model, n_frames=n_frames,
                                   sampling=sampling, validate=False, keep_faces=False)
            row.update(prob=res["p_fake"], prob_baseline=res["p_fake_baseline"],
                       prob_temporal=res["p_fake_temporal"], frames_used=res["frames_used"],
                       frames_sampled=res["frames_sampled"], duration_s=res["video_info"]["duration_s"],
                       frame_index=json.dumps(res["frame_index"]),
                       frame_p_fake=json.dumps([round(p, 5) for p in res["frame_p_fake"]]),
                       error="")
        except vp.VideoError as e:
            row.update(prob=np.nan, error=e.code)
        row["seconds"] = time.perf_counter() - t0
        pd.DataFrame([row], columns=COLUMNS).to_csv(out_csv, mode="a", header=not out_csv.is_file(), index=False)
        if k % 25 == 0 or k == len(todo):
            print(f"{k}/{len(todo)} videos, last {row['seconds']:.1f} s")
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else float("nan")
    return _read(out_csv), peak_gb


def summarize(results: pd.DataFrame, prob_col="prob", threshold=0.5):
    """Overall and per-method video-level metrics (Equations 2.6-2.10).
    Per method: that method's fakes against all real test videos."""
    ok = results[results[prob_col].notna()]
    rows = [dict(subset="all", videos=len(ok),
                 **tu.compute_metrics(ok["label"].values, ok[prob_col].values, threshold))]
    real = ok[ok["label"] == 0]
    for m in sorted(ok.loc[ok["label"] == 1, "method"].unique()):
        sub = pd.concat([real, ok[ok["method"] == m]])
        rows.append(dict(subset=m, videos=len(sub),
                         **tu.compute_metrics(sub["label"].values, sub[prob_col].values, threshold)))
    table = pd.DataFrame(rows)
    failed = results[results[prob_col].isna()]
    return table, failed["error"].value_counts().to_dict()
