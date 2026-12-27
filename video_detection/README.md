# Video Detection and Temporal Analysis

Owner: Aysu Temizer · Requirements: FR2 (video detection), FR3 (temporal analysis), SC5 (top-5 frames),
NFR1 / NFR4 · Report Section 2.3

This module builds on `image_detection/src` (Emine Eda Çelik) and does **not** change those files. It imports
`face_preprocessing.py`, `detector_api.py`, `ffpp_dataset_prep.py` and `train_utils.py` as they are.

## Files

```
src/
  video_pipeline.py   validation (C9) -> frame sampling -> MTCNN + IoU tracking -> Xception frame scores
                      -> video score (frame average, or a temporal model) -> top-5 suspicious frames
  tall.py             TALL thumbnails (2x2 grid of 4 consecutive face crops) + TemporalModel wrapper (skeleton)
  evaluate_video.py   full-pipeline evaluation on the FF++ c23 test split, resumable CSV, per-method metrics
notebooks/
  05_Video_Baseline_Evaluation.ipynb   Colab: frame-averaging baseline on the test split
tests/
  test_video_pipeline.py   CPU tests with a stub MTCNN and a fake detector (no data or weights needed)
```

## Use

```python
import detector_api as api
import video_pipeline as vp

det = api.load_detector(DFB_REPO, "xception_best.pth")
try:
    r = vp.analyze_video(det, "clip.mp4")
except vp.VideoError as e:          # FR13: bad_format, too_large, too_long, unreadable, no_face
    print(e.code, e)
else:
    r["label"], r["p_fake"]          # REAL / FAKE / INCONCLUSIVE, video score
    r["frame_p_fake"], r["timestamps"]
    r["top_frames"]                  # [{rank, pos, frame_index, time_s, p_fake}, ...] for video XAI
    r["faces"][r["top_frames"][0]["pos"]]   # 256x256 crop of the most suspicious frame
    r["warnings"]                    # e.g. tracking_lost with the frame indices
```

`progress=callback(stage, info)` reports the stages (validation, sampling, tracking, scoring, temporal, done) for
the interface (FR10).

### Adding the temporal model

Any object with `name` and `predict(crops, frame_index) -> P(fake)` can be passed as `temporal_model`. Its output
becomes the video score; the frame-average score is still returned as `p_fake_baseline`, so both can be compared on
the same videos. TALL needs consecutive frames, so use `sampling="clips"` (8 clips x 4 consecutive frames = 32 frames):

```python
import tall
r = vp.analyze_video(det, "clip.mp4", temporal_model=tall.TALLModel(classifier), sampling="clips")
```

## Difference from the video AUC in image_detection/results

That number averages the stored training-style crops (32 frames per real video, 8 per fake video). Notebook 05 runs
every test video through the full pipeline with 32 frames, which is what the system does at run time. This is the
baseline the temporal model has to beat.

## Tests

```
pip install torch torchvision opencv-python numpy pandas scikit-learn pillow pytest facenet-pytorch
pytest video_detection/tests
```
