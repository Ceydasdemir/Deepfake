# Web Interface

Streamlit interface of the deepfake detection system. Requirements: FR7, FR8, FR10 to FR13, NFR8, NFR9, SC8.

It uses `image_detection/src` (Emine Eda Çelik) and `video_detection/src` (Aysu Temizer) as they are and does
not change those files.

## Quick start (macOS, Linux)

```bash
bash web_ui/start.sh          # real model
bash web_ui/start.sh --demo   # demo mode, see below
```

The first run installs everything and takes a few minutes. The script looks for `xception_best.pth` in
`web_ui/models/` and then in `~/Downloads`. The steps below do the same by hand.

## Setup

Python 3.10 or newer. Run the commands from the repository root.

```bash
python3 -m venv web_ui/.venv
source web_ui/.venv/bin/activate          # Windows: web_ui\.venv\Scripts\activate
pip install -r web_ui/requirements.txt
pip install --no-deps facenet-pytorch==2.6.0
```

Get the Xception source code of DeepfakeBench, at the commit used for training:

```bash
git init web_ui/models/DeepfakeBench
git -C web_ui/models/DeepfakeBench fetch --depth 1 https://github.com/SCLBD/DeepfakeBench.git f188b1c105465e2e5377eb536a95022ae0e4522d
git -C web_ui/models/DeepfakeBench checkout FETCH_HEAD
```

Copy the trained model from the team's private storage
(`deepfake_project/checkpoints/baseline_seed1024/xception_best.pth`) to `web_ui/models/xception_best.pth`.
`web_ui/models/` is ignored by git; do not commit model files.

Other locations can be set with the environment variables `DFB_REPO` and `DETECTOR_CHECKPOINT`.

## Run

```bash
cd web_ui
streamlit run app.py
```

The page opens at http://localhost:8501.

### Demo mode

Shows the interface without the trained model. **The scores are placeholders** (they follow the brightness of the
face), and every screen says so. Do not report them as results.

```bash
cd web_ui
DEEPFAKE_UI_DEMO=1 streamlit run app.py                      # macOS, Linux
$env:DEEPFAKE_UI_DEMO=1; streamlit run app.py                # Windows PowerShell
```

## Screens

1. **Upload:** JPG, JPEG or PNG up to 10 MB, or MP4 up to 30 seconds and 100 MB. Other files are rejected with a reason.
2. **Analysis:** file validation, face detection, deepfake analysis, completed.
3. **Results:** Real, Fake or Inconclusive with the fake score and a notice that the result is not proof.
   - Image: face box and heatmap, with a slider that fades the heatmap out.
   - Video: the score of each analysed frame over time and the five frames with the highest scores, with a face box.

The start page also has one-click examples, one of them without a face (see `examples/README.md`), and an
"Accuracy" page with the test results, read from `image_detection/results`.
The heatmap explains the decision that is shown: on a likely real photo it marks what spoke for real.
Results can be saved as a PDF.

## Files

| File | What it does |
|---|---|
| `app.py` | The three screens |
| `backend.py` | Model loading, validation, analysis, error messages, background job |
| `accuracy_page.py` | The page with the test results of the image model |
| `heatmap_view.py` | The heatmap with its slider |
| `report.py` | The PDF of a result |
| `examples/` | Files that can be analysed with one click |
| `demo_model.py` | Placeholder model for the demo mode and the tests |

Where the other modules connect:

- **Image XAI:** the heatmap comes from `image_detection/src/image_xai.py` (HiResCAM, Ceyda Daşdemir). For an
  inconclusive score both of its maps can be shown. Without that file, a plain Grad-CAM heatmap is shown.
- **Temporal model:** pass `temporal_model=` and `sampling="clips"` to `vp.analyze_video` in `backend.analyze_video`.
- **Video XAI:** the crops of the five frames are in `result["faces"]`, at the positions in `result["top_frames"]`.

## Tests

```bash
pip install pytest
pytest web_ui/tests
```

Run them separately from `video_detection/tests`, which replaces the face detector with a stub.
