# Image demo

Run the Xception image detector with HiResCAM explanations, face region descriptions and PDF export. This folder contains the integrated copies of the team code. No other branch or previous demo installation is needed.

## Start

1. Download and extract the review branch ZIP. Open Image_Demo.
2. Install Python 3.11 and Git if needed. Place the trusted team checkpoint `xception_best.pth` next to `Run_Demo.py`. Keep the checkpoint private.
3. Open a terminal in this folder and run `python Run_Demo.py`. The first start needs internet for the pinned DeepfakeBench source and Python packages. The launcher uses a separate environment under ~/DeepfakeImageReview.
4. Open http://127.0.0.1:8506 and try the astronaut and no-face examples. Upload an image to see the score, heatmap and PDF. For an inconclusive result, switch between Real and Fake.

## Optional team checks

Copy the private demo PNGs into private_examples/real and private_examples/fake. Keep the original *_example.png names. Run `python Run_Demo.py --check` to compare predictions with the detector API and check the number of forward passes. The private images and model weights are excluded from this repository.

## Review

- face_preprocessing.py returns five landmarks with the detected face.
- image_xai.py computes the score and HiResCAM maps from Xception block11. face_regions.py describes the strongest visible point. This is an approximate location, not proof of manipulation.
- backend.py, app.py, heatmap_view.py and report.py display results and export the report.
- The shared interface imports video_pipeline.py. The team demo and checks cover images only.
