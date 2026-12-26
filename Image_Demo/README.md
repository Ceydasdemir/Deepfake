# Image demo

1. Extract the ZIP and open Image_Demo. Use Python 3.11 and Git.
2. Place the trusted team checkpoint `xception_best.pth` beside `Run_Demo.py`.
3. Run `python Run_Demo.py` and open http://127.0.0.1:8506.

The first run downloads DeepfakeBench and installs packages in ~/DeepfakeImageReview.

## Folders

- image_detection/src contains Xception, face preprocessing, HiResCAM and face region descriptions.
- image_detection/tests contains the region and prediction checks.
- image_detection/results contains the metrics for the Accuracy page.
- web_ui contains the interface, PDF export, static files and examples.
- video_detection/src contains the video module imported by the shared interface.

## Optional checks

Copy the private *_example.png files to web_ui/examples/real and web_ui/examples/fake by ground truth. Create the fake folder if needed. Run `python Run_Demo.py --check`. Keep weights and private images out of Git.
