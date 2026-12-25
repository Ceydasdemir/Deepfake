# Image XAI integration

The module lives beside detector_api.py and face_preprocessing.py in image_detection/src. Use the existing Xception environment with PyTorch, torchvision, Pillow, facenet-pytorch, OpenCV and NumPy. No extra CAM library is required. The team checkout used for the Colab check is 6fb803214e9d0d1573d916175ba99ab38423535b.

## Application call

From image_detection/src, use an RGB PIL image and load the trusted checkpoint once with api.load_detector.

```python
from image_xai import predict_image_xai

result = predict_image_xai(det, image)
if result is None:
    print("No reliable face detected.")
else:
    print(result["label"], result["p_fake"], result["box"])
    for target, view in result["maps"].items():
        if view is None:
            print(target, "No usable heatmap.")
        else:
            view["overlay"].save(target + "_overlay.png")
```

If the application already has a prediction, use explain(det, prediction) instead. This avoids duplicate face detection. The wrapper preserves the API label under detector_label and uses label for the project display. P(fake) at or below 0.40 gives REAL and at or above 0.60 gives FAKE. Intermediate scores give two separate maps. The overlay matches the returned 256 by 256 face crop. The box uses original image coordinates. Convert PIL images and arrays before JSON serialization. Serialize concurrent calls on the same detector because the hook is temporary.

HiResCAM multiplies the block11 output by local class gradients, sums across channels and applies ReLU. See https://arxiv.org/abs/2011.08891. Highlights describe model support for a class. They do not identify exact manipulation boundaries.

## Checks

Run from the repository root with a clear frontal image.

```bash
python image_detection/tests/test_image_xai.py /path/to/face.png
```

This checks the team API and MTCNN with a small deterministic classifier. It exercises three display branches, blank input, flat maps, dimensions and cleanup of the temporary hook.

## Trained checkpoint

The Colab integration check passed on a full photo, a blank image and three stored crops. The crops exercised the REAL, INCONCLUSIVE and FAKE branches. All expected maps were present. No weights or sample images are included.

On 200 manipulated FF++ c23 test crops, HiResCAM at block11 passed the grey masking test on 130 (65%). The test required a positive FAKE probability drop after masking the highest 20% of valid pixels and a larger drop than the mean of ten shifted masks. The project target was 140 (70%). This exploratory comparison used the same crops for method selection. It does not measure classification accuracy.
