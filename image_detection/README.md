# Explainable and Adaptive Deepfake Detection for Image and Video Authenticity Verification

Başkent University · Department of Computer Engineering · BİL493 / BİL494 Graduation Project

Team: Emine Eda Çelik · Ceyda Daşdemir · Aysu Temizer  
Supervisor: Asst. Prof. Dr. Didem Ölçer

This folder contains the Semester 1 image deepfake detection baseline, face detection, localization and tracking module. The image XAI, temporal video detection and adaptive learning modules are developed by the team.

## Repository structure

```text
src/
  face_preprocessing.py
  ffpp_dataset_prep.py
  train_utils.py
  detector_api.py
notebooks/
  01_Face_Detection_Preprocessing.ipynb
  02_Xception_Baseline_Model.ipynb
  03_FFpp_Dataset_Preparation.ipynb
  04_Xception_Training_Evaluation.ipynb
  05_Image_Detection_Demo.ipynb
docs/
  XAI_integration.md
results/
  config.json
  history.csv
  nfr4_inconclusive.json
  test_metrics.csv
  test_per_method.csv
requirements.txt
```

## Pipeline

1. Face detection and preprocessing: MTCNN (confidence threshold 0.90), 15% margin per side, aspect-ratio-preserving padding to 256 × 256, normalization to [−1, 1]. IoU-based tracking follows a selected face across sampled frames (IoU threshold 0.3). Images without a reliable face are rejected.
2. Dataset: FaceForensics++ c23, official train/validation/test splits (720/140/140 real videos). Sampling 32 frames per real video and 8 per fake video produced 63,978 valid crops from 4,999 of 5,000 videos (64,000 planned frames). The crop success rate was 99.97%; it is not annotated face detection recall.
3. Model: DeepfakeBench Xception (commit `f188b1c105465e2e5377eb536a95022ae0e4522d`), ImageNet initialization, Adam (learning rate 0.0002), batch size 32, 10 epochs, training augmentation and best checkpoint selected by validation frame-level AUC (0.9791).
4. Inference: `detector_api.py` exposes image/video prediction and the uncertainty decision rule. Notebook 05 provides a standalone image demonstration, including face localization, input validation and REAL / FAKE / INCONCLUSIVE outputs (fake score below 0.40, at least 0.60, or in [0.40, 0.60), respectively). Scores are model predictions, not proof of manipulation.

## Results on the FF++ c23 test split

Binary classification at threshold 0.5:

| Level | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Frame | 0.9319 | 0.9384 | 0.9246 | 0.9314 | 0.9790 |
| Video (frame-score average) | 0.9543 | 0.9944 | 0.9482 | 0.9707 | 0.9895 |

| Method | Frame AUC | Video AUC | Fake recall |
|---|---:|---:|---:|
| Deepfakes | 0.9850 | 0.9968 | 0.9455 |
| Face2Face | 0.9872 | 0.9942 | 0.9473 |
| FaceSwap | 0.9899 | 0.9941 | 0.9714 |
| NeuralTextures | 0.9540 | 0.9730 | 0.8339 |

The video-level result is a frame-averaging baseline, not a separately trained temporal model.

With the inconclusive interval enabled, 158 of 8,959 test crops (1.76%) were marked inconclusive. Accuracy on the remaining crops was 93.85%.

Mean image inference time was 92 ms on a Colab NVIDIA Tesla T4 GPU, measured on two selected demonstration images with ten timed runs per image after warm-up. These are dataset-specific results; cross-dataset generalization and robustness remain future work.

## How to run (Google Colab)

- Place the Python modules from `src/` in `MyDrive/deepfake_project/`.
- Use notebooks 01 and 02 for the initial preprocessing and model setup experiments; notebook 02 produces the initial Xception checkpoint.
- Notebook 03 prepares the FF++ c23 crop dataset. Obtain authorized dataset access first, read and accept its terms personally, then set `I_AGREE_TO_FFPP_TOS = True` in your own notebook.
- Notebook 04 trains/evaluates the baseline with `QUICK_TEST = False` and `NUM_WORKERS = 0`; it saves results and checkpoints to Google Drive.
- Notebook 05 loads the saved checkpoint without retraining and supports CPU or GPU inference. It requires `face_preprocessing.py`, `train_utils.py`, `xception_initialized.pth` and `checkpoints/baseline_seed1024/xception_best.pth` in the project directory. The two optional example images are kept privately in `demo_images/`. User-uploaded JPEG/PNG images can be classified independently of those example images.
- Notebook 05 also has optional report figure export cells. The final cell uses saved PNG outputs from the private, executed copy of notebook 03. It will not recover figures from the output-cleared public copy.

On Colab the notebooks use `pip install facenet-pytorch --no-deps` to avoid replacing the installed PyTorch environment.

## Data and model files

FaceForensics++ data, face crops, demonstration images, and model checkpoints are not included in this public repository. Request dataset access from its authors and follow the terms. Authorized team members keep the necessary data and checkpoints in their private project storage. Public notebooks have cleared outputs.

## References

- Rössler et al., FaceForensics++: Learning to Detect Manipulated Facial Images, ICCV 2019.
- Zhang et al., Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks, IEEE SPL 2016.
- Chollet, Xception: Deep Learning with Depthwise Separable Convolutions, CVPR 2017.
- Yan et al., DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection, NeurIPS Datasets and Benchmarks 2023.
- [facenet-pytorch](https://github.com/timesler/facenet-pytorch) · [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench).
