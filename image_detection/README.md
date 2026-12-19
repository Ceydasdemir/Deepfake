# Explainable and Adaptive Deepfake Detection for Image and Video Authenticity Verification

Başkent University · Department of Computer Engineering · BİL493 / BİL494 Graduation Project
Team: Emine Eda Çelik · Ceyda Daşdemir · Aysu Temizer · Supervisor: Asst. Prof. Dr. Didem Ölçer

This repository holds the code of the image deepfake detector and the face detection, localization and
tracking module (Semester 1). The XAI, video and adaptive learning modules are added by the team.

## Repository structure

```
src/
  face_preprocessing.py   MTCNN face detection, 15 % margin, 256x256 crop, [-1, 1] normalization, IoU face tracking
  ffpp_dataset_prep.py    FaceForensics++ splits, identity leakage check, download, frame sampling, face-crop dataset
  train_utils.py          data loaders and augmentation, DeepfakeBench Xception, training loop, metrics, checkpoints
  detector_api.py         inference API: image and video prediction, REAL / FAKE / INCONCLUSIVE, Grad-CAM target layer
notebooks/
  01_Face_Detection_Preprocessing.ipynb   first face detection experiments
  02_Xception_Baseline_Model.ipynb        DeepfakeBench Xception set-up, ImageNet-initialized weights
  03_FFpp_Dataset_Preparation.ipynb       full FF++ c23 face-crop dataset (Google Colab)
  04_Xception_Training_Evaluation.ipynb   training, test, demo, inference time, inconclusive band (Google Colab)
docs/
  XAI_integration.md      how the Grad-CAM module uses detector_api.py
results/                  metrics, per-method results and training history of the baseline (CSV / JSON)
```

## Pipeline

1. **Face detection and preprocessing** (`face_preprocessing.py`): MTCNN (confidence ≥ 0.90), box enlarged by
   15 % per side, square 256 × 256 crop without distortion, normalization to [−1, 1]. In videos the same person is
   followed with an IoU rule (IoU ≥ 0.3). Inputs without a reliable face are rejected.
2. **Dataset** (`ffpp_dataset_prep.py`, notebook 03): FaceForensics++ c23, official splits (720 / 140 / 140 real
   videos), 32 frames per real video and 8 per fake video → 63,978 balanced face crops.
3. **Model** (`train_utils.py`, notebook 04): DeepfakeBench Xception (commit `f188b1c`), ImageNet initialization,
   Adam (lr 2e-4), batch 32, 10 epochs, flip / blur / colour / JPEG augmentation, best epoch by validation AUC.
4. **Inference** (`detector_api.py`): `predict_image`, `predict_video`, `decide` (P(fake) in [0.40, 0.60) → INCONCLUSIVE).

## Results on the FF++ c23 test split

| Level | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Frame | 0.9319 | 0.9384 | 0.9246 | 0.9314 | 0.9790 |
| Video | 0.9543 | 0.9944 | 0.9482 | 0.9707 | 0.9895 |

| Method | Frame AUC | Video AUC | Fake recall |
|---|---|---|---|
| Deepfakes | 0.9850 | 0.9968 | 0.9455 |
| Face2Face | 0.9872 | 0.9942 | 0.9473 |
| FaceSwap | 0.9899 | 0.9941 | 0.9714 |
| NeuralTextures | 0.9540 | 0.9730 | 0.8339 |

Inference time on a Colab T4 GPU: 47 ms per image (face detection 39 ms + classification 8 ms).
Face detection rate on the sampled frames: 99.97 %.

## How to run (Google Colab)

1. Put the files of `src/` into `MyDrive/deepfake_project/` on Google Drive.
2. Run notebook 03 once: it downloads FF++ c23 (you must accept the FaceForensics++ terms of use yourself and
   set `I_AGREE_TO_FFPP_TOS = True`) and saves `data/ffpp_crops_c23.zip` to Drive.
3. Run notebook 04 on a GPU runtime with `QUICK_TEST = False`. Checkpoints and results are saved under
   `checkpoints/baseline_seed1024/` on Drive.

On Colab, install facenet-pytorch with `pip install facenet-pytorch --no-deps` so that it does not replace the
installed PyTorch version.

## Data and model files are not in this repository

- **FaceForensics++** may not be redistributed. Request access from the dataset authors and agree to their terms.
- **Checkpoints** (`xception_initialized.pth`, `xception_best.pth`, about 85 MB each) are shared inside the team
  on Google Drive.

## References

- Rössler et al., FaceForensics++: Learning to Detect Manipulated Facial Images, ICCV 2019
- Zhang et al., Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks, IEEE SPL 2016
- Chollet, Xception: Deep Learning with Depthwise Separable Convolutions, CVPR 2017
- Yan et al., DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection, NeurIPS Datasets and Benchmarks 2023
- facenet-pytorch: https://github.com/timesler/facenet-pytorch · DeepfakeBench: https://github.com/SCLBD/DeepfakeBench
