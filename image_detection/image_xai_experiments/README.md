# Image XAI experiments

The semester report compares explanations for a frozen Xception detector. The application uses HiResCAM at block11. These experiments run separately from the image prediction API.

## Running a study

Use the detector environment from the parent directory with Python 3.10+, PyTorch, torchvision, NumPy, pandas, Pillow, OpenCV, SciPy and tqdm. Install `grad-cam==1.5.5` for the ROAD control and dlib for SBI. Use [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench/tree/f188b1c105465e2e5377eb536a95022ae0e4522d) at the team revision. Run the following commands here after setting DATA and BENCH to the two private directories.

```bash
python run.py cam "$DATA" "$BENCH"
python run.py controls "$DATA" "$BENCH"
python run.py sbi "$DATA" "$BENCH"
python run.py pairs "$DATA" "$BENCH"
python -m unittest -v
```

The last command uses synthetic inputs and requires no dataset, checkpoint or GPU. Each study prints aggregate results. The historical CSV remains unchanged.

Keep the trusted team checkpoint `xception_best.pth`, `metadata.csv` and `ffpp_crops_c23.zip` outside the repository in DATA. Use the official FF++ c23 splits and the team's 256 × 256 crops. The metadata fields are split, label, method, path, video_name, frame_idx and the four box coordinates x1, y1, x2 and y2. SBI also needs the [81-point predictor](https://github.com/codeniko/shape_predictor_81_face_landmarks) in DATA. Respect the source licences and data access conditions.

For the original real-image order, place the private `perturbation_bias_results.csv` in DATA. Only its path column is read. Otherwise a new seeded sample is used and real-image and SBI scores may differ. Do not commit the manifest, media, labels, checkpoints or raw outputs.

## Protocol and results

[results_summary.csv](results_summary.csv) contains aggregate measurements from the original Colab runs. Rates are fractions. This is a cleaned implementation for rerunning the studies. The original environment, real sample order and numerical details can affect results.

- **CAM.** Use one frame from each of 50 distinct test videos per manipulation method. Keep incorrect predictions. Compare the FAKE logit maps at the final layer and block11, plus Grad-CAM at block2 and block12. Replace the highest-ranked 20% of valid pixels with normalized grey. A pass requires a positive probability drop larger than the mean drop for ten circular shifts. Ties and unusable maps fail. HiResCAM at block11 passed 130/200 (65%), below the 70% target. Selection and evaluation used the same images. This is an exploratory comparison.
- **Controls.** Compare grey, Gaussian blur and ROAD-based imputation at the final layer. The shifted-mask rule is specific to this project. The logit margin is diagnostic. Check random edits on real images, spatial concentration and sensitivity to replacing padding with the nearest edge pixels.
- **SBI.** Adapt Algorithm 1 of Shiohara and Yamasaki to existing crops using landmark hulls, geometry, elastic deformation and smoothing. Compare the top 20% FAKE mask with the blend weights at half their peak. Average per-image IoU over 100 distinct videos. Flat maps score zero. Mean IoU was 0.3382, above 0.30. An equal-area centre mask scored 0.4993 and performed better on all 100 crops. The result does not establish localization beyond face position.
- **Pairs.** Align matched base frames, estimate changed pixels from smoothed RGB differences and measure pixel ROC AUC on the top 20% change region. The original analysis retained 1,018 complete pairs. This runner uses the final feature layer and translation refinement. The archived pair summaries do not identify all original settings. These proxy masks and the SBI reference masks answer different questions.

## Methods

[Grad-CAM](https://arxiv.org/abs/1610.02391) · [Grad-CAM++](https://arxiv.org/abs/1710.11063) · [LayerCAM](https://doi.org/10.1109/TIP.2021.3089943) · [HiResCAM](https://arxiv.org/abs/2011.08891) · [CAM implementations](https://github.com/jacobgil/pytorch-grad-cam) · [Meaningful perturbation](https://arxiv.org/abs/1704.03296) · [ROAD](https://proceedings.mlr.press/v162/rong22a.html) · [Self-Blended Images](https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf)
