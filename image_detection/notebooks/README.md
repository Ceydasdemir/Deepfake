# Image detection notebooks

01 and 02 contain initial experiments; 03 prepares the FF++ face-crop dataset; 04 trains and evaluates Xception; 05 is the standalone demonstration and report-figure export notebook.

All committed notebooks have cleared execution outputs to avoid redistributing FaceForensics++ images or other uploaded images. Keep executed copies privately for the report and demo. Notebook 05's optional final figure export cell requires the executed private copy of notebook 03, not this cleared copy.

Notebook 03 requires the user to personally obtain dataset access and accept the dataset terms before setting the agreement flag. Notebook 04 uses the final full-training settings (`QUICK_TEST = False`, `NUM_WORKERS = 0`).

## 06 – Image XAI demo

[06_Image_XAI_Demo.ipynb](06_Image_XAI_Demo.ipynb) compares Grad-CAM and HiResCAM at Xception’s `block11` for the FaceSwap example in Figure 3.8b. The heatmaps show which regions support the FAKE prediction.

1. Place the trusted team checkpoint `xception_best.pth`, `ffpp_crops_c23.zip` and the matching `metadata.csv` together in `MyDrive/ceydaxai/`.
2. Open notebook 06 in Google Colab, select **Runtime → Run all** and allow Google Drive access. If prompted, enter the full path to the folder containing the three files.
3. Section 3 shows the face crop, both heatmaps, the HiResCAM overlay and the masked image. Section 4 compares the FAKE scores.

The test masks the top 20% of pixels ranked by HiResCAM, excluding padding. It reports `PASS` if the FAKE score falls below both the original score and the mean score for ten shifted copies of the mask. This tests the explanation for one image. The notebook includes method references and links to the team code.
