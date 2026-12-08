# DefectEye: protocol (version 3)

This file holds the details that I moved out of the notebook `DefectEye_Pipeline_Final.ipynb` to keep its text short. Numbers are in `results_v3/` and in the PDF reports; this file only describes how things are done.

## 1. Data and splits

* Dataset: MVTec AD, categories carpet, grid, leather, tile, wood. The dataset folder is read-only.
* Images are converted to RGB, centre-cropped to a square and resized to 256 x 256 (bicubic). Masks are resized with nearest-neighbour interpolation.
* Only `train/good` is ever used for fitting.
  * **Fit set**: 85 % of `train/good` (seed 0). It fills the PatchCore memory bank and trains the baselines.
  * **Held-out good**: the other 15 %. Used for the thresholds and early stopping of the baselines (autoencoder, one-class models).
  * **Cross-fit folds**: all of `train/good` split into 5 folds (seed 0). Used only for the PatchCore thresholds.
* The test folders (`test/good`, `test/<defect type>`) are used only for evaluation.

## 2. PatchCore

* Frozen ImageNet WideResNet50-2, outputs of layer 2 (512 channels, 32 x 32) and layer 3 (1024 channels, 16 x 16). No weights are trained.
* 3x3 average pooling on each map (local aggregation). Layer 3 is upsampled to 32 x 32 and concatenated: one 1536-d vector per 8 x 8-pixel patch, 1024 patches per image.
* Memory bank: patch vectors of the fit set, no rotation/flip augmentation.
* Coreset: greedy k-center selection keeps 10 %. Distances for the selection use a 128-d random projection on the GPU. Raw vectors stay on the CPU in fp16.
* Score: distance to the nearest bank vector, upsampled to 256 x 256, Gaussian smoothing with sigma 4. Image score = maximum of the map.

### Three operating points

| name | features | coreset | image size | status |
|---|---|---|---|---|
| Accurate | layers 2 + 3, 1536-d | 10 % | 256 | main model since v2 |
| Balanced | layer 2 only, 512-d | 10 % | 256 | added after seeing the v1/v2 ablation (not pre-registered) |
| Fast (fast-256) | layers 2 + 3 pooled to 128-d | 1 % | 256 | fixed in v1 before its results were seen |

fast-192 (as Fast, image size 192) is reported as a second fast option.

## 3. Thresholds

* **Cross-fitting.** For each of the 5 folds a bank is built from the other four folds and scores the left-out fold. Every good training image gets a score from a bank that never contained it.
* **Rules (fixed in v2):** mean + 3 std, 99th percentile (p99), maximum (max), maximum x 1.05. No new rule was added in v3.
* **Two modes.**
  * **Strict** = max. Few false alarms, more missed defects. Suits a line where a false alarm is costly.
  * **Sensitive** = p99. Fewer missed defects, more false alarms. Suits a line where a missed defect is costly.
  * Both rules were pre-registered in v2. Presenting them as two modes, and p99 as the Sensitive mode, was decided after seeing v2 test results (not pre-registered). No mode is declared the winner from test numbers.
* The mode changes only the GOOD / DEFECT verdict. Outlines and defect-type crops always use the Strict image threshold.
* **Outline thresholds (fixed in v2):** the image threshold (default), and the 99.9th and 99.99th percentile of good pixel scores. The oracle IoU uses a threshold chosen on test masks and is only an optimistic upper bound.
* **Fragility analysis** (train/good only): the five highest cross-fitted good scores per category, and the Strict threshold with the top image left out. Rule fixed before running: the Strict threshold "depends on one image" when leaving that image out lowers it by more than 5 %. No image is removed from any model.

## 4. Trained deep models

* **Autoencoder**: five stride-2 convolutions to an 8 x 8 x 64 bottleneck and a mirrored decoder. Loss (1 - SSIM) + 10 x MSE, Adam, mixed precision, early stopping on the held-out good loss. Threshold: mean + 3 std of held-out good scores. It is reused from v1, where it was trained with rotation/flip augmentation.
* **ResNet18 type classifier**: ImageNet weights, all layers fine-tuned, 224 x 224 crops, random resized crop, flips, quarter turns, colour jitter, class-weighted cross-entropy with label smoothing, AdamW, one-cycle schedule, 30 epochs fixed. The evaluation fold never stops training or picks a model. Reused from v2.

## 5. Classical machine learning

### Feature sets

| set | content | values |
|---|---|---|
| old handcrafted (v2) | LBP (2 radii), HOG (16-px cells), RGB histogram, GLCM (2 distances), intensity mean/std | 670 |
| hand-v2 | LBP (radii 1, 2, 3), Gabor bank (4 orientations x 3 wavelengths, mean and std), GLCM (4 distances), HOG (32-px cells), RGB + HSV histograms, 7 intensity statistics, edge density | 359 |
| CNN features | average of the image's 1024 PatchCore patch vectors | 1536 |

Defect crops get five extra region-shape numbers for the two handcrafted sets. hand-v2 uses no neural network. Its feature list was written into `PROGRESS.md` before any hand-v2 result existed and was not changed afterwards. It was added after seeing v2 results (not pre-registered).

### Detection

* One-class SVM (RBF, nu 0.05), Isolation Forest (300 trees), kNN distance (k = 5): fitted on the fit set only, on standardised features reduced by PCA to 99 % of the variance. Threshold: mean + 3 std of held-out good scores.
* Supervised SVM and Random Forest: they need labelled defects, which exist only in test folders. They are scored out-of-fold: 5 folds over the test images, training on the fit set plus four test folds.

### Defect type

* Crops: the predicted crop is the bounding box of the PatchCore outline (Strict threshold); the ground-truth crop comes from the mask and is used for training and analysis only.
* 5-fold stratified cross-validation over the defective test images. Both crops of an image are in the same fold. All models use the same folds.
* Models: kNN, SVM, Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`), Logistic Regression.
* Scaling and PCA are inside each pipeline, so they are fitted on the training folds only. A small grid search with 3-fold inner cross-validation, grouped by image, runs inside the training folds.
* The "best classical model" is picked by accuracy on the same folds it is reported on, so that number is optimistic.

## 6. Experiments

1. Main PatchCore result (Accurate, Strict mode).
2. Detectors that never see a defect: PatchCore, autoencoder, one-class models on three feature sets.
3. Leave one defect type out: supervised models train on good images plus all other types and are tested on the unseen type plus all good test images.
4. Defect-type classification: classical models against the fine-tuned ResNet18.
5. Speed/accuracy trade-off and ablations: reused from v1. Only the "no augmentation" row is the Accurate model; all other rows were measured with augmentation on.

## 7. Metrics

* Image level: AUROC and average precision (threshold-free); recall, specificity, precision, F1, MCC at a threshold; stratified bootstrap 95 % intervals (2000 resamples) for PatchCore.
* Pixel level: pixel AUROC, pixel AP, AU-PRO (MVTec definition, false-positive rate up to 0.3), IoU and Dice of the outline.
* Speed: one image at a time, from the resized image to the final score map, file reading excluded, first two calls discarded. CPU: ONNX Runtime with 2 threads. On Windows the process is opted out of power throttling. All operating points are timed in the same session.

## 8. Leakage rules (asserted in the notebook)

* Every cross-fit bank is disjoint from the fold it scores, for every operating point.
* The final bank holds only fit-set images of `train/good`.
* `train/good` and the test images are disjoint.
* Type classifiers: no evaluation image is in the training part of its fold; scalers and PCA are fitted inside the pipeline on training data.

## 9. What is reused and what is new in version 3

* Reused from v2: Accurate and Fast models (banks, scores, cross-fitted scores, ONNX files), crops and folds, ResNet18, kNN/SVM/RF on old handcrafted and CNN features, Experiment 3 rows of v2, PyTorch speed.
* Reused from v1: the autoencoder (trained with augmentation), old global features, Experiment 5.
* New in v3: the Balanced operating point, the two-mode tables, the fragility analysis, hand-v2 features and all models on them, Gradient Boosting and Logistic Regression, ONNX timing of all operating points in one session.

## 10. Own photos: checklist

* Fixed camera on a stand, fixed distance, same resolution.
* Same lamp in the same position; lock exposure and white balance.
* Only defect-free surfaces in `train/good` (30 to 200 photos).
* Keep some good photos apart in `test/good`.
* A change in lighting looks like a defect to the model. Cell B of section S9 warns when brightness or contrast is far from the training photos.
