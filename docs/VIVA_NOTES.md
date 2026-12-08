# DefectEye: viva notes (version 3)

Written for me, in plain English. Every measured number below is read from `results_v3/` by `tools/final/make_notes.py` and checked by an assert. The last six questions were added in the final cleanup round.
Open `DefectEye_Pipeline_Final.ipynb` next to this file; `docs/protocol.md` has the full protocol.

## The three numbers to remember

* Detection (Accurate): image AUROC 0.992, pixel AUROC 0.972.
* Strict mode: specificity 0.954, recall 0.910 (6 false alarms of 133, 31 missed defects of 382). Sensitive mode: specificity 0.842, recall 0.972 (21 false alarms, 9 missed defects).
* Speed on 2 CPU threads: Accurate 2.72 FPS (NOT MET), Balanced 6.71 FPS (MET), Fast 10.43 FPS (MET).

## What each notebook section does

### S0 Setup [SHARED]
Imports, all settings in one place, seeds, cache folders. Results of earlier runs whose inputs did not change are copied instead of recomputed. Windows power throttling is switched off for the notebook process so CPU timings are fair.

### S1 Data [SHARED]
Loads the 5 MVTec AD texture categories, resizes to 256 x 256, and splits train/good into an 85 % fit set and 15 % held-out images. The test set has 133 good and 382 defective images in total. Test images are only for evaluation.

### S2 PatchCore [DL]
A frozen ImageNet WideResNet50-2 gives one feature vector per 8 x 8-pixel patch. The vectors of good images are stored in a memory bank, reduced to 10 % by a greedy coreset. A test patch is scored by its distance to the nearest stored vector. Three operating points: Accurate (layers 2 + 3), Balanced (layer 2 only), Fast (128-d, 1 % coreset).

### S2.1 Thresholds [DL]
Every good training image is scored by a memory bank that does not contain it (5-fold cross-fitting). Two thresholds come from those scores: Strict = the maximum, Sensitive = the 99th percentile. A fragility check shows how much the Strict threshold depends on its single highest image.

### S3 Trained deep models [DL]
A convolutional autoencoder trained on good images is the deep baseline: defects reconstruct badly. A ResNet18, fine-tuned on crops of the defect region, names the defect type. Both are reused from earlier versions.

### S4 Classical ML [ML]
Each image or crop becomes one feature vector: old handcrafted, hand-v2 (richer, no neural network) or CNN features. One-class SVM, Isolation Forest and kNN distance detect anomalies; SVM and Random Forest are supervised baselines; kNN, SVM, Random Forest, Gradient Boosting and Logistic Regression name the type.

### S5 Metrics [SHARED]
Threshold-free metrics (AUROC, average precision, pixel AUROC, AU-PRO) show ranking quality. Recall, specificity, F1 and MCC are given for both threshold modes, with bootstrap intervals because the test sets are small. IoU and Dice measure the outline.

### S6 Experiments [SHARED]
The five experiments of the slides: main result, baselines without labels, unseen defect types, type classification, and the speed/accuracy trade-off with ablations.

### S7 Failure analysis [SHARED]
Counts false alarms per category and misses per defect type in both modes, and shows the closest calls as images.

### S8 ONNX [SHARED]
Each operating point is one ONNX file with the memory bank inside. It runs on the CPU without PyTorch. All points are timed with 2 threads in one session.

### S9 Own photos [SHARED]
The same pipeline for my own photos, with a lighting warning. It does nothing until I set a folder path; I have not taken photos yet.

### S10 Conclusion [SHARED]
Targets against results (MET / NOT MET), version 2 against version 3, and findings generated from the tables with checked numbers.

## Questions [both]

**1. What does the system do, in one sentence?**
It learns what a good surface looks like from good images only, then flags, outlines and names defects. On 5 textures the Accurate model reaches image AUROC 0.992 and pixel AUROC 0.972.

**2. What is leakage and how did you prevent it?**
Leakage means information from the test images reaches training or the threshold, which makes results look better than they are. Memory banks and all fits use train/good only. Thresholds come from train/good only. Each cross-fit bank excludes the fold it scores. Type models never see the images of their own evaluation fold. The notebook asserts all of this.

**3. What is the cross-fitted threshold?**
I split train/good into 5 folds. For each fold I build a memory bank from the other four and score the left-out fold. So every good training image has a score from a bank that never saw it, and the threshold is set from those honest scores, without any test image.

**4. Why two modes, Strict and Sensitive?**
No single threshold is right for every use. Strict (maximum of good scores) gives specificity 0.954, recall 0.910 (6 false alarms of 133, 31 missed defects of 382). Sensitive (99th percentile) gives specificity 0.842, recall 0.972 (21 false alarms, 9 missed defects). Strict fits a line where a false alarm is costly, Sensitive a line where a missed defect is costly. Both rules were fixed in version 2, but I chose to present them as two modes after seeing version 2 test results, so that presentation is not pre-registered.

**5. Which mode is better?**
I do not decide that from test numbers. The ROC and precision-recall curves show the whole trade-off; the modes are two points on it. The right one depends on the cost of a false alarm against the cost of a missed defect.

**6. Is the Strict threshold stable?**
It is set by one image per category. Leaving that image out would change it by carpet -3.1 %, grid -7.6 %, leather -2.5 %, tile -13.4 %, wood -3.4 %. By my rule (more than 5 % lower) it depends on one image in: grid, tile. I report this and do not remove any image.

**7. What are the limits of the small test sets?**
Each category has only 19 to 33 good test images, so one image moves specificity by 3.0 to 5.3 percentage points. That is why I give bootstrap intervals and avoid strong claims from small differences.

**8. Which targets are met?**
Image AUROC 0.992 and pixel AUROC 0.972 are above 0.95. Type accuracy 0.918 is above 0.85. PatchCore beats supervised models on unseen defect types. The 5 FPS target: Accurate 2.72 FPS (NOT MET), Balanced 6.71 FPS (MET), Fast 10.43 FPS (MET).

**9. What happens with your own photos and changing light?**
I have not taken own photos yet, so I have no result. The pipeline is ready. A lighting change shifts the features and looks like a defect, so the notebook warns when brightness or contrast is far from the training photos. It warns, it does not correct.

**10. What did you reuse and what is new in version 3?**
Reused: the Accurate and Fast models, the autoencoder (trained with augmentation in version 1), the crops, the ResNet18 and Experiment 5. New: the Balanced point, the two-mode tables, the fragility check, the hand-v2 features and two more classical models. Reused results are labelled in every table.

**11. What is not pre-registered, and why does that matter?**
Three things were added after I had seen earlier test results: the two-mode presentation, the Balanced operating point and the hand-v2 features. A choice inspired by test results can be optimistic. I fixed their definitions before computing any version 3 number and did not tune them afterwards, and I label them everywhere.


## Questions [DL professor]

**12. Is PatchCore deep learning if nothing is trained?**
The features come from a deep CNN, but its weights are frozen ImageNet weights. Fitting means filling the memory bank. The networks I really train are the autoencoder and the ResNet18.

**13. Why layers 2 and 3?**
Layer 2 has fine detail (32 x 32 cells), layer 3 has more context (16 x 16). Early layers are too generic and layer 4 is too specific to ImageNet classes.

**14. Why does Balanced use layer 2 only?**
The version 1 ablation suggested that layer 2 alone loses almost nothing and is much faster. In version 3 Balanced has image AUROC 0.990 against 0.992 for Accurate, pixel AUROC 0.980 against 0.972, and runs at 6.71 FPS against 2.72 FPS. In Strict mode its recall is 0.896 against 0.910 and its specificity 0.975 against 0.954. It was added after seeing the ablation, so it is not pre-registered.

**15. What does the coreset do?**
Textures repeat, so most patch vectors are near-duplicates. Greedy k-center keeps 10 % that cover the feature space evenly. It makes the bank smaller and the search faster; the Accurate bank has about 22036 vectors per category.

**16. Why no augmentation?**
In the ablation, adding rotation/flip copies changed image AUROC by only +0.0018 but ran at 0.57x the CPU speed, because the bank doubles. That is not worth it for these textures.

**17. Why is IoU low when pixel AUROC is high?**
Pixel AUROC (0.972) measures ranking of pixels. IoU (0.263) needs exact borders at one threshold. The heat-map is a 32 x 32 grid, one cell per 8 x 8 pixels, upsampled and blurred, so thin defects become wide blobs. Even a threshold picked on the test masks reaches only IoU 0.350.

**18. How does the autoencoder compare?**
It reaches image AUROC 0.939 against 0.992 for PatchCore. It reconstructs fine texture poorly, so good images also get errors.

**19. What is the 5 FPS result exactly?**
On the CPU with 2 threads in ONNX Runtime: Accurate 2.72 FPS (NOT MET), Balanced 6.71 FPS (MET), Fast 10.43 FPS (MET). Fast uses a 128-d embedding and a 1 % coreset and has image AUROC 0.993. All were timed in the same session.

**20. How was the ResNet18 trained without leaking?**
5-fold cross-validation over the defective test images, which are the only images with type labels. Fixed 30 epochs, so the evaluation fold never stops training or picks a model. Accuracy on predicted crops: 0.918.

**21. Why does PatchCore beat supervised models on new defect types?**
A supervised model learns the defects it was shown. PatchCore only learns what normal looks like, so any deviation scores high. On unseen types PatchCore has AUROC 0.993 and recall 0.910; the best supervised model (RF supervised (cnn)) has AUROC 0.967 and recall 0.792.


## Questions [ML professor]

**22. What are the handcrafted features?**
hand-v2 has 359 values per image: LBP histograms at three radii, a Gabor filter bank, GLCM statistics at four distances, HOG, RGB and HSV histograms, intensity statistics and edge density. No neural network is involved.

**23. Did hand-v2 help?**
For defect type, yes: the best classical accuracy goes from 0.663 on the old set to 0.778 on hand-v2 (RF (hand-v2)). For one-class detection the best image AUROC goes from 0.720 to 0.756. The best model is picked on the evaluation folds, so these numbers are optimistic.

**24. Why are handcrafted features still weaker than CNN features?**
Classical models on CNN features reach 0.876 and the fine-tuned ResNet18 0.918. Handcrafted descriptors are fixed formulas for texture, edges and colour. CNN features were learned from a million images and encode shapes and context that those formulas miss. With 60 to 90 labelled crops per category a classical model cannot learn that missing information.

**25. Which feature families matter most?**
In the Random Forest on hand-v2 the summed importance is highest for colour (0.46), hog (0.16) and lbp (0.14). Impurity importance favours families with many values, so I read it as a hint, not as proof.

**26. Why did you not try more feature sets and keep the best?**
The only labelled defects are test images. Trying several feature sets and keeping the best would be selection on evaluation data. I wrote the hand-v2 list down before running it and did not change it.

**27. How are hyper-parameters chosen?**
A small grid search with 3-fold cross-validation inside the training folds only, grouped by image so that both crops of one image stay together. Scaling and PCA are inside the pipeline, so they are fitted on training data only.

**28. How do the one-class detectors work and why are they weak?**
One-class SVM, Isolation Forest and kNN distance are fitted on good images only. They see one vector per image, so a small defect barely changes that vector. Best image AUROC: 0.756 on hand-v2, 0.891 on CNN features, against 0.992 for PatchCore, which scores every patch.

**29. Why are the supervised detectors evaluated out-of-fold?**
They need labelled defects, and those exist only in the test folders. So I use 5 folds over the test images: train on four, predict the fifth. That setting favours them because they see every defect type. The leave-one-type-out experiment removes that advantage.

**30. Which classical type model is best, and is that a fair claim?**
On hand-v2 it is RF (hand-v2) with 0.778. Per model on hand-v2: kNN 0.576, SVM 0.620, RF 0.778, GB 0.763, LR 0.668. I picked the best on the same folds I report, so the claim is optimistic and I say so.

**31. Why PCA before kNN, SVM and Logistic Regression but not before the tree models?**
Distances and linear models suffer from hundreds of correlated, differently scaled values, so I standardise and keep 95 % of the variance. Trees split one value at a time and do not need scaling, and without PCA their importances can be read by feature family.


## More questions (added in the final cleanup)

**32. [ML professor] Why is the image AUROC of the handcrafted one-class detectors below 0.5 on carpet and grid?**
It is what the table shows: on carpet the six handcrafted one-class detectors score 0.374 to 0.482, on grid 0.396 to 0.491 (for example OC-SVM on hand-v2: 0.378 and 0.396). Below 0.5 means the defective images got slightly lower anomaly scores than the good test images. These detectors see one vector per whole image. A small defect on a busy texture hardly changes that vector, so the score mostly measures how much an image differs from the training images in overall texture and brightness, not whether it has a defect. It is not a coding error: the same code reaches 0.993 on wood and 0.961 on tile, and PatchCore reaches 0.988 on the same carpet images. I report these numbers as they are and do not flip the scores, because that would be using the test labels.

**33. [DL professor] Why does Balanced have lower specificity than Accurate in Sensitive mode?**
Balanced has specificity 0.761 (34 false alarms) against 0.842 (21) for Accurate. The difference comes from two categories: leather (18 of 32 good test images flagged, Accurate 6) and carpet (12 of 28 good test images flagged, Accurate 9). In the other three categories together Balanced has 4 false alarms and Accurate 6. On the good training images nothing looked wrong: the estimated false-alarm rate of the 99th-percentile rule was 1.4 % for Balanced and 1.7 % for Accurate. But the Balanced threshold sits closer to the typical good score (1.14 times the median, Accurate 1.21), so a small shift between training and test good images pushes more images over it. My reading is that layer 2 features react more to fine texture variation. The tables show where it happens; they do not prove that cause.

**34. [both] Why does the Strict threshold depend on one image in some categories, and what would you do about it?**
The Strict threshold is the maximum of about 230 to 280 cross-fitted good scores, so it is always set by the single most unusual good training image. By my rule (more than 5 % lower without that image) it depends on one image for Accurate in grid (-7.6 %), tile (-13.4 %) and for Balanced in carpet (-6.5 %), leather (-9.8 %), tile (-6.8 %). The figure `results_v3/figures/fragility_top3.png` shows these images. I did not remove any of them: deleting training images after seeing which ones hurt would be tuning on the results. What I would do: use the Sensitive mode where a stable threshold matters (it moves by at most 2.8 % for Accurate), or fix a more robust rule in advance, such as the second-highest score, and test it on new data. That second option is future work, not something I ran.

**35. [DL professor] Why is there no type classifier for Balanced?**
The type classifiers work on crops cut from the Accurate outline, and in version 3 I left the deep-learning part unchanged on purpose. A ResNet18 for Balanced would need new crops and a new training run. So Balanced has detection and localisation results but no type accuracy; the 0.918 of the ResNet18 belongs to the Accurate crops only. I say this in every table instead of copying the number.

**36. [both] Which operating point do you recommend?**
It depends on what an error and a slow answer cost; I do not claim one winner. Accurate uses the richest features and misses the fewest defects in Strict mode (image AUROC 0.992, recall 0.910) but runs at 2.72 FPS on 2 CPU threads, below the 5 FPS target. Balanced meets the target (6.71 FPS) and localises better (pixel AUROC 0.980, IoU 0.326 against 0.972 and 0.263), with image AUROC 0.990 and more false alarms in Sensitive mode. Fast is the quickest (10.43 FPS, image AUROC 0.993) but misses the most defects in Strict mode (recall 0.871). For a CPU-only demo I would show Balanced or Fast; where a missed defect is costly and speed is not, Accurate. Balanced is not pre-registered.

**37. [both] Why is the ML part weaker than the DL part, and is that a problem?**
In detection, the best classical one-class model reaches image AUROC 0.756 on hand-v2 and 0.891 on CNN features, against 0.992 for PatchCore. In type classification the best classical model reaches 0.778 on hand-v2 and 0.876 on CNN features, against 0.918 for the ResNet18. The reason is the representation, not the classifier: one handcrafted vector per image hides small defects, and fixed formulas cannot match features learned from a million images. The classical models themselves are fine: with CNN features a supervised SVM or Random Forest reaches 0.992 when it has seen every defect type. It is not a problem for the project. The comparison is the point: it shows what each kind of method can and cannot do, and I report the weaker numbers as they are.

