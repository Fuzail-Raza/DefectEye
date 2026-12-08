**Findings**

- Detection without defect images: PatchCore reaches a mean image AUROC of 0.992 and AP of 0.997 (lowest category grid 0.984); the autoencoder reaches 0.939 and the best classical one-class detector (IsolationForest (cnn)) 0.891.
- Threshold: the rule chosen on train/good only is 'max'. On the test set it gives a mean specificity of 0.954 and recall of 0.910; the old mean + 3 std rule, now on cross-fitted scores, gives 0.799 and 0.974.
- This is a trade, not a free gain. Compared with my first version the false alarms go from 25 to 6 of 133 good test images, but the missed defects go from 5 to 31 of 382. The new threshold raises specificity (+0.1354), lowers recall (-0.0747) and lowers F1 (-0.0187). The lowest specificity is carpet with 0.821 (95 % interval [0.679, 0.964]); the lowest recall is grid with 0.825.
- Localisation: with the default outline (image threshold) IoU is 0.263 and Dice 0.403. Using the 99.9th percentile of good pixel scores instead lowers IoU (-0.0881), and the 99.99th percentile lowers IoU (-0.0205). Even the optimistic oracle threshold chosen on the test masks reaches only IoU 0.350, while pixel AUROC is 0.972.
- Adding rotation/flip augmentation to the accurate configuration raises image AUROC (+0.0018) and barely changes pixel AUROC (+0.0003), at 0.57x the CPU speed (compared with: v2 accurate).
- Using layer 2 only (reused v1 measurement) barely changes image AUROC (+0.0004) and raises pixel AUROC (+0.0085), at 2.25x the CPU speed (compared with: v1 baseline (augmentation on)).
- Removing the 3x3 local aggregation (reused v1 measurement) lowers image AUROC (-0.0409) and raises pixel AUROC (+0.0025), at 1.02x the CPU speed (compared with: v1 baseline (augmentation on)).
- A 128-d embedding (reused v1 measurement) raises image AUROC (+0.0009) and lowers pixel AUROC (-0.0007), at 4.01x the CPU speed (compared with: v1 baseline (augmentation on)).
- Speed: the Accurate configuration runs at 2.68 FPS on 2 CPU threads, so the 5 FPS target is NOT MET; the Fast configuration runs at 10.17 FPS (MET) and barely changes image AUROC (+0.0004), lowers pixel AUROC (-0.0037) and raises specificity (+0.0391).
- Defect type: the fine-tuned ResNet18 reaches 0.918 accuracy on predicted crops, the best classical model (SVM (cnn)) 0.852.
- New defect types: PatchCore keeps AUROC 0.993 and recall 0.910 on types it never saw (false-alarm rate 0.046); the best supervised model (RF supervised (cnn)) gets 0.967, recall 0.792 (false-alarm rate 0.212).

**Still weak**

- Outlines stay coarse (IoU 0.263). The heat-map is a 32 x 32 grid of patch scores (one cell = 8 x 8 pixels), upsampled and smoothed with sigma 4, so borders are blurred and thin defects get wide blobs.
- The test sets are small (19 to 33 good images per category), so one image changes specificity by 0.030 to 0.053.
- The autoencoder baseline and all Experiment 5 rows except the accurate one are reused from my first run; those rows were measured with augmentation on.
- Own photos have not been taken yet, so nothing here shows how the system copes with a real camera and changing light.