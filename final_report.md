# Tile defect detection - final report

## 0. Environment and reproducibility

* Python: 3.13.0
* OS: Windows 11
* CPU: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel
* RAM: 31.7 GB
* GPU: none (CPU only)
* Keras: 3.16.0
* Keras backend: tensorflow
* NumPy: 2.5.5
* Scikit-learn: 1.9.1
* Pillow: 13.0.0
* Seed: 42
* Split: stratified 60/20/20 on original images (splits.csv)
* Training: Adam lr=0.001, batch 16, max 60 epochs, EarlyStopping(val_loss, patience 7, restore best)
* Augmentation: 4 rotations + horizontal flips, training images only

## 1. Classification results (same test set)

| Method | Accuracy | Precision | Recall | F1-score | Parameters | Training time (s) |
|---|---|---|---|---|---|---|
| Best MLP (MLP-3.1) | 0.9000 | 0.8571 | 0.7059 | 0.7742 | 11,521 | 3.1 |
| Best CNN (CNN-2-BN5) | 0.9571 | 0.9375 | 0.8824 | 0.9091 | 148,449 | 288.2 |
| Autoencoder | 0.7000 | 0.0000 | 0.0000 | 0.0000 | 129,673 | 108.6 |
| Transfer Learning (MobileNetV2) | 0.9429 | 0.8421 | 0.9412 | 0.8889 | 2,340,033 | 16.1 |
| Combined Model | 0.9286 | 0.7727 | 1.0000 | 0.8718 | 149,281 | 380.5 |

## 2. U-Net segmentation (reported separately)

| Threshold | Mean IoU | Mean Dice | Normal images with false detection | False pixel rate |
|---|---|---|---|---|
| 0.05 | 0.636598 | 0.748547 | 0.018868 | 6e-06 |
| 0.5 | 0.659929 | 0.760496 | 0.0 | 0.0 |

## 3. Answers

**1. Which MLP was more appropriate?** Test F1 of the three required MLPs - MLP-1: F1 0.593; MLP-2: F1 0.828; MLP-3: F1 0.786. MLP-3.1 was chosen by validation loss (not test results); re-trained here it has 11,521 parameters and F1 0.774. Prefer the smallest network whose validation loss and F1 are not worse than the larger ones, and discuss over-fitting using your loss curves (mlp_loss_curves.png).

**2. Did the CNN perform better than the MLP?** The best CNN outperformed the best MLP (F1 0.909 vs 0.774). A CNN sees where and how pixel patterns are arranged, whereas the 8 global statistics throw that information away; defects are local, so this is the likely reason when the CNN is better.

**3. Was greater depth beneficial?** MLP: MLP-1: F1 0.593; MLP-2: F1 0.828; MLP-3: F1 0.786. CNN: CNN-1: F1 0.600; CNN-2: F1 0.000; CNN-3: F1 0.867. Depth alone did not guarantee better results: plain CNN-2 predicted only normal tiles (F1 0), and BatchNorm made the deeper CNN trainable.

**4. Autoencoder vs supervised methods.** It was trained without any defective image (F1 0.000, recall 0.000, ROC-AUC 0.2297). It needs no defect labels, but its single threshold on the average pixel error misses small defects and flags about 5 % of normal tiles by construction; supervised models learn what defects look like.

**5. Did U-Net locate defects?** Mean Dice 0.749, mean IoU 0.637 -> localisation is good. At threshold 0.05, 0.018868 of normal test images contained at least one false defect pixel.

**6. Transfer learning vs CNN from scratch.** MobileNetV2 did not outperform the scratch CNN (F1 0.889 vs 0.909); training time 16s vs 288s; parameters 2,340,033 (only the head is trained) vs 148,449.

**Step 8 (combined model).** The combined model did not outperform the CNN (F1 0.872 vs 0.909 for seed 42). CNN only: F1 0.872 ± 0.000 over 1 seeds. CNN + features: F1 0.872 ± 0.000 over 1 seeds.

**7. Recommendation.** Highest F1: Best CNN (CNN-2-BN5) (0.909). Among methods within 0.02 F1 of the best, the cheapest in parameters/training time is **Best CNN (CNN-2-BN5)** (148,449 parameters, F1 0.909, recall 0.882). In a factory a missed defect usually costs more than a false alarm, so recall matters. The test set has only 70 images (17 defective), so differences of one or two images are within noise.

## 4. Limitations

* Small dataset: one misclassified test tile changes accuracy by about 1.4 points; F1 on 17 defective tiles moves by several points between runs.
* New normal/defective split, so results are not comparable with the official MVTec AD protocol.
* The test set was not used for training, model selection, threshold selection or hyper-parameter tuning.