# Tile defect detection - final report

## 0. Recorded training environment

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

## 1. Classification results on the fixed test set

| Method | Accuracy | Precision | Recall | F1-score | Parameters | Training time (s) |
|---|---|---|---|---|---|---|
| Best MLP (MLP-3.1, 208 original training tiles) | 0.9000 | 0.8571 | 0.7059 | 0.7742 | 11,521 | 3.1 |
| Best CNN (CNN-2-BN5) | 0.9571 | 0.9375 | 0.8824 | 0.9091 | 148,449 | 288.2 |
| Autoencoder | 0.7000 | 0.0000 | 0.0000 | 0.0000 | 129,673 | 108.6 |
| Transfer Learning (MobileNetV2) | 0.9429 | 0.8421 | 0.9412 | 0.8889 | 2,340,033 | 16.1 |
| Combined Model | 0.9571 | 0.8500 | 1.0000 | 0.9189 | 149,281 | 263.7 |

## 2. U-Net segmentation

| Threshold | Role | Mean IoU | Mean Dice | False detections on normal images | False pixel rate |
|---|---|---|---|---|---|
| 0.5 | Assignment result | 0.601575 | 0.716385 | 0.00% | 0.0000% |
| 0.05 | Supplementary | 0.595491 | 0.71556 | 0.00% | 0.0000% |

## 3. Answers

**1. Which MLP was more appropriate?** Test F1 for the three required architectures was MLP-1 (0.593), MLP-2 (0.828), MLP-3 (0.786). The validation-selected variant, MLP-3.1, scored 0.8276 in Phase 3. The main table shows a separate run on 208 original training tiles with F1 0.7742. MLP-2 matched the selected variant's Phase 3 test F1 with fewer trainable parameters.

**2. Did the CNN perform better than the MLP?** In the matched augmentation comparison, both methods used 1,664 training views and the same 70 test tiles. The MLP scored F1 0.8750 and found 14 of 17 defects. CNN-2-BN5 scored F1 0.9091 and found 15 of 17. Both runs raised one false alarm. The CNN can learn spatial patterns from pixels, while the MLP receives eight global statistics.

**3. Was greater depth beneficial?** The MLP results were MLP-1 (0.593), MLP-2 (0.828), MLP-3 (0.786). The CNN results were CNN-1 (0.600), CNN-2 (0.000), CNN-3 (0.867). Plain CNN-2 predicted every tile as normal. The deeper CNN with batch normalization performed better.

**4. How did the Autoencoder perform?** The model trained only on normal images. Its cutoff was the 95th percentile of reconstruction errors on normal validation images. On test, it found 0 of 17 defects and flagged 4 of 53 normal tiles (7.5%). Test F1 was 0.0000 and ROC-AUC was 0.2297. Averaging reconstruction error across the whole image can hide errors in small cracks.

**5. Did U-Net locate defects?** At the assignment threshold of 0.5, it achieved mean IoU 0.6016 and mean Dice 0.7164 on the defective test tiles. 0 of 53 normal test tiles contained a predicted defect.

**6. How did transfer learning compare?** MobileNetV2 scored F1 0.8889 and the scratch CNN scored 0.9091. MobileNetV2 detected 16 defects versus 15 for the CNN. Their false-alarm counts were 3 and 1, respectively. The recorded training times were 16.1s and 288.2s, respectively. MobileNetV2 training time includes frozen feature extraction.

**Step 8 (combined model).** In the paired seed-42 experiment, the standalone CNN scored F1 0.9412 and the CNN with numerical features scored 0.9189 (difference -0.0223).

**7. Recommendation.** Combined Model had the highest recorded F1 (0.9189) with 149,281 parameters and recall 1.0000. Choosing a model for a production line also requires weighing missed defects against false alarms.

## 4. Limitations

* The test set contains 70 images, including 17 defective tiles. One error changes accuracy by about 1.4 percentage points.
* The split was created for this assignment. The scores use a different protocol from the official MVTec AD benchmark.
* Earlier test results were inspected during development before later Autoencoder and U-Net revisions. An independent final evaluation would require a fresh held-out set, with the models and thresholds fixed in advance.
