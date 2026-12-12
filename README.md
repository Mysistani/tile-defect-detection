# Tile Defect Detection

[نسخهٔ فارسی](#فارسی)

This Artificial Intelligence and Expert Systems course project evaluates visual quality inspection for ceramic tiles. It compares five classifiers that label a tile as normal or defective and a U-Net that locates defects at pixel level. The MLP, CNN, Autoencoder and U-Net were implemented in Python with Keras and TensorFlow. The transfer-learning experiment uses MobileNetV2 with ImageNet weights.

The results below describe the recorded runs. Each figure opens at full size when selected. The CSVs let readers compare scores and, where available, inspect predictions by tile ID.

## Phase 1 — Prepare the tiles and masks

Start with the Tile category of MVTec AD. Label normal tiles as 0 and defective tiles as 1, match each defective tile to its mask and resize to 128×128. Use nearest-neighbor interpolation for masks to preserve binary labels. The five defect groups are crack, glue strip, gray stroke, oil and rough. [Dataset source](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Data preparation notebook](01_prepare_data.ipynb)

| Split | Normal | Defective | Total |
| --- | ---: | ---: | ---: |
| Training | 158 | 50 | 208 |
| Validation | 52 | 17 | 69 |
| Test | 53 | 17 | 70 |
| **Total** | **263** | **84** | **347** |

Split the original images approximately 60/20/20 with stratification and seed 42. For training runs that use augmentation, take the four orientations (0°, 90°, 180° and 270°) and their horizontal flips. The transforms produce **1,456 additional training views**, for **1,664 views** across the 208 training tiles. Apply the same transform to an image and its mask. Splitting first prevents copies of a training tile from appearing in validation or test. The class proportions are similar across the three sets. This is the assignment split, which differs from the official benchmark protocol. [Split by tile ID](splits.csv)

The preview shows five normal tiles beside five defective tiles and their ground-truth masks. Each row makes it possible to check where the labeled defect sits after resizing.

[![Phase 1 samples of normal tiles, defective tiles and corresponding ground-truth masks](docs/figures/phase-01-tiles-and-masks.png)](docs/figures/phase-01-tiles-and-masks.png)

## Phase 2 — Extract numerical features

Convert each resized image to 8-bit grayscale. Extract eight features: mean, standard deviation, median, 10th percentile, 90th percentile, Shannon entropy, Canny edge-pixel ratio and contrast. Canny uses fixed settings across images. Contrast is `(P95 − P5) / (P95 + P5 + ε)`. The feature CSV stores the tile ID, class, split and all eight raw features. Fit StandardScaler on the 208 training rows and apply those statistics to validation and test. [Feature extraction notebook](02_extract_features.ipynb) · [Features CSV](features.csv)

The CSV contains **347 unique tiles**. In the training set, mean intensity averaged **117.79** for normal tiles and **112.50** for defective tiles. Mean contrast was **0.3848** and **0.4024**, respectively. These are group averages. The features summarize a whole image and discard defect location, which motivates comparing the MLP with a CNN that receives pixels. Fitting the scaler on training rows keeps evaluation-set statistics out of training.

## Phase 3 — Train and compare MLPs

Use the eight standardized features as input. The three required architectures have hidden widths of **16**, **64 → 32** and **128 → 64 → 32**, with ReLU and a sigmoid output. The third architecture uses BatchNorm and Dropout of 0.3. MLP-3.1 retains Dropout, and MLP-3.2 removes both forms of regularization. The models use binary cross-entropy, Adam at 0.001, a batch size of 16, up to 60 epochs and early stopping on validation loss with patience 7. Select the model by its best validation loss. [MLP notebook](03_train_mlp.ipynb) · [Phase 3 metrics](mlp_results.csv)

| Model | Accuracy | Precision | Recall | F1 | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-1 | 0.8429 | 0.8000 | 0.4706 | 0.5926 | 161 |
| MLP-2 | 0.9286 | 1.0000 | 0.7059 | 0.8276 | 2,689 |
| MLP-3 | 0.9143 | 1.0000 | 0.6471 | 0.7857 | 11,777 |
| MLP-3.1 | 0.9286 | 1.0000 | 0.7059 | 0.8276 | 11,521 |
| MLP-3.2 | 0.8714 | 0.8333 | 0.5882 | 0.6897 | 11,521 |

The second hidden layer helped in these runs, and adding a third did not consistently improve the test scores. MLP-3 and MLP-3.2 show the clearest signs of overfitting. Their training loss keeps falling after validation loss stops improving or starts rising. At the same depth, keeping Dropout raised F1 from 0.6897 to 0.8276, while adding BatchNorm to the dropout model lowered it to 0.7857 in these runs. MLP-3.1 was selected by validation loss. **MLP-2 is the more economical choice at the recorded test F1**, using 2,689 trainable parameters compared with 11,521.

[![Phase 3 training and validation loss curves for all five MLP variants](mlp_loss_curves.png)](mlp_loss_curves.png)

A second experiment used the same MLP-3.1 initial weights and compared the original 208 feature rows with 1,664 repeated rows and 1,664 rows extracted from augmented images. Original, repeated and augmented test F1 were **0.7742**, **0.8750** and **0.8750**. At the recorded precision, the eight features were unchanged by the rotations and flips. Both larger runs achieved the same result. Repetition changes the number of updates per epoch, which makes the effect of geometrical augmentation clearer when comparing against the repeated rows. [Augmentation experiment](mlp_augmentation_results.csv)

## Phase 4 — Train CNNs from scratch

Train on 128×128 grayscale pixels scaled to [0, 1], using the same split and eight training views per original tile. CNN-1 uses two convolutions with 16 and 32 filters. CNN-2 uses five convolutions with filter widths 32, 32, 64, 64 and 128. CNN-3 adds BatchNorm and Dropout to the five-layer design. The networks use 3×3 filters with same padding, max pooling, global average pooling and a sigmoid classifier. [CNN notebook](04_train_cnn.ipynb)

| Original comparison | Accuracy | F1 | Total parameters | Training (s) |
| --- | ---: | ---: | ---: | ---: |
| CNN-1 | 0.8286 | 0.6000 | 5,889 | 34.16 |
| CNN-2 | 0.7571 | 0.0000 | 147,169 | 79.55 |
| CNN-3 | 0.9429 | 0.8667 | 148,449 | 192.45 |

CNN-1 caught 9 of 17 defects, while the deeper plain CNN-2 classified all 70 tiles as normal. CNN-3 caught 13 defects with zero false alarms in this comparison. With only 5,889 parameters, CNN-1 provides a compact baseline with some detection ability, while CNN-3 gave better defect coverage. Increasing depth alone brought no reliable gain. [Original CNN results](cnn_results.csv)

[![Phase 4 original CNN loss curves and confusion matrices](cnn_evaluation.png)](cnn_evaluation.png)

To isolate regularization choices, compare BatchNorm after three or five convolutions, with and without Dropout. Among the five-layer variants, F1 was **0.0000** without either change, **0.5217** with Dropout only, **0.8718** with BN3, **0.9091** with BN5, **0.5833** with BN3 plus Dropout and **0.9032** with BN5 plus Dropout. BatchNorm helped most in this experiment. Adding Dropout to either BatchNorm variant did not improve its recorded F1. CNN-2-BN5 had the lowest validation loss (**0.0756**) and was selected. [Regularization comparison](cnn_bn_ablation_results.csv)

[![Phase 4 loss curves and confusion matrices for the BatchNorm and Dropout experiments](cnn_bn_ablation_evaluation.png)](cnn_bn_ablation_evaluation.png)

### Phase 4b — Evaluate the selected CNN

The separate run saved the weights and predictions for CNN-2-BN5. It achieved **Accuracy 0.9571**, **F1 0.9091** and **15/17 defects detected** with one false alarm. In the comparison with 1,664 training views per model, MLP-3.1 reached F1 of **0.8750** and found 14 defects with one false alarm. The CNN's ability to learn local spatial patterns from pixels is a plausible explanation for the extra detection. [Selected CNN notebook](04b_best_cnn.ipynb) · [Selected CNN metrics](best_cnn_results.csv) · [MLP comparison](mlp_augmentation_results.csv)

[![Phase 4b CNN-2-BN5 training loss and test confusion matrix](best_cnn_evaluation.png)](best_cnn_evaluation.png)

## Phase 5 — Detect anomalies with an Autoencoder

Train a convolutional encoder and decoder on normal training images only, with augmentation. The encoder compresses each 128×128 grayscale image into an 8×8×8 representation of 512 values. The decoder reconstructs the tile and the anomaly score is the mean squared pixel error. Set the cutoff to the 95th percentile of the errors on the 52 normal validation images. In the saved run the cutoff was **0.011754**. [Autoencoder notebook](05_train_autoencoder.ipynb) · [Autoencoder results](autoencoder_results.csv)

The model reached **Accuracy 0.7000**, **F1 0.0000** and **AUROC 0.2297**. It detected **0 of 17** defective tiles and flagged **4 of 53** normal tiles. Training on normal tiles is useful when labeled defects are scarce. Here it did not yield a reliable detector. A small crack contributes little to a whole-image average, and variation in normal texture can produce a large reconstruction error. The validation percentile controls how the cutoff is set and does not guarantee a 5% false-alarm rate on test.

[![Phase 5 loss curves, reconstruction-error distributions and confusion matrix](autoencoder_error_dist.png)](autoencoder_error_dist.png)

[![Phase 5 original and reconstructed images for five normal and five defective tiles](autoencoder_reconstructions.png)](autoencoder_reconstructions.png)

## Phase 6 — Locate defects with U-Net

Train a three-level U-Net with a 128-filter bottleneck, skip connections and a single-channel sigmoid mask. Images and masks stay aligned through augmentation and normal tiles use an all-zero mask. The loss is binary cross-entropy plus Dice loss computed per image. The primary mask threshold is **0.5**. The second threshold is a supplementary comparison. [U-Net notebook](06_train_unet.ipynb) · [Segmentation results](unet_results.csv)

| Threshold | Mean IoU | Mean Dice | False detections on normal tiles | False positive pixel rate on normal tiles |
| --- | ---: | ---: | ---: | ---: |
| **0.5** | **0.6016** | **0.7164** | **0/53** | **0.0000%** |
| 0.05 | 0.5955 | 0.7156 | 0/53 | 0.0000% |

IoU and Dice average mask overlap across defective test tiles. The model localized the main regions of several defects and traced much of the long cracks in the examples. Thin branches were incomplete, and the final example's small corner defect was missed. The segmentation works on many samples and is imperfect on fine details or small regions. The supplementary lower threshold gave slightly lower mean overlap in this run.

[![Phase 6 U-Net training and validation loss](unet_loss_curves.png)](unet_loss_curves.png)

[![Phase 6 source images, real masks and predicted masks for five defective tiles](unet_predictions.png)](unet_predictions.png)

## Phase 7 — Compare transfer learning with the scratch CNN

Resize RGB tiles to 224×224 and apply MobileNetV2 preprocessing. Freeze the ImageNet backbone, extract 1,280 pooled features per image and train a binary head with 64 hidden units and Dropout of 0.2. The MobileNetV2 and CNN runs both use 1,664 training views. [Transfer-learning notebook](07_transfer_learning.ipynb) · [MobileNetV2 results](transfer_learning_results.csv)

| Method | Accuracy | Precision | Recall | F1 | Detected defects | False alarms | Recorded training (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN-2-BN5 from Phase 4b | 0.9571 | 0.9375 | 0.8824 | 0.9091 | 15/17 | 1 | 288.22 |
| Frozen MobileNetV2 | 0.9429 | 0.8421 | 0.9412 | 0.8889 | 16/17 | 3 | 16.10 |

Despite the different image domain, pretrained features gave competitive results and detected one more defect. Two additional false alarms lowered F1 and accuracy. The frozen backbone gave a shorter recorded training time, including feature extraction for training and validation, with **82,049 trainable parameters** out of **2,340,033 total**. The 16.10 seconds describe this training procedure. Inference still runs the backbone.

[![Phase 7 MobileNetV2 loss and side-by-side CNN and MobileNetV2 confusion matrices](transfer_learning_evaluation.png)](transfer_learning_evaluation.png)

## Phase 8 — Combine image and numerical features

Use CNN-2-BN5 to build a 64-value image branch. Feed the eight standardized features into a separate MLP with 32 and 16 units. Concatenate the 64 and 16 values and apply a sigmoid classifier. Train this model and a standalone CNN with the same data split, image augmentation and settings at seed 42. The eight numerical features come from the tiles themselves. [Combined-model notebook](08_combined_model.ipynb)

| Model at seed 42 | Accuracy | Precision | Recall | F1 | Detected defects | False alarms | Total parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN only | 0.9714 | 0.9412 | 0.9412 | 0.9412 | 16/17 | 1 | 148,449 |
| CNN + numerical features | 0.9571 | 0.8500 | 1.0000 | 0.9189 | 17/17 | 3 | 149,281 |

Adding numerical features caught the remaining defect and raised recall to 1.0000. It also added two false alarms. F1 fell by **0.0223**, so the combined model improved coverage at the cost of precision in this single paired run. The two sets of predictions can be compared for the same tile IDs. [Paired results](combined_seed_results.csv) · [CNN-only predictions](predictions/combined_cnn_only_seed_pred.csv) · [Combined predictions](predictions/combined_model_pred.csv)

## Phase 9 — Compare the models and report findings

Match prediction CSV rows to test tile IDs, then calculate Accuracy, Precision, Recall and F1 on the same 70 tiles. Include parameter counts and recorded training times. Evaluate U-Net separately using mask overlap. [Final evaluation notebook](09_final_comparison.ipynb) · [Classification results CSV](final_comparison.csv) · [U-Net results CSV](unet_results.csv) · [Full report](final_report.md)

| Classification method | Accuracy | Precision | Recall | F1 | Parameters | Training (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-3.1, original training tiles | 0.9000 | 0.8571 | 0.7059 | 0.7742 | 11,521 | 3.15 |
| CNN-2-BN5, Phase 4b | 0.9571 | 0.9375 | 0.8824 | 0.9091 | 148,449 | 288.22 |
| Autoencoder | 0.7000 | 0.0000 | 0.0000 | 0.0000 | 129,673 | 108.64 |
| MobileNetV2 | 0.9429 | 0.8421 | 0.9412 | 0.8889 | 2,340,033 | 16.10 |
| CNN + numerical features | 0.9571 | 0.8500 | 1.0000 | **0.9189** | 149,281 | 263.74 |

[![Phase 9 final classification metrics and parameter counts](final_model_comparison.png)](final_model_comparison.png)

[![Phase 9 confusion matrices for all five classification methods](final_confusion_matrices.png)](final_confusion_matrices.png)

In the matrices, N means normal and D means defective. Rows are true classes and columns are predicted classes. The lower-left cell counts missed defects and the upper-right cell counts false alarms.

**Model capacity and image inputs.** For the MLP, MLP-2 tied the validation-selected MLP-3.1 in the Phase 3 run with fewer parameters. The MLP-3.1 entry in the final table comes from the separate original-tile run. The CNN outperformed the MLP when both used 1,664 training views, plausibly because it could use spatial patterns. Depth alone gave inconsistent results in both families, and regularization choices mattered.

**Anomaly detection and localization.** The Autoencoder used healthy examples for reconstruction training and missed every defective test tile. Directly learning defect labels gave stronger results for this assignment. U-Net learned defect locations with a mean IoU of **0.6016** and Dice of **0.7164**. Its masks capture substantial parts of defects, with remaining gaps on thin branches and small regions.

**Transfer learning and factory choice.** MobileNetV2 traded some precision for recall and reduced the recorded training time relative to the scratch CNN. For an initial factory pilot that prioritizes catching defects, choose the combined model. It caught all 17 defects with **149,281 parameters**, just **832 more** than the standalone CNN. In the same-seed comparison, that extra detection came with two more false alarms. The standalone Phase 8 CNN had higher F1 (**0.9412**) than the combined model (**0.9189**). It is better suited to a pilot prioritizing review workload or F1. Inference latency and the actual cost of both error types would need to be measured on the production line.

**Comparison with a peer implementation.** On exactly the same image split, the peer's selected MLP and MobileNetV2 recorded F1 of **0.8824** and **0.9091**, respectively, higher than the corresponding recorded results here. This implementation scored higher for the selected CNN (**0.9091 vs. 0.6897**), combined model (**0.9189 vs. 0.7333**) and U-Net Dice (**0.7164 vs. 0.5337**). Their Autoencoder found two defects and examined bottleneck sizes and per-image normalization. Differences in preprocessing and training settings prevent attributing the gaps to any single change.

## Run the project

1. Extract the Tile dataset into `data/tile/`, with `train/`, `test/` and `ground_truth/` under it.
2. Open Jupyter from the repository root with TensorFlow/Keras, NumPy, Pillow, scikit-image, scikit-learn and Matplotlib installed. Run phases 1–8 in order, including 4b before phase 7. Set `TRAIN_UNET = True` in phase 6 to retrain it.
3. Run phase 9 to regenerate the comparison from the saved model outputs. With the prediction-export update applied, each evaluation notebook writes its model's CSV to `predictions/` so the final report can pick up new runs. [Predictions](predictions/) · [Saved weights](models/) · [Feature CSV](features.csv)

The report records the hardware and software versions, seed and training settings. The test set contains just 17 defects, and the Phase 8 comparison has one recorded seed. Earlier test outputs were inspected before later revisions to Autoencoder and U-Net, so an independent evaluation requires a fresh holdout with preprocessing, models and thresholds fixed in advance. [Final report](final_report.md)

---

## فارسی

# تشخیص عیب کاشی

این پروژه برای درس هوش مصنوعی و سیستم‌های خبره انجام شد و مسئلهٔ آن کنترل کیفیت تصویری کاشی است. پنج روش برای تشخیص سالم یا معیوب بودن کاشی مقایسه شده‌اند. U‑Net نیز محل عیب را در سطح پیکسل مشخص می‌کند. مدل‌های MLP، CNN، Autoencoder و U‑Net با Python و Keras روی TensorFlow پیاده‌سازی شده‌اند. آزمایش یادگیری انتقالی از MobileNetV2 با وزن‌های ImageNet استفاده می‌کند.

نتایج مربوط به اجراهای ثبت‌شده‌اند. با کلیک روی هر تصویر می‌توانید نسخهٔ کامل آن را باز کنید. فایل‌های CSV امکان مقایسهٔ معیارها و در مواردی بررسی پیش‌بینی به‌ازای شناسهٔ هر کاشی را فراهم می‌کنند.

## گام ۱ — آماده‌سازی تصاویر کاشی و ماسک‌ها

فقط دستهٔ Tile از مجموعه‌دادهٔ MVTec AD استفاده شد. کاشی سالم برچسب ۰ و کاشی معیوب برچسب ۱ گرفت. هر تصویر معیوب به ماسک خودش وصل شد و اندازهٔ تصاویر و ماسک‌ها به ۱۲۸×۱۲۸ رسید. ماسک‌ها با نزدیک‌ترین همسایه تغییر اندازه یافتند تا برچسب دودویی پیکسل‌ها حفظ شود. پنج گروه عیب شامل ترک، رد چسب، رد خاکستری، لکهٔ روغن و زبری سطح هستند. [منبع داده](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [نوت‌بوک آماده‌سازی](01_prepare_data.ipynb)

| بخش | سالم | معیوب | مجموع |
| --- | ---: | ---: | ---: |
| آموزش | ۱۵۸ | ۵۰ | ۲۰۸ |
| اعتبارسنجی | ۵۲ | ۱۷ | ۶۹ |
| آزمون | ۵۳ | ۱۷ | ۷۰ |
| **کل** | **۲۶۳** | **۸۴** | **۳۴۷** |

تصاویر اصلی با نسبت تقریبی ۶۰/۲۰/۲۰، حفظ نسبت کلاس‌ها و Seed 42 تقسیم شدند. در اجراهایی که افزایش داده دارند، تصویر اصلی، سه چرخش ۹۰، ۱۸۰ و ۲۷۰ درجه و آینهٔ افقی هر چهار جهت استفاده می‌شوند. حاصل، **۱٬۴۵۶ تصویر تبدیلی جدید** و در مجموع **۱٬۶۶۴ نمونهٔ آموزشی** از ۲۰۸ تصویر اصلی است. هر تبدیل برای تصویر و ماسک یکسان اجرا شد. تقسیم پیش از افزایش داده باعث می‌شود نسخه‌ای از یک کاشی آموزشی وارد اعتبارسنجی یا آزمون نشود. نسبت کاشی‌های معیوب در هر سه بخش نزدیک به هم است. تقسیم مخصوص تمرین با پروتکل رسمی MVTec AD فرق دارد. [تقسیم به‌ازای شناسهٔ کاشی](splits.csv)

هر ردیف شکل یک نمونهٔ سالم، یک نمونهٔ معیوب و ماسک واقعی عیب را نشان می‌دهد. با این تصویر می‌توان محل عیب را بعد از تغییر اندازه بررسی کرد.

[![گام ۱، پنج کاشی سالم، پنج کاشی معیوب و ماسک‌های واقعی](docs/figures/phase-01-tiles-and-masks.png)](docs/figures/phase-01-tiles-and-masks.png)

## گام ۲ — استخراج ویژگی‌های عددی

تصاویر پس از تغییر اندازه به خاکستری ۸ بیتی تبدیل شدند. هشت ویژگی استخراج شد: میانگین، انحراف معیار، میانه، صدک دهم، صدک نودم، آنتروپی شانون، نسبت پیکسل‌های لبه با Canny و کنتراست. پارامترهای Canny برای همهٔ تصاویر یکسان بودند. کنتراست با فرمول `(P95 − P5) / (P95 + P5 + ε)` محاسبه شد. CSV ویژگی‌های خام، شناسه، برچسب و بخش هر تصویر را دارد. StandardScaler فقط روی ۲۰۸ نمونهٔ آموزشی فیت شد و همان ضرایب برای اعتبارسنجی و آزمون به کار رفتند. [نوت‌بوک استخراج ویژگی](02_extract_features.ipynb) · [CSV ویژگی‌ها](features.csv)

فایل خروجی **۳۴۷ شناسهٔ یکتا** دارد. در بخش آموزش، میانگین شدت روشنایی کاشی‌های سالم **۱۱۷٫۷۹** و معیوب **۱۱۲٫۵۰** بود. میانگین کنتراست به‌ترتیب **۰٫۳۸۴۸** و **۰٫۴۰۲۴** بود. این اعداد میانگین گروه‌ها هستند. ویژگی‌ها کل تصویر را خلاصه می‌کنند و مکان عیب را از دست می‌دهند. همین محدودیت انگیزهٔ مقایسه با CNN است که پیکسل‌ها را مستقیماً می‌گیرد. فیت scaler روی آموزش هم مانع ورود آمار بخش ارزیابی به فرایند آموزش شد.

## گام ۳ — آموزش و مقایسهٔ MLP

ورودی مدل‌ها هشت ویژگی استانداردشده بود. سه معماری اصلی به‌ترتیب لایه‌های پنهان **۱۶**، **۶۴ و ۳۲**، و **۱۲۸، ۶۴ و ۳۲** نورونی دارند. فعال‌ساز لایه‌های پنهان ReLU و خروجی Sigmoid است. در مدل سوم BatchNorm و Dropout با نرخ ۰٫۳ استفاده شد. MLP‑3.1 فقط Dropout را نگه می‌دارد و MLP‑3.2 هر دو را حذف می‌کند. مدل‌ها با خطای BCE، بهینه‌ساز Adam با نرخ ۰٫۰۰۱، اندازهٔ دستهٔ ۱۶ و سقف ۶۰ دوره آموزش دیدند. معیار توقف، خطای اعتبارسنجی با صبر ۷ دوره بود و انتخاب مدل هم بر اساس کمترین خطای اعتبارسنجی انجام شد. [نوت‌بوک MLP](03_train_mlp.ipynb) · [معیارهای گام ۳](mlp_results.csv)

| مدل | صحت | Precision | Recall | F1 | پارامترهای قابل‌آموزش |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-1 | ۰٫۸۴۲۹ | ۰٫۸۰۰۰ | ۰٫۴۷۰۶ | ۰٫۵۹۲۶ | ۱۶۱ |
| MLP-2 | ۰٫۹۲۸۶ | ۱٫۰۰۰۰ | ۰٫۷۰۵۹ | ۰٫۸۲۷۶ | ۲٬۶۸۹ |
| MLP-3 | ۰٫۹۱۴۳ | ۱٫۰۰۰۰ | ۰٫۶۴۷۱ | ۰٫۷۸۵۷ | ۱۱٬۷۷۷ |
| MLP-3.1 | ۰٫۹۲۸۶ | ۱٫۰۰۰۰ | ۰٫۷۰۵۹ | ۰٫۸۲۷۶ | ۱۱٬۵۲۱ |
| MLP-3.2 | ۰٫۸۷۱۴ | ۰٫۸۳۳۳ | ۰٫۵۸۸۲ | ۰٫۶۸۹۷ | ۱۱٬۵۲۱ |

افزودن لایهٔ پنهان دوم در این اجرا مفید بود و لایهٔ سوم در همهٔ تنظیمات بهبود نداد. واضح‌ترین نشانه‌های بیش‌برازش در MLP‑3 و MLP‑3.2 دیده می‌شود. در شکل، خطای آموزششان همچنان پایین می‌آید، درحالی‌که خطای اعتبارسنجی ثابت می‌شود یا بالا می‌رود. در عمق یکسان، نگه‌داشتن Dropout امتیاز F1 را از ۰٫۶۸۹۷ به ۰٫۸۲۷۶ رساند. افزودن BatchNorm به نسخهٔ دارای Dropout در این اجرا F1 را به ۰٫۷۸۵۷ کاهش داد. MLP‑3.1 با معیار اعتبارسنجی انتخاب شد و **MLP‑2 از نظر تعداد پارامترها در F1 ثبت‌شده به‌صرفه‌تر است**. هر دو F1 یکسان دارند و MLP‑2 از ۲٬۶۸۹ پارامتر در برابر ۱۱٬۵۲۱ استفاده می‌کند.

[![گام ۳، منحنی خطای آموزش و اعتبارسنجی برای هر پنج نسخهٔ MLP](mlp_loss_curves.png)](mlp_loss_curves.png)

در آزمایش جداگانه، MLP‑3.1 با وزن اولیهٔ یکسان روی ۲۰۸ ردیف اصلی، ۱٬۶۶۴ ردیف تکرارشده و ۱٬۶۶۴ ردیف حاصل از تصاویر افزایش‌یافته آموزش دید. F1 آزمون به‌ترتیب **۰٫۷۷۴۲**، **۰٫۸۷۵۰** و **۰٫۸۷۵۰** شد. در دقت ثبت‌شده، هشت ویژگی با چرخش و آینه‌سازی تغییری نکردند و دو اجرای بزرگ‌تر نتیجهٔ یکسانی دادند. تکرار تعداد به‌روزرسانی‌ها در هر دوره را تغییر می‌دهد. به همین دلیل، مقایسه با دادهٔ تکراری اثر خودِ تبدیل هندسی را روشن‌تر می‌کند. [آزمایش افزایش داده](mlp_augmentation_results.csv)

## گام ۴ — آموزش CNN از ابتدا

مدل‌ها تصاویر خاکستری ۱۲۸×۱۲۸ با پیکسل‌های بین صفر و یک و هشت نسخه از هر تصویر آموزشی را دریافت کردند. CNN‑1 دو لایهٔ کانولوشن با ۱۶ و ۳۲ فیلتر دارد. CNN‑2 پنج کانولوشن با تعداد فیلترهای ۳۲، ۳۲، ۶۴، ۶۴ و ۱۲۸ دارد. CNN‑3 به همین طرح پنج‌لایه BatchNorm و Dropout اضافه می‌کند. فیلترهای ۳×۳، padding از نوع Same، Max Pooling، Global Average Pooling و خروجی Sigmoid در شبکه‌ها به‌کار رفتند. [نوت‌بوک CNN](04_train_cnn.ipynb)

| مقایسهٔ اولیه | صحت | F1 | کل پارامترها | آموزش (ثانیه) |
| --- | ---: | ---: | ---: | ---: |
| CNN-1 | ۰٫۸۲۸۶ | ۰٫۶۰۰۰ | ۵٬۸۸۹ | ۳۴٫۱۶ |
| CNN-2 | ۰٫۷۵۷۱ | ۰٫۰۰۰۰ | ۱۴۷٬۱۶۹ | ۷۹٫۵۵ |
| CNN-3 | ۰٫۹۴۲۹ | ۰٫۸۶۶۷ | ۱۴۸٬۴۴۹ | ۱۹۲٫۴۵ |

CNN‑1 تعداد ۹ عیب از ۱۷ عیب را پیدا کرد. CNN‑2 ساده، با اینکه عمیق‌تر بود، تمام ۷۰ کاشی را سالم پیش‌بینی کرد. CNN‑3 در این آزمایش ۱۳ عیب را بدون هشدار اشتباه پیدا کرد. CNN‑1 با ۵٬۸۸۹ پارامتر یک مدل پایهٔ سبک با توانایی تشخیص محدود است و CNN‑3 عیب‌های بیشتری را پوشش داد. افزایش عمق به‌تنهایی نتیجهٔ قابل‌اتکایی نداشت. [نتایج مقایسهٔ اولیه](cnn_results.csv)

[![گام ۴، منحنی‌های خطا و ماتریس درهم‌ریختگی سه CNN در آزمایش اولیه](cnn_evaluation.png)](cnn_evaluation.png)

برای تفکیک اثر منظم‌سازی، BatchNorm را بعد از سه یا پنج کانولوشن با و بدون Dropout مقایسه کردیم. در نسخه‌های پنج‌لایه، F1 مدل ساده **۰٫۰۰۰۰**، فقط با Dropout **۰٫۵۲۱۷**، با BN3 **۰٫۸۷۱۸**، با BN5 **۰٫۹۰۹۱**، با BN3 همراه Dropout **۰٫۵۸۳۳** و با BN5 همراه Dropout **۰٫۹۰۳۲** بود. BatchNorm بیشترین بهبود را در این آزمایش ایجاد کرد. افزودن Dropout به نسخه‌های دارای BatchNorm امتیاز ثبت‌شدهٔ هیچ‌کدام را بهتر نکرد. CNN‑2‑BN5 با کمترین خطای اعتبارسنجی، **۰٫۰۷۵۶**، انتخاب شد. [نتایج مقایسهٔ منظم‌سازی](cnn_bn_ablation_results.csv)

[![گام ۴، منحنی‌های خطا و ماتریس‌ها در آزمایش BatchNorm و Dropout](cnn_bn_ablation_evaluation.png)](cnn_bn_ablation_evaluation.png)

### گام ۴b — ارزیابی CNN منتخب

در اجرای جداگانه، وزن‌ها و پیش‌بینی‌های CNN‑2‑BN5 ذخیره شدند. مدل به **صحت ۰٫۹۵۷۱** و **F1 برابر ۰٫۹۰۹۱** رسید. **۱۵ عیب از ۱۷ عیب** را پیدا کرد و یک هشدار اشتباه داد. در مقایسه با ۱٬۶۶۴ نمونهٔ آموزشی برای هر مدل، MLP‑3.1 با F1 برابر **۰٫۸۷۵۰** تعداد ۱۴ عیب را با یک هشدار اشتباه پیدا کرد. توانایی CNN در یادگیری الگوهای مکانی از پیکسل‌ها می‌تواند بخشی از علت پیدا کردن آن یک عیب اضافه باشد. [نوت‌بوک CNN منتخب](04b_best_cnn.ipynb) · [معیارهای CNN منتخب](best_cnn_results.csv) · [آزمایش متناظر MLP](mlp_augmentation_results.csv)

[![گام ۴b، منحنی خطای CNN منتخب و ماتریس درهم‌ریختگی آزمون](best_cnn_evaluation.png)](best_cnn_evaluation.png)

## گام ۵ — تشخیص ناهنجاری با Autoencoder

رمزگذار و رمزگشای کانولوشنی با کاشی‌های سالمِ بخش آموزش و نسخه‌های افزایش‌یافتهٔ آن‌ها آموزش دیدند. رمزگذار هر تصویر خاکستری ۱۲۸×۱۲۸ را به نمایش ۸×۸×۸ با ۵۱۲ مقدار فشرده می‌کند. رمزگشا تصویر را بازسازی می‌کند و میانگین مربع خطای پیکسل‌ها امتیاز ناهنجاری هر تصویر است. آستانه از صدک ۹۵ خطای ۵۲ تصویر سالم اعتبارسنجی تعیین شد و در اجرای ثبت‌شده برابر **۰٫۰۱۱۷۵۴** بود. [نوت‌بوک Autoencoder](05_train_autoencoder.ipynb) · [نتایج Autoencoder](autoencoder_results.csv)

مدل **صحت ۰٫۷۰۰۰**، **F1 برابر ۰٫۰۰۰۰** و **AUROC برابر ۰٫۲۲۹۷** داشت. **هیچ‌کدام از ۱۷ عیب** را پیدا نکرد و **۴ مورد از ۵۳ کاشی سالم** را به‌اشتباه معیوب تشخیص داد. آموزش فقط با تصاویر سالم در شرایط کمبود برچسب عیب مزیت دارد. در این اجرا خطای بازسازی شاخص قابل‌اتکایی برای عیب نبود. ترک کوچک سهم کمی در میانگین خطای کل تصویر دارد و تغییر طبیعی بافت کاشی سالم می‌تواند خطای زیادی به بار آورد. صدک اعتبارسنجی نحوهٔ تعیین آستانه را مشخص می‌کند و تضمین نمی‌کند که دقیقاً ۵٪ از نمونه‌های سالم آزمون هشدار بگیرند.

[![گام ۵، منحنی‌های خطا، توزیع خطای بازسازی و ماتریس درهم‌ریختگی](autoencoder_error_dist.png)](autoencoder_error_dist.png)

[![گام ۵، تصویر اصلی و بازسازی پنج کاشی سالم و پنج کاشی معیوب](autoencoder_reconstructions.png)](autoencoder_reconstructions.png)

## گام ۶ — تعیین محل عیب با U-Net

U‑Net سه سطح کاهش و افزایش ابعاد، بخش میانی با ۱۲۸ فیلتر، اتصال‌های میان‌بر و خروجی تک‌کانالهٔ Sigmoid دارد. تصویر و ماسک در افزایش داده هم‌تراز می‌مانند و ماسک کاشی سالم کاملاً صفر است. تابع خطا ترکیبی از BCE و Dice Loss محاسبه‌شده به‌ازای هر تصویر است. آستانهٔ اصلی ساخت ماسک **۰٫۵** است و آستانهٔ دوم برای مقایسهٔ تکمیلی گزارش شد. [نوت‌بوک U-Net](06_train_unet.ipynb) · [نتایج بخش‌بندی](unet_results.csv)

| آستانه | میانگین IoU | میانگین Dice | تصاویر سالم دارای هشدار اشتباه | نرخ پیکسل مثبت کاذب روی تصاویر سالم |
| --- | ---: | ---: | ---: | ---: |
| **۰٫۵** | **۰٫۶۰۱۶** | **۰٫۷۱۶۴** | **۰ از ۵۳** | **۰٫۰۰۰۰٪** |
| ۰٫۰۵ | ۰٫۵۹۵۵ | ۰٫۷۱۵۶ | ۰ از ۵۳ | ۰٫۰۰۰۰٪ |

IoU و Dice میزان هم‌پوشانی ماسک پیش‌بینی‌شده با ماسک واقعی را روی کاشی‌های معیوب آزمون نشان می‌دهند. مدل بخش اصلی چند عیب و بخش زیادی از مسیر ترک‌های بلند را پیدا کرد. شاخه‌های نازک بعضی ترک‌ها ناقص ماندند و عیب کوچک گوشهٔ آخرین نمونه از دست رفت. مدل در بسیاری از نمونه‌ها مکان کلی عیب را مشخص می‌کند، با محدودیت در شکل دقیق نواحی کوچک و باریک. آستانهٔ پایین‌تر در این اجرا میانگین هم‌پوشانی را کمی کاهش داد.

[![گام ۶، منحنی خطای آموزش و اعتبارسنجی U-Net](unet_loss_curves.png)](unet_loss_curves.png)

[![گام ۶، تصویر اصلی، ماسک واقعی و ماسک پیش‌بینی‌شده برای پنج کاشی معیوب](unet_predictions.png)](unet_predictions.png)

## گام ۷ — مقایسهٔ یادگیری انتقالی با CNN آموزش‌دیده از ابتدا

تصاویر RGB به ۲۲۴×۲۲۴ رسیدند و با روش استاندارد MobileNetV2 پیش‌پردازش شدند. بخش استخراج ویژگی از ImageNet ثابت ماند، ۱٬۲۸۰ ویژگی برای هر تصویر استخراج شد و فقط سر دودویی با ۶۴ نورون پنهان و Dropout با نرخ ۰٫۲ آموزش دید. هر دو روش ۱٬۶۶۴ نمونهٔ آموزشی داشتند. [نوت‌بوک یادگیری انتقالی](07_transfer_learning.ipynb) · [نتایج MobileNetV2](transfer_learning_results.csv)

| روش | صحت | Precision | Recall | F1 | عیب‌های پیدا‌شده | هشدارهای اشتباه | آموزش ثبت‌شده (ثانیه) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN‑2‑BN5 گام ۴b | ۰٫۹۵۷۱ | ۰٫۹۳۷۵ | ۰٫۸۸۲۴ | ۰٫۹۰۹۱ | ۱۵ از ۱۷ | ۱ | ۲۸۸٫۲۲ |
| MobileNetV2 با بخش استخراج ویژگی ثابت | ۰٫۹۴۲۹ | ۰٫۸۴۲۱ | ۰٫۹۴۱۲ | ۰٫۸۸۸۹ | ۱۶ از ۱۷ | ۳ | ۱۶٫۱۰ |

با وجود تفاوت تصاویر ImageNet و تصاویر کاشی، ویژگی‌های ازپیش‌آموزش‌دیده نتیجهٔ رقابتی دادند و یک عیب بیشتر پیدا کردند. دو هشدار اشتباه بیشتر باعث شد F1 و صحت پایین‌تر باشند. زمان آموزش ثبت‌شده، با احتساب استخراج ویژگی آموزش و اعتبارسنجی، کوتاه‌تر بود. از **۲٬۳۴۰٬۰۳۳ پارامتر کل** فقط **۸۲٬۰۴۹ پارامتر** قابل‌آموزش بودند. زمان ۱۶٫۱۰ ثانیه به همین فرایند آموزش مربوط است و هنگام پیش‌بینی باید بخش استخراج ویژگی هم اجرا شود.

[![گام ۷، منحنی Loss مدل MobileNetV2 و ماتریس خطای دو مدل کنار هم](transfer_learning_evaluation.png)](transfer_learning_evaluation.png)

## گام ۸ — ترکیب ویژگی‌های تصویری و عددی

شاخهٔ CNN‑2‑BN5 یک بردار ۶۴ مقداری تولید می‌کند. شاخهٔ عددی هشت ویژگی استانداردشده را به دو لایهٔ ۳۲ و ۱۶ نورونی می‌دهد. بردارهای ۶۴ و ۱۶ مقداری به هم متصل می‌شوند و یک طبقه‌بند Sigmoid خروجی می‌دهد. مدل ترکیبی و CNN مستقل با تقسیم، افزایش داده و شرایط آموزش یکسان و Seed 42 آموزش دیدند. ویژگی‌های عددی از خود تصاویر کاشی به‌دست آمده‌اند. [نوت‌بوک مدل ترکیبی](08_combined_model.ipynb)

| مدل با Seed 42 | صحت | Precision | Recall | F1 | عیب‌های پیدا‌شده | هشدارهای اشتباه | کل پارامترها |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN تنها | ۰٫۹۷۱۴ | ۰٫۹۴۱۲ | ۰٫۹۴۱۲ | ۰٫۹۴۱۲ | ۱۶ از ۱۷ | ۱ | ۱۴۸٬۴۴۹ |
| CNN همراه ویژگی‌های عددی | ۰٫۹۵۷۱ | ۰٫۸۵۰۰ | ۱٫۰۰۰۰ | ۰٫۹۱۸۹ | ۱۷ از ۱۷ | ۳ | ۱۴۹٬۲۸۱ |

افزودن ویژگی‌های عددی آخرین عیب را هم پیدا کرد و Recall را به ۱٫۰۰۰۰ رساند. در عوض دو کاشی سالم دیگر به‌اشتباه معیوب شناخته شدند و F1 به‌اندازهٔ **۰٫۰۲۲۳** افت کرد. در این اجرای هم‌Seed، پوشش عیب‌ها بهتر و Precision کمتر شد. برای مقایسهٔ موردبه‌مورد می‌توان شناسهٔ همان کاشی را در CSVهای دو مدل پیدا کرد. [نتایج مقایسهٔ مستقیم](combined_seed_results.csv) · [پیش‌بینی‌های CNN تنها](predictions/combined_cnn_only_seed_pred.csv) · [پیش‌بینی‌های مدل ترکیبی](predictions/combined_model_pred.csv)

## گام ۹ — مقایسهٔ نهایی و جمع‌بندی نتایج

پیش‌بینی‌های CSV با شناسهٔ کاشی‌های آزمون تطبیق داده شدند و صحت، Precision، Recall و F1 روی همان ۷۰ کاشی محاسبه شدند. تعداد پارامترها و زمان ثبت‌شدهٔ آموزش هم در جدول آمده است. U‑Net جداگانه با معیارهای هم‌پوشانی ماسک بررسی شد. [نوت‌بوک مقایسهٔ نهایی](09_final_comparison.ipynb) · [جدول نهایی طبقه‌بندی](final_comparison.csv) · [نتایج U-Net](unet_results.csv) · [گزارش کامل](final_report.md)

| روش طبقه‌بندی | صحت | Precision | Recall | F1 | کل پارامترها | آموزش (ثانیه) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-3.1 با تصاویر اصلی آموزش | ۰٫۹۰۰۰ | ۰٫۸۵۷۱ | ۰٫۷۰۵۹ | ۰٫۷۷۴۲ | ۱۱٬۵۲۱ | ۳٫۱۵ |
| CNN-2-BN5 گام ۴b | ۰٫۹۵۷۱ | ۰٫۹۳۷۵ | ۰٫۸۸۲۴ | ۰٫۹۰۹۱ | ۱۴۸٬۴۴۹ | ۲۸۸٫۲۲ |
| Autoencoder | ۰٫۷۰۰۰ | ۰٫۰۰۰۰ | ۰٫۰۰۰۰ | ۰٫۰۰۰۰ | ۱۲۹٬۶۷۳ | ۱۰۸٫۶۴ |
| MobileNetV2 | ۰٫۹۴۲۹ | ۰٫۸۴۲۱ | ۰٫۹۴۱۲ | ۰٫۸۸۸۹ | ۲٬۳۴۰٬۰۳۳ | ۱۶٫۱۰ |
| CNN همراه ویژگی‌های عددی | ۰٫۹۵۷۱ | ۰٫۸۵۰۰ | ۱٫۰۰۰۰ | **۰٫۹۱۸۹** | ۱۴۹٬۲۸۱ | ۲۶۳٫۷۴ |

[![گام ۹، مقایسهٔ معیارها و تعداد پارامترهای مدل‌های طبقه‌بندی](final_model_comparison.png)](final_model_comparison.png)

[![گام ۹، ماتریس درهم‌ریختگی پنج روش طبقه‌بندی](final_confusion_matrices.png)](final_confusion_matrices.png)

در این ماتریس‌ها N به معنای سالم و D به معنای معیوب است. سطرها کلاس واقعی و ستون‌ها کلاس پیش‌بینی‌شده‌اند. خانهٔ پایین چپ تعداد عیب‌های ازدست‌رفته و خانهٔ بالا راست تعداد هشدارهای اشتباه را نشان می‌دهد.

**معماری و نوع ورودی.** در اجرای گام ۳، MLP‑2 با پارامترهای کمتر به F1 برابر با MLP‑3.1 منتخب رسید. ردیف MLP‑3.1 در جدول نهایی مربوط به اجرای جداگانه روی تصاویر اصلی است. در مقایسه با ۱٬۶۶۴ نمونهٔ آموزشی برای هر مدل، CNN عملکرد بهتری داشت. استفاده از الگوهای مکانی پیکسل‌ها می‌تواند این تفاوت را توضیح دهد. افزایش عمق در هر دو خانواده نتیجهٔ ثابتی نداشت و نوع منظم‌سازی روی نتیجه اثر گذاشت.

**ناهنجاری و محل عیب.** Autoencoder در زمان آموزش فقط بازسازی کاشی سالم را یاد گرفت و در آزمون همهٔ عیب‌ها را از دست داد. در این تمرین روش‌های نظارت‌شده که از برچسب عیب برای یادگیری استفاده کردند عملکرد بهتری داشتند. U‑Net محل عیب را با میانگین IoU برابر **۰٫۶۰۱۶** و Dice برابر **۰٫۷۱۶۴** تشخیص داد. ماسک‌ها بخش زیادی از ناحیهٔ عیب را پوشش دادند و روی شاخه‌های نازک و نواحی کوچک هنوز خطا دارند.

**یادگیری انتقالی و انتخاب برای کارخانه.** MobileNetV2 نسبت به CNN آموزش‌دیده از ابتدا Recall بالاتر، Precision کمتر و زمان آموزش ثبت‌شدهٔ کوتاه‌تری داشت. برای اجرای آزمایشی در کارخانه‌ای که عبور کاشی معیوب هزینهٔ بیشتری دارد، **مدل ترکیبی** گزینهٔ اول است. هر ۱۷ عیب را با **۱۴۹٬۲۸۱ پارامتر** پیدا کرد که فقط **۸۳۲ پارامتر** از CNN تنها بیشتر است. در مقایسهٔ هم‌Seed، آن یک عیب اضافی با دو هشدار اشتباه بیشتر همراه بود. اگر اولویت F1 یا کاهش بار بررسی دستی باشد، CNN تنها در گام ۸ با F1 برابر **۰٫۹۴۱۲** در برابر **۰٫۹۱۸۹** انتخاب مناسب‌تری است. برای تصمیم واقعی باید زمان استنتاج و هزینهٔ هر دو خطا روی خط تولید سنجیده شود.

**مقایسه با پیاده‌سازی هم‌کلاسی‌ها.** روی دقیقاً همان تقسیم تصاویر، MLP منتخب و MobileNetV2 آن‌ها به F1 برابر **۰٫۸۸۲۴** و **۰٫۹۰۹۱** رسیدند که از نتایج متناظر این پروژه بالاترند. در این پروژه CNN منتخب (**۰٫۹۰۹۱ در برابر ۰٫۶۸۹۷**)، مدل ترکیبی (**۰٫۹۱۸۹ در برابر ۰٫۷۳۳۳**) و Dice مدل U-Net (**۰٫۷۱۶۴ در برابر ۰٫۵۳۳۷**) امتیاز بالاتری داشتند. Autoencoder آن‌ها دو عیب را تشخیص داد و اندازه‌های مختلف فضای فشرده و نرمال‌سازی هر تصویر را بررسی کرد. اختلاف پیش‌پردازش و آموزش اجازه نمی‌دهد تفاوت را به یک تغییر مشخص نسبت دهیم.

## اجرای پروژه

۱. دادهٔ Tile را در `data/tile/` قرار دهید تا زیرپوشه‌های `train/`، `test/` و `ground_truth/` در آن باشند.

۲. نوت‌بوک‌ها را در Jupyter از ریشهٔ ریپو اجرا کنید. کتابخانه‌های مورد استفاده TensorFlow/Keras، NumPy، Pillow، scikit-image، scikit-learn و Matplotlib هستند. گام‌های ۱ تا ۸ را به‌ترتیب انجام دهید و قبل از گام ۷، گام ۴b را اجرا کنید. برای آموزش مجدد U‑Net در گام ۶، `TRAIN_UNET = True` را تنظیم کنید.

۳. گام ۹ را برای ساخت مجدد جدول و نمودارها از خروجی‌های ذخیره‌شده اجرا کنید. با اعمال اصلاح ذخیرهٔ پیش‌بینی‌ها، هر نوت‌بوک زمان ارزیابی CSV مدل خودش را در `predictions/` به‌روز می‌کند تا گزارش نهایی نتیجهٔ جدید را بخواند. [پیش‌بینی‌ها](predictions/) · [وزن مدل‌ها](models/) · [CSV ویژگی‌ها](features.csv)

مشخصات سخت‌افزار، نسخهٔ کتابخانه‌ها، Seed و تنظیمات آموزش در گزارش ثبت شده‌اند. مجموعهٔ آزمون فقط ۱۷ عیب دارد و مقایسهٔ گام ۸ تنها برای یک Seed ثبت شده است. در جریان توسعه، بعضی خروجی‌های آزمون پیش از اصلاح‌های بعدی Autoencoder و U‑Net بررسی شدند. ارزیابی مستقل به مجموعهٔ آزمون تازه‌ای نیاز دارد که پیش‌پردازش، معماری و آستانه‌های مدل قبل از استفاده از آن مشخص شده باشند. [گزارش نهایی](final_report.md)
