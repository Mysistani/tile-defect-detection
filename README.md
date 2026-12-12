# Tile Defect Detection

[فارسی](#فارسی) · [Figures and data](#figures-and-data)

An Artificial Intelligence and Expert Systems course project on visual quality inspection for ceramic tiles. It compares five ways to classify a tile as normal or defective and uses a separate U-Net model to locate defects at pixel level. The MLP, CNN, Autoencoder and U-Net were implemented in Python with Keras and TensorFlow. MobileNetV2 uses pretrained ImageNet weights.

## Dataset and experiment setup

Only the **Tile** category of [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) is used. It contains 347 original tiles, including 263 normal and 84 defective images. The defect types are crack, glue strip, gray stroke, oil and rough. A stratified split with seed 42 assigns each original tile to exactly one set.

| Split | Normal | Defective | Total |
| --- | ---: | ---: | ---: |
| Training | 158 | 50 | 208 |
| Validation | 52 | 17 | 69 |
| Test | 53 | 17 | 70 |

All classification scores use the same test images and treat **defective** as the positive class. Where augmentation is enabled, four orientations (0°, 90°, 180° and 270°) and their horizontal flips give eight views per training tile. Augmentation starts after the split and leaves validation and test images at their original orientation. The assignment's split is documented in [splits.csv](splits.csv) and differs from the official MVTec AD benchmark split.

## Implementation stages

| Stage | Implementation and deliverables |
| --- | --- |
| [1. Prepare data](01_prepare_data.ipynb) | Label normal tiles as 0 and defective tiles as 1, match defects to their masks, and resize to 128×128. Resize masks with nearest-neighbor interpolation and apply the same transforms to each image and mask during augmentation. Show five normal tiles, five defective tiles and their ground-truth masks. |
| [2. Extract features](02_extract_features.ipynb) | Compute eight grayscale features per tile: mean, standard deviation, median, 10th and 90th percentiles, Shannon entropy, Canny edge-pixel ratio and contrast `(P95 − P5) / (P95 + P5 + ε)`. Save [features.csv](features.csv) and fit StandardScaler on training rows only. |
| [3. Train MLPs](03_train_mlp.ipynb) | Compare hidden layers of 16, 64 → 32 and 128 → 64 → 32 units, including variants with BatchNorm and Dropout (0.3). Train the binary classifiers with BCE and select the model by validation loss. Save loss curves, test metrics and trainable parameter counts. Compare original, repeated and geometrically augmented training data with the same initial weights. |
| [4. Train CNNs](04_train_cnn.ipynb) | Compare a two-convolution CNN with five-convolution variants using 3×3 filters, max pooling and global average pooling. Test the placement of BatchNorm and the effect of Dropout, and record loss curves, confusion matrices, parameters and time. Train and export the selected CNN-2-BN5 in [Phase 4b](04b_best_cnn.ipynb). |
| [5. Detect anomalies](05_train_autoencoder.ipynb) | Train a convolutional Autoencoder only on normal training images. Score each tile by mean squared reconstruction error and set the cutoff at the 95th percentile of errors on normal validation images. Plot the error distributions and compare original and reconstructed images for five normal and five defective tiles. |
| [6. Locate defects](06_train_unet.ipynb) | Train a three-level U-Net with skip connections and a single-channel mask output. Use BCE plus per-image Dice loss and all-zero masks for normal tiles. Binarize predictions at the assignment threshold of 0.5. Report mean IoU and Dice on defective tiles and false detections on normal tiles. Show the original image, true mask and predicted mask for five examples. |
| [7. Use transfer learning](07_transfer_learning.ipynb) | Resize to 224×224 RGB, apply MobileNetV2 preprocessing and freeze the ImageNet backbone. Extract features once and train a binary head. Compare its accuracy, F1 and recorded training time with the selected CNN trained from scratch. |
| [8. Combine image and numerical features](08_combined_model.ipynb) | Concatenate a CNN image branch and a small MLP branch that receives eight statistics from the same tile. Compare the combined model with a standalone CNN trained under the same split, seed and augmentation settings. |
| [9. Compare and report](09_final_comparison.ipynb) | Match saved test predictions to tile IDs, calculate classification metrics, export a CSV, a comparison chart and confusion matrices, and summarize U-Net separately. The final report addresses the seven questions in the assignment. |

The recorded training setup used Adam with learning rate 0.001, batches of 16, up to 60 epochs and early stopping on validation loss with patience 7. The report lists the recorded hardware and package versions. [Final report](final_report.md)

## Recorded results

| Classification method | Accuracy | Precision | Recall | F1 | Total parameters | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-3.1, original tiles | 0.9000 | 0.8571 | 0.7059 | 0.7742 | 11,521 | 3.15 |
| CNN-2-BN5, Phase 4b | 0.9571 | 0.9375 | 0.8824 | 0.9091 | 148,449 | 288.22 |
| Autoencoder | 0.7000 | 0.0000 | 0.0000 | 0.0000 | 129,673 | 108.64 |
| MobileNetV2 | 0.9429 | 0.8421 | 0.9412 | 0.8889 | 2,340,033 | 16.10 |
| CNN + numerical features | 0.9571 | 0.8500 | 1.0000 | **0.9189** | 149,281 | 263.74 |

The MLP row is the original-tile run saved in the final table. Phase 3 selected the same architecture by validation loss and recorded F1 of 0.8276 in a separate run. MobileNetV2 trained 82,049 parameters in its head. Its recorded time includes frozen feature extraction on the training and validation sets, and the times in the table are measurements from these runs. [Results CSV](final_comparison.csv) · [Comparison chart](final_model_comparison.png) · [Confusion matrices](final_confusion_matrices.png)

**U-Net segmentation.** At threshold 0.5, mean IoU was **0.6016** and mean Dice was **0.7164** on defective tiles. No defect pixels were predicted on the 53 normal test tiles in this run. The supplementary threshold of 0.05 gave IoU of 0.5955 and Dice of 0.7156. [Segmentation results](unet_results.csv) · [Mask examples](unet_predictions.png)

### Figures and data

Select a figure to open the full-size PNG on GitHub.

[![Final classification metrics and parameter counts on the test set](final_model_comparison.png)](final_model_comparison.png)

[![Confusion matrices for the five classification methods on the test set](final_confusion_matrices.png)](final_confusion_matrices.png)

<details>
<summary>U-Net examples with source tiles, ground-truth masks and predicted masks</summary>

[![U-Net segmentation examples with the original tile, ground truth and prediction](unet_predictions.png)](unet_predictions.png)

</details>

| What to compare | Figures | Data |
| --- | --- | --- |
| Final classification results | [Metric chart](final_model_comparison.png) · [Confusion matrices](final_confusion_matrices.png) | [Final table](final_comparison.csv) · [Predictions by tile ID](predictions/) |
| Standalone CNN vs. CNN with numerical features (Phase 8, same seed) | | [Paired results](combined_seed_results.csv) · [Standalone predictions](predictions/combined_cnn_only_seed_pred.csv) · [Combined predictions](predictions/combined_model_pred.csv) |
| MLP depth and augmentation | [MLP loss curves](mlp_loss_curves.png) | [Architecture results](mlp_results.csv) · [Augmentation experiment](mlp_augmentation_results.csv) |
| CNN depth, BatchNorm and Dropout | [CNN evaluation](cnn_evaluation.png) · [BatchNorm comparison](cnn_bn_ablation_evaluation.png) | [CNN results](cnn_results.csv) · [BatchNorm and Dropout results](cnn_bn_ablation_results.csv) |
| Autoencoder | [Error distribution](autoencoder_error_dist.png) · [Reconstructions](autoencoder_reconstructions.png) | [Anomaly detection results](autoencoder_results.csv) |
| U-Net | [Mask examples](unet_predictions.png) · [Loss curves](unet_loss_curves.png) | [IoU, Dice and false detections](unet_results.csv) |
| Transfer learning vs. the Phase 4b CNN | [Evaluation figure](transfer_learning_evaluation.png) | [MobileNetV2 results](transfer_learning_results.csv) · [Phase 4b CNN results](best_cnn_results.csv) |

### What the comparisons showed

- **MLP architecture and augmentation.** MLP-2 and the validation-selected MLP-3.1 tied at test F1 of 0.8276 in Phase 3. MLP-2 used 2,689 trainable parameters compared with 11,521. Removing Dropout from MLP-3.1 reduced F1 to 0.6897 in that experiment. Repetition and geometric augmentation both achieved F1 of 0.8750 in a separate experiment, so these transformations showed no additional benefit over repetition for the eight numerical features. [MLP results](mlp_results.csv) · [Augmentation experiment](mlp_augmentation_results.csv)
- **CNN versus MLP and network depth.** With 1,664 training views in each run, CNN-2-BN5 reached F1 of 0.9091 and detected 15 of 17 defects, compared with 0.8750 and 14 of 17 for MLP-3.1. Spatial features learned from pixels may explain part of the difference. Increasing depth alone gave mixed results. The plain CNN-2 predicted all test tiles as normal, and enabling BatchNorm after all five convolutions gave the best recorded validation loss among the CNN variants. [CNN ablation](cnn_bn_ablation_results.csv)
- **Autoencoder versus supervised models.** The Autoencoder learns to reconstruct normal tiles without defect labels during training. It detected 0 of 17 defects and raised 4 false alarms. Its AUROC was 0.2297. Averaging error over the full image can hide small local defects, which helps explain why this reconstruction score performed poorly. [Autoencoder results](autoencoder_results.csv) · [Error distribution](autoencoder_error_dist.png)
- **Transfer learning versus training from scratch.** Compared with the Phase 4b CNN, MobileNetV2 detected 16 instead of 15 defects and raised 3 instead of 1 false alarms. The scratch CNN therefore had the higher F1 in these runs, and the frozen-backbone approach had the shorter recorded training time. [Transfer learning results](transfer_learning_results.csv)
- **Effect of combining features.** In the paired Phase 8 run at seed 42, the standalone CNN detected 16 of 17 defects with 1 false alarm and F1 of **0.9412**. The combined model detected all 17 with 3 false alarms and F1 of **0.9189**. The numerical inputs come from the same images, and this one run shows a recall gain at the cost of more false alarms. The Phase 4b CNN in the main table comes from a separate run. [Paired results](combined_seed_results.csv)
- **Choice for a factory pilot.** If missed defects carry the greater cost, the combined model is the first candidate to evaluate. In the paired run it caught one more defect with 832 more parameters and two additional false alarms. The standalone CNN is the stronger candidate if the priority is F1 or a lower manual review load. Inference latency and the costs of both error types would need to be measured on the production line.

### Comparison with a peer implementation

The peer coursework used the same 347 images and exactly the same split. Its validation-selected MLP achieved F1 of 0.8824, and its MobileNetV2 achieved 0.9091, both higher than the corresponding recorded results here. This implementation achieved higher recorded scores for the selected CNN (0.9091 vs. 0.6897), combined model (0.9189 vs. 0.7333), and U-Net Dice (0.7164 vs. 0.5337). The peer Autoencoder detected two defects and examined alternative bottleneck sizes and image normalization. The implementations differ in preprocessing and training settings, so these comparisons do not isolate the effect of any single change.

## Run and inspect the project

1. Extract the Tile dataset under `data/tile/` so it contains `train/`, `test/` and `ground_truth/`.
2. From the repository root, open the notebooks in Jupyter. The notebooks use TensorFlow/Keras, NumPy, Pillow, scikit-image, scikit-learn and Matplotlib.
3. Run stages 1 through 8 in order, including 4b before stages 7 and 9. To retrain U-Net, set `TRAIN_UNET = True` in stage 6. With the saved weights, stage 6 can also evaluate the existing model.
4. Run stage 9 to regenerate the report and figures. It can run with the recorded outputs already in the repository. When the updated model notebooks are rerun, they refresh their own prediction CSVs in [predictions/](predictions/).

The deliverables include the notebooks, [feature CSV](features.csv), [model weights](models/), [comparison figures](final_confusion_matrices.png) and [final report](final_report.md). The test set contains 70 tiles and 17 defects. Earlier test outputs were inspected during development before later Autoencoder and U-Net revisions, so an independent evaluation requires a fresh holdout with the architecture and thresholds fixed in advance.

---

## فارسی

# تشخیص عیب کاشی

این پروژه برای درس هوش مصنوعی و سیستم‌های خبره انجام شد. مسئله از کنترل کیفیت در کارخانهٔ کاشی شروع می‌شود. پنج روش برای تشخیص سالم یا معیوب بودن کاشی مقایسه شده‌اند و یک مدل جداگانهٔ U-Net محل عیب را در سطح پیکسل مشخص می‌کند. مدل‌های MLP، CNN، Autoencoder و U-Net با Python و Keras روی TensorFlow پیاده‌سازی شده‌اند. MobileNetV2 از وزن‌های ازپیش‌آموزش‌دیدهٔ ImageNet استفاده می‌کند.

## داده‌ها و تنظیم آزمایش

فقط دستهٔ **Tile** از مجموعه‌دادهٔ [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) استفاده شده است. این دسته ۳۴۷ تصویر اصلی دارد، شامل ۲۶۳ کاشی سالم و ۸۴ کاشی معیوب. نوع عیب شامل ترک، رد چسب، رد خاکستری، لکهٔ روغن و زبری سطح است. تقسیم طبقه‌بندی‌شده با Seed 42 هر تصویر اصلی را دقیقاً به یکی از سه بخش اختصاص می‌دهد.

| بخش | سالم | معیوب | مجموع |
| --- | ---: | ---: | ---: |
| آموزش | ۱۵۸ | ۵۰ | ۲۰۸ |
| اعتبارسنجی | ۵۲ | ۱۷ | ۶۹ |
| آزمون | ۵۳ | ۱۷ | ۷۰ |

همهٔ روش‌های طبقه‌بندی روی همان تصاویر آزمون سنجیده شده‌اند و «معیوب» کلاس مثبت است. در گام‌هایی که افزایش داده دارند، تصویر اصلی، سه چرخش ۹۰، ۱۸۰ و ۲۷۰ درجه و آینهٔ افقی هر کدام، هشت نسخه از هر کاشی آموزشی می‌سازند. افزایش داده بعد از تقسیم و فقط روی آموزش اجرا می‌شود. این تقسیم مخصوص تمرین است و با تقسیم رسمی معیار MVTec AD فرق دارد. [splits.csv](splits.csv)

## مراحل پیاده‌سازی

| گام | کار انجام‌شده و خروجی |
| --- | --- |
| [۱. آماده‌سازی داده](01_prepare_data.ipynb) | برچسب ۰ برای سالم و ۱ برای معیوب، تطبیق تصویر معیوب با ماسک و تغییر اندازه به ۱۲۸×۱۲۸. ماسک با نزدیک‌ترین همسایه تغییر اندازه می‌یابد و در افزایش داده همان تبدیلی را می‌گیرد که روی تصویر اعمال می‌شود. پنج کاشی سالم، پنج کاشی معیوب و ماسک‌های واقعی نمایش داده می‌شوند. |
| [۲. استخراج ویژگی](02_extract_features.ipynb) | استخراج هشت ویژگی خاکستری شامل میانگین، انحراف معیار، میانه، صدک دهم، صدک نودم، آنتروپی شانون، نسبت پیکسل‌های لبه با Canny و کنتراست با فرمول `(P95 − P5) / (P95 + P5 + ε)`. ذخیرهٔ [features.csv](features.csv) و فیت StandardScaler فقط روی آموزش. |
| [۳. آموزش MLP](03_train_mlp.ipynb) | مقایسهٔ معماری‌های ۱۶، ۶۴ ← ۳۲ و ۱۲۸ ← ۶۴ ← ۳۲ نورونی در لایه‌های پنهان، با گونه‌های دارای BatchNorm و Dropout با نرخ ۰٫۳. آموزش با BCE، انتخاب با خطای اعتبارسنجی و ثبت منحنی Loss، معیارهای آزمون و تعداد پارامترهای قابل‌آموزش. مقایسهٔ دادهٔ اصلی، تکرارشده و افزایش‌یافته با وزن‌های اولیهٔ یکسان. |
| [۴. آموزش CNN](04_train_cnn.ipynb) | مقایسهٔ CNN دوکانولوشنی با نسخه‌های پنج‌کانولوشنی، با فیلترهای ۳×۳، Max Pooling و Global Average Pooling. بررسی اثر محل BatchNorm و حضور Dropout. ثبت Loss، ماتریس درهم‌ریختگی، پارامترها و زمان آموزش. مدل منتخب CNN-2-BN5 در [گام ۴b](04b_best_cnn.ipynb) آموزش و خروجی آن ذخیره می‌شود. |
| [۵. تشخیص ناهنجاری](05_train_autoencoder.ipynb) | آموزش Autoencoder کانولوشنی فقط با تصاویر سالم آموزش. امتیاز هر کاشی از میانگین مربع خطای بازسازی و آستانه از صدک ۹۵ خطای تصاویر سالم اعتبارسنجی می‌آید. توزیع خطا و بازسازی پنج تصویر سالم و پنج تصویر معیوب نمایش داده می‌شود. |
| [۶. تعیین محل عیب](06_train_unet.ipynb) | آموزش U-Net سه‌سطحی با اتصال‌های میان‌بر، خروجی تک‌کاناله، ماسک صفر برای کاشی سالم و تابع خطای ترکیبی شامل BCE و Dice Loss محاسبه‌شده به‌ازای هر تصویر. تبدیل خروجی به ماسک با آستانهٔ ۰٫۵، گزارش IoU و Dice برای کاشی‌های معیوب و نرخ تشخیص اشتباه برای سالم‌ها، و نمایش پنج نمونهٔ تصویر اصلی، ماسک واقعی و ماسک پیش‌بینی‌شده. |
| [۷. یادگیری انتقالی](07_transfer_learning.ipynb) | تبدیل تصاویر به RGB با اندازهٔ ۲۲۴×۲۲۴ و اعمال پیش‌پردازش MobileNetV2. ثابت نگه‌داشتن بخش ImageNet، استخراج یک‌بارهٔ ویژگی‌ها، آموزش سر دودویی و مقایسهٔ Accuracy، F1 و زمان ثبت‌شده با CNN آموزش‌دیده از ابتدا. |
| [۸. ترکیب تصویر و دادهٔ عددی](08_combined_model.ipynb) | الحاق خروجی شاخهٔ CNN و شاخهٔ کوچک MLP که هشت ویژگی همان تصویر را می‌گیرد. مقایسه با CNN تنها با تقسیم داده، Seed و افزایش دادهٔ یکسان. |
| [۹. مقایسه و گزارش](09_final_comparison.ipynb) | تطبیق پیش‌بینی‌های ذخیره‌شده با شناسهٔ کاشی، محاسبهٔ معیارهای طبقه‌بندی، ساخت CSV نهایی و نمودار و ماتریس‌های درهم‌ریختگی، و گزارش جداگانهٔ U-Net. گزارش نهایی به هفت پرسش صورت پروژه پاسخ می‌دهد. |

تنظیمات ثبت‌شده شامل Adam با نرخ یادگیری ۰٫۰۰۱، اندازهٔ دستهٔ ۱۶، حداکثر ۶۰ دوره و توقف زودهنگام بر اساس خطای اعتبارسنجی با صبر ۷ دوره بود. مشخصات سخت‌افزار و نسخهٔ کتابخانه‌ها در گزارش آمده‌اند. [گزارش نهایی](final_report.md)

## نتایج ثبت‌شده

| روش طبقه‌بندی | صحت | Precision | Recall | F1 | کل پارامترها | زمان آموزش (ثانیه) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-3.1 با کاشی‌های اصلی | ۰٫۹۰۰۰ | ۰٫۸۵۷۱ | ۰٫۷۰۵۹ | ۰٫۷۷۴۲ | ۱۱٬۵۲۱ | ۳٫۱۵ |
| CNN-2-BN5 در گام ۴b | ۰٫۹۵۷۱ | ۰٫۹۳۷۵ | ۰٫۸۸۲۴ | ۰٫۹۰۹۱ | ۱۴۸٬۴۴۹ | ۲۸۸٫۲۲ |
| Autoencoder | ۰٫۷۰۰۰ | ۰٫۰۰۰۰ | ۰٫۰۰۰۰ | ۰٫۰۰۰۰ | ۱۲۹٬۶۷۳ | ۱۰۸٫۶۴ |
| MobileNetV2 | ۰٫۹۴۲۹ | ۰٫۸۴۲۱ | ۰٫۹۴۱۲ | ۰٫۸۸۸۹ | ۲٬۳۴۰٬۰۳۳ | ۱۶٫۱۰ |
| CNN همراه با ویژگی‌های عددی | ۰٫۹۵۷۱ | ۰٫۸۵۰۰ | ۱٫۰۰۰۰ | **۰٫۹۱۸۹** | ۱۴۹٬۲۸۱ | ۲۶۳٫۷۴ |

ردیف MLP از اجرای ثبت‌شده روی تصاویر اصلی در جدول نهایی آمده است. در گام ۳ همین معماری بر اساس خطای اعتبارسنجی انتخاب شد و در اجرای دیگری F1 برابر ۰٫۸۲۷۶ گرفت. از کل پارامترهای MobileNetV2، فقط ۸۲٬۰۴۹ پارامتر سر مدل آموزش دیدند. زمان ثبت‌شدهٔ آن استخراج ویژگی‌های آموزش و اعتبارسنجی را هم در بر می‌گیرد. [جدول نتایج](final_comparison.csv) · [نمودار مقایسه](final_model_comparison.png) · [ماتریس‌های درهم‌ریختگی](final_confusion_matrices.png)

**بخش‌بندی با U-Net.** در آستانهٔ ۰٫۵، میانگین **IoU برابر ۰٫۶۰۱۶** و میانگین **Dice برابر ۰٫۷۱۶۴** روی کاشی‌های معیوب بود. در این اجرا روی ۵۳ کاشی سالم هیچ پیکسلی معیوب تشخیص داده نشد. در آستانهٔ تکمیلی ۰٫۰۵، IoU برابر ۰٫۵۹۵۵ و Dice برابر ۰٫۷۱۵۶ بود. [نتایج بخش‌بندی](unet_results.csv) · [نمونهٔ ماسک‌ها](unet_predictions.png)

### تصاویر و داده‌های مقایسه

با کلیک روی هر تصویر می‌توانید فایل PNG را در اندازهٔ کامل در GitHub باز کنید.

[![نمودار معیارهای طبقه‌بندی و تعداد پارامترهای مدل‌ها](final_model_comparison.png)](final_model_comparison.png)

[![ماتریس‌های درهم‌ریختگی پنج روش طبقه‌بندی روی مجموعهٔ آزمون](final_confusion_matrices.png)](final_confusion_matrices.png)

<details>
<summary>نمونه‌های U-Net شامل تصویر اصلی، ماسک واقعی و ماسک پیش‌بینی‌شده</summary>

[![نمونه‌های بخش‌بندی U-Net با تصویر اصلی، ماسک واقعی و ماسک پیش‌بینی‌شده](unet_predictions.png)](unet_predictions.png)

</details>

| موضوع مقایسه | تصاویر | داده‌ها |
| --- | --- | --- |
| نتایج نهایی مدل‌های طبقه‌بندی | [نمودار معیارها](final_model_comparison.png) · [ماتریس‌های درهم‌ریختگی](final_confusion_matrices.png) | [جدول نهایی](final_comparison.csv) · [پیش‌بینی‌ها به تفکیک شناسهٔ کاشی](predictions/) |
| CNN تنها در برابر مدل ترکیبی در گام ۸ با Seed یکسان | | [جدول مقایسهٔ مستقیم](combined_seed_results.csv) · [پیش‌بینی CNN تنها](predictions/combined_cnn_only_seed_pred.csv) · [پیش‌بینی مدل ترکیبی](predictions/combined_model_pred.csv) |
| عمق و افزایش داده در MLP | [منحنی‌های Loss](mlp_loss_curves.png) | [نتایج معماری‌ها](mlp_results.csv) · [آزمایش افزایش داده](mlp_augmentation_results.csv) |
| عمق، BatchNorm و Dropout در CNN | [ارزیابی CNN](cnn_evaluation.png) · [نمودار مقایسهٔ BatchNorm](cnn_bn_ablation_evaluation.png) | [نتایج CNN](cnn_results.csv) · [نتایج BatchNorm و Dropout](cnn_bn_ablation_results.csv) |
| Autoencoder | [توزیع خطا](autoencoder_error_dist.png) · [نمونه‌های بازسازی](autoencoder_reconstructions.png) | [نتایج تشخیص ناهنجاری](autoencoder_results.csv) |
| U-Net | [نمونهٔ ماسک‌ها](unet_predictions.png) · [منحنی‌های Loss](unet_loss_curves.png) | [IoU، Dice و تشخیص اشتباه](unet_results.csv) |
| یادگیری انتقالی در برابر CNN گام ۴b | [تصویر ارزیابی](transfer_learning_evaluation.png) | [نتایج MobileNetV2](transfer_learning_results.csv) · [نتایج CNN گام ۴b](best_cnn_results.csv) |

### نتیجه‌گیری از مقایسه‌ها

- **معماری و افزایش دادهٔ MLP.** در گام ۳، MLP‑2 و MLP‑3.1 منتخب هر دو F1 برابر ۰٫۸۲۷۶ گرفتند. MLP‑2 با ۲٬۶۸۹ پارامتر قابل‌آموزش سبک‌تر از مدل ۱۱٬۵۲۱ پارامتری بود. در آن آزمایش، حذف Dropout از MLP‑3.1 امتیاز را به ۰٫۶۸۹۷ رساند. در آزمایش جداگانه، تکرار سادهٔ داده و افزایش هندسی هر دو به ۰٫۸۷۵۰ رسیدند. برای این هشت ویژگی عددی، چرخش و آینه‌سازی نسبت به تکرار ساده مزیت اضافه‌ای نشان ندادند. [نتایج MLP](mlp_results.csv) · [آزمایش افزایش داده](mlp_augmentation_results.csv)
- **مقایسهٔ CNN، MLP و اثر عمق.** با ۱٬۶۶۴ نمونهٔ آموزشی در هر اجرا، CNN‑2‑BN5 با F1 برابر ۰٫۹۰۹۱ توانست ۱۵ عیب از ۱۷ عیب را تشخیص دهد. MLP‑3.1 با F1 برابر ۰٫۸۷۵۰ توانست ۱۴ عیب را پیدا کند. یادگیری الگوهای مکانی از پیکسل‌ها می‌تواند بخشی از این اختلاف را توضیح دهد. افزایش عمق به‌تنهایی نتیجهٔ ثابتی نداشت. CNN‑2 ساده همهٔ تصاویر آزمون را سالم تشخیص داد و افزودن BatchNorm بعد از هر پنج کانولوشن بهترین خطای اعتبارسنجی ثبت‌شده را در میان نسخه‌های CNN به دست آورد. [آزمایش معماری CNN](cnn_bn_ablation_results.csv)
- **Autoencoder در برابر مدل‌های نظارت‌شده.** مدل بازسازی تصاویر سالم را بدون برچسب عیب در آموزش یاد می‌گیرد. در آزمون از ۱۷ عیب هیچ‌کدام را پیدا نکرد، ۴ هشدار اشتباه داد و AUROC آن ۰٫۲۲۹۷ شد. میانگین‌گیری خطا روی کل تصویر می‌تواند اثر عیب‌های کوچک و موضعی را کم‌رنگ کند. [نتایج Autoencoder](autoencoder_results.csv) · [توزیع خطا](autoencoder_error_dist.png)
- **یادگیری انتقالی در برابر آموزش از ابتدا.** MobileNetV2 در مقایسه با CNN گام ۴b یک عیب بیشتر پیدا کرد، ۱۶ در برابر ۱۵، و دو هشدار اشتباه بیشتر داد، ۳ در برابر ۱. CNN آموزش‌دیده از ابتدا F1 بالاتری داشت و روش با backbone ثابت زمان آموزش ثبت‌شدهٔ کوتاه‌تری داشت. [نتایج یادگیری انتقالی](transfer_learning_results.csv)
- **اثر ترکیب ویژگی‌ها.** در مقایسهٔ گام ۸ با Seed 42، CNN تنها ۱۶ عیب از ۱۷ عیب را با یک هشدار اشتباه و F1 برابر **۰٫۹۴۱۲** پیدا کرد. مدل ترکیبی هر ۱۷ عیب را با ۳ هشدار اشتباه و F1 برابر **۰٫۹۱۸۹** پیدا کرد. ویژگی‌های عددی از همان تصاویر آمده‌اند. در این اجرای ثبت‌شده، Recall بالاتر با هشدارهای اشتباه بیشتری همراه بود. ردیف CNN گام ۴b در جدول اصلی از اجرای دیگری آمده است. [نتایج مقایسهٔ مستقیم](combined_seed_results.csv)
- **انتخاب برای آزمایش در کارخانه.** اگر عبور کاشی معیوب هزینهٔ بیشتری داشته باشد، مدل ترکیبی گزینهٔ اول برای ارزیابی آزمایشی است. در اجرای مستقیم با ۸۳۲ پارامتر بیشتر، یک عیب بیشتر پیدا کرد و دو هشدار اشتباه بیشتر داد. اگر F1 یا کاهش بررسی دستی اولویت داشته باشد، CNN تنها انتخاب قوی‌تری است. زمان استنتاج و هزینهٔ هر دو نوع خطا باید روی خط تولید سنجیده شوند.

### مقایسه با یک پیاده‌سازی دیگر از همین تمرین

پیاده‌سازی هم‌کلاسی‌ها دقیقاً از همان ۳۴۷ تصویر و همان تقسیم استفاده کرد. MLP منتخب آن‌ها به F1 برابر ۰٫۸۸۲۴ و MobileNetV2 به ۰٫۹۰۹۱ رسیدند که از نتایج متناظر این پروژه بالاترند. در این پروژه امتیازهای ثبت‌شدهٔ CNN منتخب (۰٫۹۰۹۱ در برابر ۰٫۶۸۹۷)، مدل ترکیبی (۰٫۹۱۸۹ در برابر ۰٫۷۳۳۳) و Dice مدل U-Net (۰٫۷۱۶۴ در برابر ۰٫۵۳۳۷) بالاتر بودند. Autoencoder آن‌ها دو عیب را پیدا کرد و اندازه‌های مختلف فضای فشرده و نرمال‌سازی تصویر را آزمود. اختلاف پیش‌پردازش و تنظیمات آموزش اجازه نمی‌دهد تفاوت نتایج را به یک تغییر مشخص نسبت دهیم.

## اجرا و فایل‌های تحویلی

۱. دادهٔ Tile را در `data/tile/` قرار دهید تا زیرپوشه‌های `train/`، `test/` و `ground_truth/` در آن باشند.

۲. نوت‌بوک‌ها را در Jupyter از ریشهٔ ریپو اجرا کنید. کتابخانه‌های مورد استفاده TensorFlow/Keras، NumPy، Pillow، scikit-image، scikit-learn و Matplotlib هستند.

۳. گام‌های ۱ تا ۸ را به‌ترتیب اجرا کنید و گام ۴b را پیش از گام‌های ۷ و ۹ اجرا کنید. برای آموزش مجدد U-Net در گام ۶، `TRAIN_UNET = True` را تنظیم کنید. همین گام با وزن‌های ذخیره‌شده می‌تواند مدل فعلی را ارزیابی کند.

۴. برای بازسازی گزارش و نمودارها، گام ۹ را اجرا کنید. این گام با خروجی‌های ثبت‌شدهٔ ریپو هم قابل اجراست. با اجرای دوبارهٔ نوت‌بوک‌های به‌روزشدهٔ مدل‌ها، هرکدام CSV پیش‌بینی خودش را در [predictions/](predictions/) به‌روز می‌کند.

فایل‌های تحویلی شامل نوت‌بوک‌ها، [CSV ویژگی‌ها](features.csv)، [وزن مدل‌ها](models/)، [نمودارهای ارزیابی](final_confusion_matrices.png) و [گزارش نهایی](final_report.md) هستند. مجموعهٔ آزمون ۷۰ کاشی و ۱۷ عیب دارد. خروجی بعضی آزمون‌ها در جریان توسعه، پیش از اصلاح‌های بعدی Autoencoder و U-Net، بررسی شده بود. برای ارزیابی مستقل باید تصاویر تازه‌ای کنار گذاشته شوند و معماری و آستانه‌ها پیش از آزمون مشخص باشند.
