# Tile Defect Detection

Initializes the repository for experiments with the MVTec AD Tile dataset.


Prepared a reproducible 60/20/20 stratified split and saved it in `splits.csv`.

Added training-only augmentation using 90°, 180°, and 270° rotations and horizontal flips, with identical transformations applied to each corresponding defect mask.

Completed Phase 1 by resizing images and masks to 128×128 and previewing five normal tiles, five defective tiles, and their ground-truth masks.

Completed Phase 2 by extracting eight grayscale features from all 347 original tiles and fitting the feature scaler on the 208 training tiles only.

Compared three regularization variants of MLP-3 using StandardScaler and a fixed data split. MLP-3.1, with dropout and without batch normalization, was selected by validation loss and matched MLP-2's test F1 of 0.828. Removing dropout from MLP-3.1 lowered test F1 to 0.690 in this run.

Completed Phase 4 by training three CNN architectures on grayscale tile images, applying augmentation only to training samples, and reporting loss curves, confusion matrices, parameter counts, training times, and test metrics on the fixed split.

Extended the Phase 4 CNN ablation to compare batch normalization after convolutions 2, 4, and 5 versus after all five convolutions, with and without dropout.

Compared MLP-3.1 on original, repeated, and geometrically augmented training samples using the same initial weights and fixed validation and test splits.