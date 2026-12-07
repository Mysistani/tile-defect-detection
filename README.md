# Tile Defect Detection

The dataset audit CLI reports image counts for the Tile category of [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). It uses the Python standard library and reads the official train and test splits in place.

## Run the audit

From the repository root, pass the path to your existing `tile` directory, which directly contains `train/` and `test/`. Keep the dataset outside the Git checkout.

```sh
python -m tile_defect_detection.audit --data-dir "/path/to/tile"
```

The audit counts `.png` files directly inside `train/good`, `test/good`, and each other immediate subdirectory of `test`. The defect total sums those other test directories. Annotations in `ground_truth/` are excluded. If the dataset root, `train/good`, or `test/good` is missing or is a file, the command prints an error to stderr and exits with status `1`.

## Run the tests

```sh
python -m unittest discover -s tests -v
```

The tests build a temporary dataset layout and check the counts and error behavior.
