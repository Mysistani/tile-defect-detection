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

## Run and test in PyCharm

1. Open the repository root as the project. Search **Settings** for **Python Interpreter** and select an installed Python 3 interpreter or create a local virtual environment using it. The audit and tests use the standard library.
2. Select **Audit Tile Dataset** in the Run menu and click **Run**. At the prompt, paste the full path to the folder containing `train/` and `test/`. Paste the path without surrounding quotes.
3. Select **Run All Tests** to run everything under `tests/`. To run a single test or class, open its file and click the run icon next to its definition. To add more tests, create `test_*.py` files under `tests/` with `unittest.TestCase` classes and `test_*` methods.

The shared run configurations live in `.run/`. PyCharm stores your interpreter and workspace settings locally.
