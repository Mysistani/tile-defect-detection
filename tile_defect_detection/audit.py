"""Count images in the official MVTec AD Tile train and test splits."""

import argparse
from pathlib import Path


def _count_images(directory):
    return sum(
        1 for entry in directory.iterdir()
        if entry.suffix.lower() == ".png" and entry.is_file()
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", required=True, type=Path,
        help="Path to the Tile directory containing train/ and test/.",
    )
    data_dir = parser.parse_args(argv).data_dir
    train_good = data_dir / "train" / "good"
    test_dir = data_dir / "test"
    test_good = test_dir / "good"

    try:
        for directory in (data_dir, train_good, test_good):
            if not directory.is_dir():
                raise NotADirectoryError(f"missing or not a directory: {directory}")

        train_count = _count_images(train_good)
        test_count = _count_images(test_good)
        defect_counts = {
            folder.name: _count_images(folder)
            for folder in sorted(test_dir.iterdir(), key=lambda folder: folder.name)
            if folder.name != "good" and folder.is_dir()
        }
    except OSError as error:
        parser.exit(1, f"{parser.prog}: error: {error}\n")

    print(f"train/good: {train_count}")
    print(f"test/good: {test_count}")
    for defect, count in defect_counts.items():
        print(f"test/{defect}: {count}")
    print(f"Total defective test images: {sum(defect_counts.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
