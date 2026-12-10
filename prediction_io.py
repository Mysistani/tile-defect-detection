import csv
from pathlib import Path


def save_predictions(name, source_rows, predictions):
    image_ids = [
        row["image_id"] for row in source_rows if row["split"] == "test"
    ]
    if len(image_ids) != len(predictions) or len(set(image_ids)) != len(image_ids):
        raise ValueError(f"{name}: invalid test IDs or prediction count")

    path = Path("predictions") / f"{name}_pred.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "prediction"])
        writer.writerows(zip(image_ids, predictions))


def load_predictions(name, image_ids):
    path = Path("predictions") / f"{name}_pred.csv"
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    by_id = {row["image_id"]: int(row["prediction"]) for row in rows}
    if (
        len(by_id) != len(rows)
        or len(set(image_ids)) != len(image_ids)
        or set(by_id) != set(image_ids)
    ):
        raise ValueError(f"{name}: saved IDs do not match test IDs")
    if any(value not in (0, 1) for value in by_id.values()):
        raise ValueError(f"{name}: predictions must be 0 or 1")

    return [by_id[image_id] for image_id in image_ids]
