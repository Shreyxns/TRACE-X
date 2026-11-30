
"""
Build the labelled TRACE-X message dataset.

Usage:
    python ml/build_dataset.py
    python ml/build_dataset.py 20000
    python ml/build_dataset.py 8000 --extra my_labelled.csv
    python ml/build_dataset.py 20000 --seed 123

Default:
    8,000 messages per class.
    5 classes = 40,000 messages.

Outputs:
    data/dataset.csv
    data/dataset_report.json
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracex.datagen import build_dataset, check_dataset

FIELDNAMES = ["text", "label", "kind", "group", "split"]


def positive_integer(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Must be a positive integer")

    if number <= 0:
        raise argparse.ArgumentTypeError("Must be greater than zero")

    return number


def atomic_write_csv(rows, destination):
    """Write CSV safely using a temporary file."""
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=destination.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temp_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDNAMES,
                extrasaction="raise"
            )

            writer.writeheader()
            writer.writerows(rows)

        os.replace(temp_path, destination)

    except Exception:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


def atomic_write_json(data, destination):
    """Write JSON safely using a temporary file."""
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temp_path = Path(file.name)

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

            file.write("\n")

        os.replace(temp_path, destination)

    except Exception:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


def validate_rows(rows):
    """Check generated records before writing the dataset."""
    if not isinstance(rows, list):
        raise TypeError("Dataset generator must return a list")

    if not rows:
        raise ValueError("Generated dataset is empty")

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"Invalid record at row {index}: expected dictionary"
            )

        missing = set(FIELDNAMES) - set(row)

        if missing:
            raise ValueError(
                f"Missing fields at row {index}: {sorted(missing)}"
            )

        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Empty or invalid text at row {index}")

        if not isinstance(row["label"], str) or not row["label"].strip():
            raise ValueError(f"Empty or invalid label at row {index}")


def main():
    parser = argparse.ArgumentParser(
        description="Build the TRACE-X labelled message dataset."
    )

    parser.add_argument(
        "per_class",
        nargs="?",
        type=positive_integer,
        default=8000,
        help="Number of messages per class (default: 8000)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--extra",
        type=Path,
        help="Additional CSV containing text,label columns"
    )

    args = parser.parse_args()

    if args.extra and not args.extra.is_file():
        parser.error(f"Extra CSV file not found: {args.extra}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = DATA_DIR / "dataset.csv"
    report_path = DATA_DIR / "dataset_report.json"

    print("TRACE-X DATASET BUILDER")
    print("-" * 45)
    print(f"Messages per class: {args.per_class:,}")
    print(f"Random seed: {args.seed}")
    print(f"Output directory: {DATA_DIR}")

    if args.extra:
        print(f"Additional dataset: {args.extra}")

    print("\nGenerating dataset...")

    rows = build_dataset(
        n_per_class=args.per_class,
        seed=args.seed,
        extra_csv=str(args.extra) if args.extra else None
    )

    print("Validating generated records...")

    validate_rows(rows)

    print("Checking dataset quality and leakage...")

    report = check_dataset(rows)

    if not isinstance(report, dict):
        raise TypeError("check_dataset must return a dictionary")

    shared = report.get("text_shared_across_splits")

    if shared != 0:
        raise ValueError(
            f"Dataset leakage detected: {shared} shared texts"
        )

    report["seed"] = args.seed
    report["requested_per_class"] = args.per_class
    report["extra_csv"] = str(args.extra) if args.extra else None
    report["dataset_file"] = "dataset.csv"

    print("\nWriting dataset...")

    atomic_write_csv(rows, dataset_path)

    atomic_write_json(report, report_path)

    print("\n" + "=" * 45)
    print("DATASET BUILD SUCCESSFUL")
    print("=" * 45)

    print(f"Total records: {report['rows']:,}")
    print(f"Dataset: {dataset_path}")
    print(f"Quality report: {report_path}")

    for key in ("by_split", "by_label", "by_kind"):
        print(f"\n{key}: {report.get(key, {})}")

    print(f"\nSentence patterns: {report.get('frames', 'N/A')}")
    print(f"Mean words/message: {report.get('mean_words', 'N/A')}")
    print(f"Shared texts across splits: {shared}")


if __name__ == "__main__":
    main()
