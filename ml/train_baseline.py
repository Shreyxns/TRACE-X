"""Train and evaluate the TRACE-X quick baseline.

Compares keyword rules against TF-IDF + Logistic Regression.

Training:
    Combines the train and validation splits.

Evaluation:
    Uses the held-out test split and independent test CSV files.

Output:
    models/baseline.joblib
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

from tracex.labels import LABELS, keyword_label
from tracex.models import make_candidates


DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = MODEL_DIR / "baseline.joblib"

REQUIRED_COLUMNS = {"text", "label", "split"}
INDEPENDENT_COLUMNS = {"text", "label"}


def validate_evaluation_data(df, source_name, required_columns):
    """Validate a dataset before training or evaluation."""

    if df.empty:
        raise ValueError(f"{source_name} is empty.")

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{source_name} is missing columns: {sorted(missing)}"
        )

    df = df.copy()

    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].fillna("").astype(str).str.strip()

    if (df["text"] == "").any():
        raise ValueError(
            f"{source_name} contains empty message text."
        )

    if (df["label"] == "").any():
        raise ValueError(
            f"{source_name} contains empty labels."
        )

    invalid_labels = sorted(set(df["label"]) - set(LABELS))

    if invalid_labels:
        raise ValueError(
            f"{source_name} contains unknown labels: {invalid_labels}"
        )

    return df


def load_main_dataset():
    """Load and validate the main labelled dataset."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Build it first using: python ml/build_dataset.py"
        )

    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read dataset: {DATASET_PATH}"
        ) from exc

    df = validate_evaluation_data(
        df,
        "Main dataset",
        REQUIRED_COLUMNS
    )

    df["split"] = df["split"].fillna("").astype(str).str.strip()

    allowed_splits = {"train", "val", "test"}
    actual_splits = set(df["split"])

    invalid_splits = sorted(actual_splits - allowed_splits)

    if invalid_splits:
        raise ValueError(
            f"Dataset contains invalid splits: {invalid_splits}"
        )

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    for name, split_df in (
        ("train", train),
        ("validation", val),
        ("test", test),
    ):
        if split_df.empty:
            raise ValueError(
                f"The {name} split is empty."
            )

    training_data = pd.concat(
        [train, val],
        ignore_index=True
    )

    missing_training_labels = (
        set(LABELS) - set(training_data["label"])
    )

    if missing_training_labels:
        raise ValueError(
            "Training data is missing labels: "
            f"{sorted(missing_training_labels)}"
        )

    return train, val, test, training_data


def load_independent_tests():
    """Load independent evaluation CSV files."""

    files = sorted(DATA_DIR.glob("test_independent*.csv"))
    datasets = []

    for path in files:
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read independent test file: {path}"
            ) from exc

        df = validate_evaluation_data(
            df,
            path.name,
            INDEPENDENT_COLUMNS
        )

        datasets.append((path, df))

    return datasets


def save_model_atomic(model, destination):
    """Save a model without leaving a partially written file."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".joblib",
            dir=destination.parent,
            delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)

        joblib.dump(model, temp_path)
        os.replace(temp_path, destination)

    except Exception:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


def evaluate_keyword_rules(df, source_name):
    """Evaluate the existing keyword classifier."""

    predictions = [
        keyword_label(text)[0]
        for text in df["text"]
    ]

    print(f"=== KEYWORD RULES: {source_name} ===")

    print(
        classification_report(
            df["label"],
            predictions,
            labels=LABELS,
            zero_division=0
        )
    )

    return predictions


def evaluate_model(model, df, source_name):
    """Evaluate the trained ML model."""

    predictions = model.predict(df["text"])

    print(f"=== TF-IDF + LOGISTIC REGRESSION: {source_name} ===")

    print(
        classification_report(
            df["label"],
            predictions,
            labels=LABELS,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            df["label"],
            predictions,
            labels=LABELS
        )
    )

    return predictions


def evaluate_independent_tests(model, datasets):
    """Evaluate both approaches on independent test datasets."""

    for path, df in datasets:
        keyword_predictions = [
            keyword_label(text)[0]
            for text in df["text"]
        ]

        model_predictions = model.predict(df["text"])

        keyword_score = f1_score(
            df["label"],
            keyword_predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        model_score = f1_score(
            df["label"],
            model_predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        print(f"\n=== INDEPENDENT TEST: {path.name} ===")
        print(f"Records: {len(df):,}")
        print(f"Keyword rules macro-F1: {keyword_score:.3f}")
        print(f"TF-IDF + LR macro-F1:    {model_score:.3f}")


def main():
    print("TRACE-X QUICK BASELINE")
    print("=" * 55)

    train, val, test, training_data = load_main_dataset()

    print(f"Training records:   {len(train):,}")
    print(f"Validation records: {len(val):,}")
    print(f"Combined training:  {len(training_data):,}")
    print(f"Test records:       {len(test):,}")

    print("\nLoading model pipeline...")

    candidates = make_candidates()

    model_name = "tfidf_char+word + LogReg"

    if model_name not in candidates:
        raise KeyError(
            f"Expected model {model_name!r} was not found. "
            f"Available models: {list(candidates)}"
        )

    model = candidates[model_name]

    print("\nTraining TF-IDF + Logistic Regression...")

    model.fit(
        training_data["text"],
        training_data["label"]
    )

    print("\n" + "=" * 55)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 55)

    evaluate_keyword_rules(test, "main test split")
    evaluate_model(model, test, "main test split")

    independent_tests = load_independent_tests()

    if independent_tests:
        print("\n" + "=" * 55)
        print("INDEPENDENT TEST EVALUATION")
        print("=" * 55)

        evaluate_independent_tests(
            model,
            independent_tests
        )
    else:
        print("\nNo independent test CSV files found.")

    print("\nSaving trained model...")

    save_model_atomic(model, MODEL_PATH)

    print("\n" + "=" * 55)
    print("BASELINE TRAINING COMPLETE")
    print("=" * 55)
    print(f"Model saved: {MODEL_PATH}")
    print("The existing baseline model was replaced atomically.")


if __name__ == "__main__":
    main()