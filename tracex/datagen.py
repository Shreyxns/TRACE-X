
"""Synthetic dataset generator for the TRACE-X message classifier.

Generates labelled synthetic messages for training, validation and testing.
Supports large datasets, reproducible generation, duplicate detection,
template-level splitting and optional external labelled CSV data.
"""

import csv
import hashlib
import os
import random
import re

from collections import Counter, defaultdict

from .lexicon import (
    FRAMES,
    KIND_MIX,
    LABELS,
    SLOTS,
    OPENERS,
    CLOSERS,
    EMOJI,
    VARIANTS,
)


_SLOT_RE = re.compile(r"\{(\w+)\}")
_ALLOWED_SPLITS = {"train", "val", "test"}


def fill(template, rng):
    """Replace template slots with randomly selected values."""

    def replace(match):
        slot = match.group(1)

        if slot not in SLOTS or not SLOTS[slot]:
            raise ValueError(f"Unknown or empty template slot: {slot}")

        return rng.choice(SLOTS[slot])

    return _SLOT_RE.sub(replace, template)


def _typo(word, rng):
    """Introduce a synthetic spelling error."""

    if len(word) < 4:
        return word

    i = rng.randrange(1, len(word) - 1)
    operation = rng.choice(("swap", "drop", "dup"))

    if operation == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]

    if operation == "drop":
        return word[:i] + word[i + 1:]

    return word[:i] + word[i] + word[i:]


def add_noise(text, rng, p_variant=0.35, p_typo=0.25):
    """Apply synthetic Hinglish spelling and punctuation variation."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not 0 <= p_variant <= 1 or not 0 <= p_typo <= 1:
        raise ValueError("Noise probabilities must be between 0 and 1.")

    words = []

    for word in text.split():
        core = word.strip(",.?!")

        if core.lower() in VARIANTS and rng.random() < p_variant:
            word = word.replace(
                core,
                rng.choice(VARIANTS[core.lower()])
            )

        words.append(word)

    if words and rng.random() < p_typo:
        index = rng.randrange(len(words))
        words[index] = _typo(words[index], rng)

    result = " ".join(words)
    choice = rng.random()

    if choice < 0.30:
        result = result.lower()
    elif choice < 0.40:
        result = result[:1].upper() + result[1:]
    elif choice < 0.43:
        result = result.upper()

    if rng.random() < 0.05:
        result = re.sub(
            r"([aeiou])(\b)",
            r"\1\1\1\2",
            result,
            count=1
        )

    if rng.random() < 0.15:
        result = result.rstrip("?!.")

    return result


def render(label, rng, frame_text=None, frames=None):
    """Generate one synthetic message for a label."""

    if label not in LABELS:
        raise ValueError(f"Unknown label: {label}")

    if frame_text is None:
        source = (frames or FRAMES).get(label, {})

        available = {
            kind: values
            for kind, values in source.items()
            if values
        }

        if not available:
            raise ValueError(
                f"No available templates for label {label!r}."
            )

        mix = {
            kind: KIND_MIX[label][kind]
            for kind in available
        }

        if any(weight < 0 for weight in mix.values()):
            raise ValueError("Template weights cannot be negative.")

        if sum(mix.values()) <= 0:
            raise ValueError(f"Invalid template weights for {label!r}.")

        kinds = list(available)

        kind = rng.choices(
            kinds,
            weights=[mix[k] for k in kinds],
            k=1
        )[0]

        frame_text = rng.choice(available[kind])

    text = (
        rng.choice(OPENERS)
        + fill(frame_text, rng)
        + rng.choice(CLOSERS)
    )

    return add_noise(text, rng) + rng.choice(EMOJI)


def normalise(text):
    """Normalize messages for duplicate detection."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = text.casefold()
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)

    return " ".join(text.split())


def assign_splits(items, rng, ratios=(0.70, 0.15, 0.15)):
    """Assign items to train, validation and test splits."""

    items = list(items)

    if len(ratios) != 3:
        raise ValueError(
            "ratios must contain train, val and test proportions."
        )

    if any(
        not isinstance(x, (int, float))
        or isinstance(x, bool)
        or x < 0
        for x in ratios
    ):
        raise ValueError("Split ratios must be non-negative numbers.")

    total_ratio = sum(ratios)

    if total_ratio <= 0:
        raise ValueError("At least one split ratio must be positive.")

    if not items:
        return {}

    items.sort()
    rng.shuffle(items)

    n = len(items)

    if n == 1:
        counts = [1, 0, 0]

    elif n == 2:
        counts = [1, 1, 0]

    else:
        normalized = [x / total_ratio for x in ratios]

        counts = [int(n * x) for x in normalized]

        remainders = [
            (n * normalized[i] - counts[i], i)
            for i in range(3)
        ]

        remaining = n - sum(counts)

        for _, index in sorted(remainders, reverse=True)[:remaining]:
            counts[index] += 1

        for empty_index in range(3):
            if counts[empty_index] == 0:
                donor = max(range(3), key=lambda i: counts[i])

                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[empty_index] += 1

    train_count, val_count, test_count = counts

    result = {}

    for item in items[:train_count]:
        result[item] = "train"

    for item in items[train_count:train_count + val_count]:
        result[item] = "val"

    for item in items[train_count + val_count:]:
        result[item] = "test"

    return result


def frame_splits(seed=42):
    """Create deterministic template-level split assignments."""

    rng = random.Random(seed * 7919 + 1)
    result = {}

    for label in LABELS:
        for kind, frames in FRAMES[label].items():

            assignments = assign_splits(
                range(len(frames)),
                rng
            )

            for index, split in assignments.items():
                result[(label, kind, index)] = split

    return result


def frame_pool(split="test", seed=42):
    """Return templates belonging to a particular split."""

    if split not in _ALLOWED_SPLITS:
        raise ValueError(f"Invalid split: {split}")

    assignments = frame_splits(seed)

    return {
        label: {
            kind: [
                template
                for index, template in enumerate(templates)
                if assignments.get((label, kind, index)) == split
            ]
            for kind, templates in kinds.items()
        }
        for label, kinds in FRAMES.items()
    }


def _extra_split(normalized_text):
    """Assign external messages deterministically to a split."""

    digest = hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()

    bucket = int(digest[:16], 16) % 100

    if bucket >= 85:
        split = "test"
    elif bucket >= 70:
        split = "val"
    else:
        split = "train"

    return split, digest


def build_dataset(n_per_class=8000, seed=42, extra_csv=None):
    """Build a labelled synthetic message dataset."""

    if (
        isinstance(n_per_class, bool)
        or not isinstance(n_per_class, int)
        or n_per_class <= 0
    ):
        raise ValueError("n_per_class must be a positive integer.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    rng = random.Random(seed)
    assignments = frame_splits(seed)

    rows = []
    seen_norm = set()

    for label in LABELS:

        for kind, frames in FRAMES[label].items():

            target = round(
                n_per_class * KIND_MIX[label][kind]
            )

            if target == 0:
                continue

            if not frames:
                raise ValueError(
                    f"No templates available for {label}/{kind}."
                )

            made = 0
            attempts = 0
            max_attempts = max(target * 30, 100)

            while made < target and attempts < max_attempts:

                index = attempts % len(frames)
                attempts += 1

                text = render(
                    label,
                    rng,
                    frame_text=frames[index]
                )

                normalized = normalise(text)

                if not normalized or normalized in seen_norm:
                    continue

                seen_norm.add(normalized)

                rows.append({
                    "text": text,
                    "label": label,
                    "kind": kind,
                    "group": f"{label}_{kind}_{index}",
                    "split": assignments[(label, kind, index)]
                })

                made += 1

            if made < target:
                raise RuntimeError(
                    f"Could only generate {made}/{target} unique "
                    f"messages for {label}/{kind}. "
                    "Increase template diversity or reduce dataset size."
                )

    if extra_csv:
        rows.extend(
            load_extra(extra_csv, seen_norm)
        )

    rng.shuffle(rows)

    return rows


def load_extra(csv_path, seen_norm=None):
    """Load additional labelled messages from a CSV file.

    Required columns: text, label
    Optional column: kind
    """

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Extra dataset not found: {csv_path}"
        )

    if seen_norm is None:
        seen_norm = set()

    output = []
    valid_labels = set(LABELS)

    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if (
            not reader.fieldnames
            or not {"text", "label"}.issubset(reader.fieldnames)
        ):
            raise ValueError(
                "Extra CSV must contain text and label columns."
            )

        for row_number, row in enumerate(reader, start=2):

            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()
            kind = (row.get("kind") or "extra").strip().lower()

            if not text:
                continue

            if label not in valid_labels:
                raise ValueError(
                    f"Invalid label {label!r} at CSV row {row_number}."
                )

            normalized = normalise(text)

            if not normalized:
                continue

            if normalized in seen_norm:
                continue

            digest = hashlib.sha256(
                normalized.encode("utf-8")
            ).hexdigest()

            split, _ = _extra_split(normalized)

            output.append({
                "text": text,
                "label": label,
                "kind": kind or "extra",
                "group": f"extra_{digest}",
                "split": split
            })

            seen_norm.add(normalized)

    return output


def check_dataset(rows):
    """Validate dataset structure, distributions and leakage."""

    required = {
        "text",
        "label",
        "kind",
        "group",
        "split"
    }

    by_group = defaultdict(set)
    text_splits = defaultdict(set)
    normalized_labels = defaultdict(set)

    split_counts = Counter()
    label_counts = Counter()
    kind_counts = Counter()

    word_lengths = []
    duplicate_count = 0
    seen_text = set()

    for index, row in enumerate(rows):

        if not isinstance(row, dict):
            raise ValueError(
                f"Row {index} must be a dictionary."
            )

        missing = required - set(row)

        if missing:
            raise ValueError(
                f"Row {index} missing fields: {sorted(missing)}"
            )

        text = row["text"]
        label = row["label"]
        kind = row["kind"]
        group = row["group"]
        split = row["split"]

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Row {index} contains empty or invalid text."
            )

        if label not in LABELS:
            raise ValueError(
                f"Row {index} has unknown label: {label!r}"
            )

        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"Row {index} has invalid kind.")

        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"Row {index} has invalid group.")

        if split not in _ALLOWED_SPLITS:
            raise ValueError(
                f"Row {index} has invalid split: {split!r}"
            )

        normalized = normalise(text)

        if not normalized:
            raise ValueError(
                f"Row {index} normalizes to empty text."
            )

        if normalized in seen_text:
            duplicate_count += 1

        seen_text.add(normalized)

        by_group[group].add(split)
        text_splits[normalized].add(split)
        normalized_labels[normalized].add(label)

        split_counts[split] += 1
        label_counts[label] += 1
        kind_counts[kind] += 1

        word_lengths.append(len(text.split()))

    group_leakage = sum(
        1 for splits in by_group.values()
        if len(splits) > 1
    )

    text_leakage = sum(
        1 for splits in text_splits.values()
        if len(splits) > 1
    )

    conflicting_labels = sum(
        1 for labels in normalized_labels.values()
        if len(labels) > 1
    )

    if group_leakage:
        raise AssertionError(
            f"{group_leakage} groups appear in multiple splits."
        )

    if text_leakage:
        raise AssertionError(
            f"{text_leakage} messages appear in multiple splits."
        )

    if conflicting_labels:
        raise AssertionError(
            f"{conflicting_labels} messages have conflicting labels."
        )

    return {
        "rows": len(rows),
        "by_split": dict(split_counts),
        "by_label": dict(label_counts),
        "by_kind": dict(kind_counts),
        "frames": len(by_group),
        "duplicate_messages": duplicate_count,
        "group_leakage": group_leakage,
        "text_shared_across_splits": text_leakage,
        "conflicting_labels": conflicting_labels,
        "mean_words": (
            round(sum(word_lengths) / len(word_lengths), 1)
            if word_lengths else 0
        )
    }
