"""Manifest loader for corrected EXP-005 and the TrashNet-only control.

The approved TrashNet lists are read and not rewritten. TACO crops are read
from data/comment10_corrected/taco and are not regenerated.
"""

import hashlib
import random
from collections import Counter
from pathlib import Path

import tensorflow as tf

from src.retraining.data import (
    assert_expected_counts,
    load_batch,
    load_split,
    steps_per_epoch,
    validation_dataset,
)
from src.exp005.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    CLASS_TO_INDEX,
    EXPECTED_TRAIN_N,
    FORBIDDEN_DATASET_PREFIXES,
    HELD_OUT_MARKERS,
    PROJECT_ROOT,
    WEIGHTED_ARM,
    TACO_DIR,
    TACO_EXPECTED_COUNTS,
    TACO_EXPECTED_N,
    TACO_PATH_LIST_SHA256,
)


def _relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _class_index(relative):
    """Read the class from the file's parent directory.

    TrashNet paths use data/trashNet-dataset/<class>/. Corrected TACO paths
    use data/comment10_corrected/taco/<class>/. The class is never taken from
    a fixed path position.
    """
    class_name = Path(relative).parent.name
    if class_name not in CLASS_TO_INDEX:
        raise ValueError(f"Path is outside the six-class table: {relative}")
    return CLASS_TO_INDEX[class_name], class_name


def load_taco():
    if not TACO_DIR.is_dir():
        raise FileNotFoundError(f"TACO crops are missing: {TACO_DIR}")
    paths = []
    for directory in sorted(path for path in TACO_DIR.iterdir() if path.is_dir()):
        if directory.name not in CLASS_NAMES:
            raise ValueError(f"Unexpected TACO class directory: {directory.name}")
        for file_path in directory.iterdir():
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                raise ValueError(f"Unexpected TACO file: {file_path}")
            paths.append(_relative(file_path))
    paths = sorted(paths)
    if len(paths) != len(set(paths)):
        raise ValueError("TACO inventory contains a repeated path")
    labels = []
    required_prefix = "data/comment10_corrected/taco/"
    for relative in paths:
        if not relative.startswith(required_prefix):
            raise ValueError(f"TACO crop is outside the corrected directory: {relative}")
        if any(relative.startswith(prefix) for prefix in FORBIDDEN_DATASET_PREFIXES):
            raise ValueError(f"Historical TACO path entered the corrected inventory: {relative}")
        index, _name = _class_index(relative)
        if not (PROJECT_ROOT / relative).is_file():
            raise ValueError(f"TACO crop is missing on disk: {relative}")
        labels.append(index)
    counts = dict(Counter(CLASS_NAMES[index] for index in labels))
    if len(paths) != TACO_EXPECTED_N or counts != TACO_EXPECTED_COUNTS:
        raise ValueError(f"TACO inventory is {len(paths)} {counts}")
    listing = hashlib.sha256(("\n".join(paths) + "\n").encode("utf-8")).hexdigest()
    if listing != TACO_PATH_LIST_SHA256:
        raise ValueError("TACO path list does not match the audited inventory")
    return paths, labels, listing


def training_inventory(arm):
    trashnet_paths, trashnet_labels, val_paths, val_labels = load_split()
    assert_expected_counts(trashnet_paths, val_paths)
    if len(trashnet_paths) != EXPECTED_TRAIN_N:
        raise ValueError("TrashNet training manifest changed size")
    if arm == "trashnet_only":
        train_paths = list(trashnet_paths)
        train_labels = list(trashnet_labels)
        taco_listing = None
    elif arm == "taco" or arm == WEIGHTED_ARM:
        taco_paths, taco_labels, taco_listing = load_taco()
        train_paths = list(trashnet_paths) + taco_paths
        train_labels = list(trashnet_labels) + taco_labels
    else:
        raise ValueError(f"Unknown arm {arm}")
    assert_isolated(train_paths, train_labels, val_paths, val_labels)
    return train_paths, train_labels, val_paths, val_labels, taco_listing


def assert_isolated(train_paths, train_labels, val_paths, val_labels):
    if len(train_paths) != len(train_labels) or len(val_paths) != len(val_labels):
        raise ValueError("A path list and its labels have different lengths")
    if len(train_paths) != len(set(train_paths)) or len(val_paths) != len(set(val_paths)):
        raise ValueError("A manifest contains a repeated path")
    overlap = set(train_paths) & set(val_paths)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Training and validation share paths: {sample}")
    for relative, label in list(zip(train_paths, train_labels)) + list(zip(val_paths, val_labels)):
        expected, _name = _class_index(relative)
        if int(label) != expected:
            raise ValueError(f"Label does not match the class directory: {relative}")
        for marker in HELD_OUT_MARKERS:
            if marker in relative:
                raise ValueError(f"Held-out path entered the loader: {relative}")
        if not (PROJECT_ROOT / relative).is_file():
            raise ValueError(f"Training or validation file is missing: {relative}")


def assert_byte_disjoint(train_paths, val_paths):
    """Fail when a validation file is byte-identical to a training file."""
    def digest(relative):
        hasher = hashlib.sha256()
        with (PROJECT_ROOT / relative).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    training_hashes = {}
    for relative in train_paths:
        training_hashes.setdefault(digest(relative), relative)
    collisions = []
    for relative in val_paths:
        match = training_hashes.get(digest(relative))
        if match is not None:
            collisions.append((relative, match))
    if collisions:
        raise ValueError(f"Validation file is byte-identical to training: {collisions[:5]}")
    return len(collisions)


def epoch_index_order(n_images, training_seed):
    """Successive full-list shuffles from one random.Random(training_seed)."""
    order = list(range(n_images))
    rng = random.Random(training_seed)
    while True:
        rng.shuffle(order)
        yield list(order)


def training_dataset(paths, labels, training_seed):
    """Infinite dataset. One random.Random(seed) shuffles the full list every epoch."""

    def generator():
        for order in epoch_index_order(len(paths), training_seed):
            for start in range(0, len(order), BATCH_SIZE):
                chosen = order[start:start + BATCH_SIZE]
                yield load_batch(
                    [paths[index] for index in chosen],
                    [labels[index] for index in chosen],
                )

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.int32),
        ),
    )
    options = tf.data.Options()
    options.deterministic = True
    return dataset.with_options(options)


__all__ = [
    "assert_byte_disjoint",
    "assert_isolated",
    "load_taco",
    "steps_per_epoch",
    "training_dataset",
    "training_inventory",
    "validation_dataset",
]
