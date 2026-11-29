"""Manifest and corrected RealWaste loader for EXP-007.

The approved TrashNet lists are read and not rewritten. RealWaste images are
read from data/comment10_corrected/realwaste and are not regenerated.
TACO crops are not loaded. The 600-image set is not read.
"""

import hashlib
import json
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
from src.exp007.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    COMBINED_TRAIN_N,
    EXPECTED_TRAIN_N,
    FORBIDDEN_DATASET_PREFIXES,
    HELD_OUT_MARKERS,
    IMAGE_SIZE,
    PROJECT_ROOT,
    PROVENANCE_JSONL,
    PROVENANCE_SHA256,
    REALWASTE_DIR,
    REALWASTE_EXCLUDE_ROWS,
    REALWASTE_EXPECTED_COUNTS,
    REALWASTE_EXPECTED_N,
    REALWASTE_KEEP_ROWS,
    REALWASTE_PATH_LIST_SHA256,
    REALWASTE_PROVENANCE_ROWS,
    TEXTILE_EXCLUSION_REASON,
)


def _relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _class_index(relative):
    class_name = Path(relative).parent.name
    if class_name not in CLASS_TO_INDEX:
        raise ValueError(f"Path is outside the six-class table: {relative}")
    return CLASS_TO_INDEX[class_name], class_name


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_realwaste():
    if not REALWASTE_DIR.is_dir():
        raise FileNotFoundError(f"Corrected RealWaste is missing: {REALWASTE_DIR}")
    paths = []
    for directory in sorted(path for path in REALWASTE_DIR.iterdir() if path.is_dir()):
        if directory.name not in CLASS_NAMES:
            raise ValueError(f"Unexpected RealWaste class directory: {directory.name}")
        for file_path in directory.iterdir():
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() != ".jpg":
                raise ValueError(f"Unexpected RealWaste file: {file_path}")
            paths.append(_relative(file_path))
    paths = sorted(paths)
    if len(paths) != len(set(paths)):
        raise ValueError("RealWaste inventory contains a repeated path")
    labels = []
    required_prefix = "data/comment10_corrected/realwaste/"
    for relative in paths:
        if not relative.startswith(required_prefix):
            raise ValueError(f"RealWaste image is outside the corrected directory: {relative}")
        if any(relative.startswith(prefix) for prefix in FORBIDDEN_DATASET_PREFIXES):
            raise ValueError(f"Forbidden dataset path entered the inventory: {relative}")
        for marker in HELD_OUT_MARKERS:
            if marker in relative:
                raise ValueError(f"Held-out path entered the RealWaste inventory: {relative}")
        index, _name = _class_index(relative)
        if not (PROJECT_ROOT / relative).is_file():
            raise ValueError(f"RealWaste image is missing on disk: {relative}")
        labels.append(index)
    counts = dict(Counter(CLASS_NAMES[index] for index in labels))
    if len(paths) != REALWASTE_EXPECTED_N or counts != REALWASTE_EXPECTED_COUNTS:
        raise ValueError(f"RealWaste inventory is {len(paths)} {counts}")
    listing = hashlib.sha256(("\n".join(paths) + "\n").encode("utf-8")).hexdigest()
    if listing != REALWASTE_PATH_LIST_SHA256:
        raise ValueError("RealWaste path list does not match the audited inventory")
    return paths, labels, listing


def assert_realwaste_provenance(paths):
    """Require the textile exclusion and an exact match to the KEEP rows."""
    if _sha256_file(PROVENANCE_JSONL) != PROVENANCE_SHA256:
        raise ValueError("RealWaste provenance file hash changed")
    keep_names = []
    exclude_categories = []
    both = 0
    duplicate_status = Counter()
    n_rows = 0
    with PROVENANCE_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("dataset") != "realwaste":
                continue
            n_rows += 1
            duplicate_status[row.get("duplicate_status")] += 1
            if row.get("final_target") and row.get("exclusion_reason"):
                both += 1
            if row.get("mapping_rule") == "KEEP":
                if row.get("exclusion_reason") is not None or row.get("output_name") is None:
                    raise ValueError(f"KEEP row is incomplete: {row.get('source_path')}")
                keep_names.append(row["output_name"])
            elif row.get("mapping_rule") == "EXCLUDE":
                if row.get("exclusion_reason") != TEXTILE_EXCLUSION_REASON:
                    raise ValueError(f"Unexpected RealWaste exclusion: {row.get('exclusion_reason')}")
                if row.get("original_category") != "Textile Trash":
                    raise ValueError("A non-textile RealWaste row is excluded")
                if row.get("final_target") is not None or row.get("output_name") is not None:
                    raise ValueError("An excluded textile row still has an output")
                exclude_categories.append(row["original_category"])
            else:
                raise ValueError(f"Unexpected RealWaste mapping rule: {row.get('mapping_rule')}")
    disk_names = sorted(
        Path(relative).relative_to("data/comment10_corrected/realwaste").as_posix()
        for relative in paths
    )
    if n_rows != REALWASTE_PROVENANCE_ROWS:
        raise ValueError(f"RealWaste provenance has {n_rows} rows")
    if len(keep_names) != REALWASTE_KEEP_ROWS or len(exclude_categories) != REALWASTE_EXCLUDE_ROWS:
        raise ValueError(
            f"Provenance keep/exclude is {len(keep_names)}/{len(exclude_categories)}"
        )
    if both or duplicate_status != Counter({"none": REALWASTE_PROVENANCE_ROWS}):
        raise ValueError("RealWaste provenance has a target-and-exclusion row or a duplicate flag")
    if len(keep_names) != len(set(keep_names)) or sorted(keep_names) != disk_names:
        raise ValueError("Provenance KEEP names do not match the corrected RealWaste directory")
    return {
        "rows": n_rows,
        "keep": len(keep_names),
        "exclude_textile": len(exclude_categories),
        "sha256": PROVENANCE_SHA256,
    }


def training_inventory():
    trashnet_paths, trashnet_labels, val_paths, val_labels = load_split()
    assert_expected_counts(trashnet_paths, val_paths)
    if len(trashnet_paths) != EXPECTED_TRAIN_N:
        raise ValueError("TrashNet training manifest changed size")
    realwaste_paths, realwaste_labels, listing = load_realwaste()
    provenance = assert_realwaste_provenance(realwaste_paths)
    train_paths = list(trashnet_paths) + realwaste_paths
    train_labels = list(trashnet_labels) + realwaste_labels
    if len(train_paths) != COMBINED_TRAIN_N:
        raise ValueError(f"Combined training size is {len(train_paths)}")
    assert_isolated(train_paths, train_labels, val_paths, val_labels)
    if any(relative.startswith(prefix) for relative in train_paths for prefix in FORBIDDEN_DATASET_PREFIXES):
        raise ValueError("TACO or historical RealWaste entered the EXP-007 training list")
    return train_paths, train_labels, val_paths, val_labels, listing, provenance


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


def sha_collisions(left_paths, right_paths):
    """Return file-byte collisions. This does not open the 600-image set."""
    left_hashes = {}
    for relative in left_paths:
        if "real_test_dataset" in relative:
            raise ValueError(f"Refusing to hash a held-out path: {relative}")
        left_hashes.setdefault(_sha256_file(PROJECT_ROOT / relative), relative)
    collisions = []
    for relative in right_paths:
        if "real_test_dataset" in relative:
            raise ValueError(f"Refusing to hash a held-out path: {relative}")
        match = left_hashes.get(_sha256_file(PROJECT_ROOT / relative))
        if match is not None:
            collisions.append({"left": match, "right": relative})
    return collisions


def assert_byte_disjoint(train_paths, val_paths):
    collisions = sha_collisions(train_paths, val_paths)
    if collisions:
        raise ValueError(f"Validation file is byte-identical to training: {collisions[:5]}")
    return collisions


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
