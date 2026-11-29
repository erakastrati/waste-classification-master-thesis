"""Load the pinned EXP-008 manifests.

This module checks identities and counts. It does not train and it does not
open the 600-image set.
"""

import json
from collections import Counter
from pathlib import Path

from src.exp008.household import assert_pinned_manifests
from src.exp008.identity import canonical_image_path, sha256_file
from src.exp008.protocol import (
    CLASS_NAMES,
    COMBINED_TRAIN_N,
    EXPECTED_COMBINED_COUNTS,
    EXPECTED_VAL_N,
    EXCLUDE_JSONL,
    HOUSEHOLD_DISK_N,
    HOUSEHOLD_EXCLUDE_N,
    HOUSEHOLD_KEEP_COUNTS,
    HOUSEHOLD_KEEP_N,
    KEEP_JSONL,
    PROJECT_ROOT,
    TRAIN_JSONL,
    TRAIN_TXT_SHA256,
    VAL_TXT_SHA256,
)
from src.retraining.protocol import TRAIN_MANIFEST, VAL_MANIFEST


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_approved_lists():
    hashes = assert_pinned_manifests()
    keep = _rows(KEEP_JSONL)
    exclude = _rows(EXCLUDE_JSONL)
    train = _rows(TRAIN_JSONL)
    if len(keep) != HOUSEHOLD_KEEP_N or len(exclude) != HOUSEHOLD_EXCLUDE_N:
        raise ValueError("Household manifest sizes do not match the approved policy")
    if len(train) != COMBINED_TRAIN_N:
        raise ValueError("Design A training manifest size changed")
    keep_counts = dict(Counter(row["corrected_label"] for row in keep))
    for name in CLASS_NAMES:
        keep_counts.setdefault(name, 0)
    train_counts = dict(Counter(row["corrected_label"] for row in train))
    if keep_counts != HOUSEHOLD_KEEP_COUNTS or train_counts != EXPECTED_COMBINED_COUNTS:
        raise ValueError(f"Manifest counts are keep {keep_counts}, train {train_counts}")
    keep_paths = [canonical_image_path(row["path"]) for row in keep]
    exclude_paths = [canonical_image_path(row["path"]) for row in exclude]
    train_paths = [canonical_image_path(row["path"]) for row in train]
    if len(keep_paths) != len(set(keep_paths)) or set(keep_paths) & set(exclude_paths):
        raise ValueError("Household keep and exclude lists are not a partition")
    if len(keep_paths) + len(exclude_paths) != HOUSEHOLD_DISK_N:
        raise ValueError("Household manifests do not cover the corrected folder")
    if any("real_test_dataset" in path for path in keep_paths + exclude_paths + train_paths):
        raise ValueError("A manifest contains a held-out path")
    if sha256_file(TRAIN_MANIFEST) != TRAIN_TXT_SHA256 or sha256_file(VAL_MANIFEST) != VAL_TXT_SHA256:
        raise ValueError("The fixed TrashNet manifests changed")
    validation = [
        canonical_image_path(line)
        for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(validation) != EXPECTED_VAL_N or set(train_paths) & set(validation):
        raise ValueError("Training and validation manifests overlap or changed size")
    sources = Counter(row["source"] for row in train)
    if sources["trashnet_seed42_dedup_train"] != 2016 or sources["comment10_corrected_household"] != HOUSEHOLD_KEEP_N:
        raise ValueError(f"Training sources are {dict(sources)}")
    if any(row["path"].startswith("data/comment10_corrected/taco/") for row in train):
        raise ValueError("TACO replay entered the Design A manifest")
    if any("realwaste" in row["path"] for row in train):
        raise ValueError("RealWaste replay entered the Design A manifest")
    for row in exclude:
        if row["decision"] != "exclude" or row["corrected_label"] is not None:
            raise ValueError(f"Exclude row is not an exclusion: {row['path']}")
        if not (PROJECT_ROOT / row["path"]).is_file():
            raise ValueError(f"An excluded image was deleted: {row['path']}")
    return {
        "hashes": hashes,
        "keep": keep,
        "exclude": exclude,
        "train": train,
        "keep_paths": keep_paths,
        "validation_paths": validation,
        "keep_counts": keep_counts,
        "train_counts": train_counts,
    }


def assert_validation_file_hashes_disjoint(train_rows, validation_paths):
    """Compare stored training file hashes with freshly hashed validation files."""
    from src.exp008.evidence import refuse_held_out_paths
    from src.exp008.identity import sha256_file

    refuse_held_out_paths(validation_paths)
    refuse_held_out_paths(row["path"] for row in train_rows)
    training_hashes = {row["file_sha256"] for row in train_rows}
    collisions = []
    for relative in validation_paths:
        digest = sha256_file(PROJECT_ROOT / relative)
        if digest in training_hashes:
            collisions.append(relative)
    if collisions:
        raise ValueError(f"Validation file is byte-identical to training: {collisions[:5]}")
    return len(validation_paths)
