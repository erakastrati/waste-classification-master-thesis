import json
import math
from pathlib import Path
from collections import Counter

from .protocol import *

from src.exp005_proposed_2026_11_26.data import (
    sha256_file,
    read_csv,
    load_split,
    training_dataset,
    validation_dataset,
    first_epoch_order,
)

PREFIXES = {
    "TrashNet": "data/trashNet-dataset/",
    "TACO": (
        "results/retraining_2026/candidate_datasets/"
        "taco_display_coordinates_2026_11_26/crops/"
    ),
    "Household": "data/household-waste/images/",
    "Garbage v2": "data/garbage-v2/original/",
}

SOURCE_MAP = {
    "TrashNet": "trashnet_train",
    "TACO": "taco",
    "Household": "household",
    "Garbage v2": "garbage_v2",
}

def require_hash(path, expected):
    assert sha256_file(path) == expected, str(path)

def safe_file(relative, prefix):
    assert relative.startswith(prefix), relative

    path = (PROJECT_ROOT / relative).resolve()

    assert path.is_relative_to(
        (PROJECT_ROOT / prefix).resolve()
    ), relative

    for value in (relative.lower(), str(path).lower()):
        assert "real_test_dataset" not in value
        assert "historical_78" not in value

    assert path.is_file(), relative

    return path

def verify_inventory():
    summary_path = MANIFEST_DIR / "frozen_summary.json"
    binding_path = MANIFEST_DIR / "perceptual_audit_binding.json"
    weights_path = MANIFEST_DIR / "class_weights.json"

    require_hash(summary_path, FROZEN_SUMMARY_SHA256)
    require_hash(binding_path, BINDING_SHA256)
    require_hash(weights_path, CLASS_WEIGHTS_SHA256)
    require_hash(MANIFEST, MANIFEST_SHA256)

    summary = json.loads(summary_path.read_text())
    binding = json.loads(binding_path.read_text())

    assert summary["status"] == "frozen"
    assert summary["frozen"] is True
    assert summary["manifest_sha256"] == MANIFEST_SHA256
    assert summary["perceptual_audit_binding_sha256"] == BINDING_SHA256
    assert summary["perceptual_audit_binding_verified"] is True
    assert summary["training_authorized"] is False
    assert summary["held_out_600_authorized"] is False
    assert summary["decoded_pixel_train_validation_overlap"] == 0
    assert summary["retained_decoded_pixel_duplicate_groups"] == 0
    assert summary["source_counts"] == SOURCE_COUNTS
    assert summary["class_counts"] == COUNTS

    assert binding["status"] == "PASS_MEMBERSHIP_BINDING"
    assert binding["manifest_sha256"] == MANIFEST_SHA256
    assert binding["confirmed_validation_exclusions_checked"] == 434
    assert binding["confirmed_exclusion_overlap"] == 0
    assert binding["manual_review_accepted"] is True
    assert binding["held_out_600_accessed"] is False
    assert binding["retained_strong_training_pair_candidates"] == 1212

    require_hash(TRAIN_MANIFEST, TRAIN_SHA256)
    require_hash(VAL_MANIFEST, VAL_SHA256)
    require_hash(AUDIT_DIR / "inventory.csv", INVENTORY_SHA256)

    for name, key in (
        ("audit_report.md", "audit_report_sha256"),
        ("sift_results.csv", "sift_results_sha256"),
        ("exact_duplicate_groups.csv", "exact_duplicate_groups_sha256"),
        ("proposed_validation_exclusions.csv", "validation_exclusions_sha256"),
    ):
        require_hash(AUDIT_DIR / name, binding[key])

    manual_path = PROJECT_ROOT / (
        "results/retraining_2026/audit/"
        "manual_visual_review_5_images/manual_review_decision.json"
    )

    require_hash(manual_path, binding["manual_review_sha256"])

    train, val = load_split()

    assert len(train) == 2016
    assert len(val) == VAL_N

    rows = read_csv(MANIFEST)
    assert len(rows) == TRAIN_N

    inventory = read_csv(AUDIT_DIR / "inventory.csv")

    audited = {
        (r["dataset"], r["path"],
         r["file_sha256"], r["class_name"])
        for r in inventory
    }

    val_hashes = set()

    for relative in val:
        path = safe_file(relative, PREFIXES["TrashNet"])
        digest = sha256_file(path)

        assert (
            "trashnet_val", relative,
            digest, path.parent.name
        ) in audited, relative

        val_hashes.add(digest)

    assert len(val_hashes) == VAL_N

    print("PASS: All 492 validation files verified")

    paths = []
    labels = []
    seen_hashes = set()

    for i, row in enumerate(rows, 1):
        relative = row["relative_path"]
        source = row["source"]
        name = row["class_name"]
        label = int(row["label"])

        assert 0 <= label < 6
        assert CLASS_NAMES[label] == name

        path = safe_file(relative, PREFIXES[source])
        digest = sha256_file(path)

        assert digest == row["sha256"], relative
        assert path.stat().st_size == int(row["bytes"])
        assert digest not in val_hashes, relative
        assert digest not in seen_hashes, relative

        assert (
            SOURCE_MAP[source], relative, digest, name
        ) in audited, relative

        seen_hashes.add(digest)
        paths.append(relative)
        labels.append(label)

        if i % 2000 == 0:
            print(f"Verified {i}/{TRAIN_N} training files")

    assert len(paths) == len(set(paths)) == TRAIN_N
    assert not set(paths) & set(val)

    assert {
        r["relative_path"] for r in rows
        if r["source"] == "TrashNet"
    } == set(train)

    assert Counter(r["source"] for r in rows) == SOURCE_COUNTS
    assert Counter(CLASS_NAMES[i] for i in labels) == COUNTS

    exclusions = read_csv(
        AUDIT_DIR / "proposed_validation_exclusions.csv"
    )

    excluded = {r["candidate_path"] for r in exclusions}

    assert len(excluded) == 434
    assert not excluded & set(paths)

    assert set(UNRESOLVED_VALIDATION).issubset(val)

    weights = json.loads(weights_path.read_text())

    assert weights["training_images"] == TRAIN_N
    assert weights["training_manifest_sha256"] == MANIFEST_SHA256
    assert weights["class_counts"] == COUNTS
    assert weights["validation_weighted"] is False

    fit_weights = {}

    for name in CLASS_NAMES:
        weight = weights["class_weights"][name]

        assert math.isclose(
            weight, TRAIN_N / (6 * COUNTS[name]),
            rel_tol=1e-12
        )

        fit_weights[CLASS_TO_INDEX[name]] = weight

    assert set(fit_weights) == set(range(6))

    val_labels = [
        CLASS_TO_INDEX[Path(p).parent.name]
        for p in val
    ]

    print("PASS: All training files and class weights verified")

    return paths, labels, val, val_labels, fit_weights


# EXP-011 isolated training generator.
# Preserve deterministic epoch ordering.
# Use the corrected decoder explicitly.

import tensorflow as tf

from src.exp005_proposed_2026_11_26.data import (
    epoch_index_order
)

from .decoder import load_batch as exp011_load_batch

def training_dataset(paths, labels, training_seed):
    assert len(paths) == len(labels)
    assert len(paths) > 0

    def generator():
        for order in epoch_index_order(
            len(paths), training_seed
        ):
            for start in range(
                0, len(order), BATCH_SIZE
            ):
                indices = order[
                    start:start + BATCH_SIZE
                ]

                batch_paths = [
                    paths[i] for i in indices
                ]

                batch_labels = [
                    labels[i] for i in indices
                ]

                yield exp011_load_batch(
                    batch_paths, batch_labels
                )

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(
                shape=(None, 224, 224, 3),
                dtype=tf.float32
            ),
            tf.TensorSpec(
                shape=(None,),
                dtype=tf.int32
            )
        )
    )

    options = tf.data.Options()
    options.experimental_deterministic = True

    return dataset.with_options(options)
