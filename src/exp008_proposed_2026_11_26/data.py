import json
import math
from collections import Counter
from pathlib import Path

from .protocol import *

from src.exp005_proposed_2026_11_26.data import (
    sha256_file,
    read_csv,
    load_split,
    training_dataset,
    validation_dataset,
    first_epoch_order,
)

def safe_file(relative, prefix):
    assert relative.startswith(prefix)
    assert "real_test_dataset" not in relative.lower()

    path = (PROJECT_ROOT / relative).resolve()

    assert path.is_relative_to(
        (PROJECT_ROOT / prefix).resolve()
    )
    assert "real_test_dataset" not in str(path).lower()
    assert path.is_file()

    return path


def verify_inventory():
    summary = json.loads(
        (MANIFEST_DIR / "summary.json").read_text()
    )

    assert summary["status"] == "frozen"
    assert summary["frozen"] is True
    assert summary["perceptual_audit_binding_verified"] is True
    assert summary["held_out_600_authorized"] is False

    assert sha256_file(MANIFEST) == MANIFEST_SHA256
    assert summary["manifest_sha256"] == MANIFEST_SHA256

    assert sha256_file(TACO_MANIFEST) == TACO_SHA256
    assert sha256_file(HOUSEHOLD_MANIFEST) == HOUSEHOLD_SHA256

    binding_path = MANIFEST_DIR / "perceptual_audit_binding.json"

    assert sha256_file(binding_path) == BINDING_SHA256
    assert summary["perceptual_audit_binding_sha256"] == BINDING_SHA256

    binding = json.loads(binding_path.read_text())

    assert binding["status"] == "PASS_MEMBERSHIP_BINDING"
    assert binding["manifest_sha256"] == MANIFEST_SHA256
    assert binding["confirmed_exclusion_overlap"] == 0
    assert binding["manual_review_accepted"] is True
    assert binding["held_out_600_accessed"] is False
    assert summary["training_authorized"] is False
    assert summary["exact_train_validation_overlap"] == 0
    assert summary["decoded_pixel_train_validation_overlap"] == 0
    assert summary["retained_decoded_pixel_duplicate_groups"] == 0
    assert summary["taco_replay"] is True
    assert summary["realwaste_replay"] is False

    assert sha256_file(TRAIN_MANIFEST) == TRAIN_SHA256
    assert sha256_file(VAL_MANIFEST) == VAL_SHA256

    assert sha256_file(AUDIT_DIR / "inventory.csv") == (
        summary["audit_inventory_sha256"]
    )
    assert sha256_file(AUDIT_DIR / "audit_report.md") == (
        summary["audit_report_sha256"]
    )

    train, val = load_split()
    rows = read_csv(MANIFEST)

    assert len(rows) == TRAIN_N
    assert len(val) == VAL_N

    audit = read_csv(AUDIT_DIR / "inventory.csv")

    audited_val = {
        (r["path"], r["file_sha256"], r["class_name"])
        for r in audit
        if r["dataset"] == "trashnet_val"
    }

    val_hashes = set()

    for relative in val:
        path = safe_file(relative, "data/trashNet-dataset/")
        digest = sha256_file(path)

        assert (
            relative, digest, path.parent.name
        ) in audited_val

        val_hashes.add(digest)

    assert len(val_hashes) == VAL_N

    taco = read_csv(TACO_MANIFEST)
    household = read_csv(HOUSEHOLD_MANIFEST)

    assert len(taco) == 3652
    assert len(household) == 5983

    source_indexes = {
        "TACO": {r["source_path"]: r for r in taco},
        "Household": {r["source_path"]: r for r in household},
    }

    assert len(source_indexes["TACO"]) == 3652
    assert len(source_indexes["Household"]) == 5983

    audited_training = {
        (r["dataset"], r["path"],
         r["file_sha256"], r["class_name"])
        for r in audit
    }

    source_mapping = {
        "TrashNet": "trashnet_train",
        "TACO": "taco",
        "Household": "household",
    }

    paths = []
    labels = []
    seen_hashes = set()

    for row in rows:
        relative = row["relative_path"]
        name = row["class_name"]
        label = int(row["label"])

        assert CLASS_NAMES[label] == name
        assert 0 <= label < 6

        if row["source"] == "TrashNet":
            path = safe_file(
                relative, "data/trashNet-dataset/"
            )
            assert path.parent.name == name

        elif row["source"] in ("TACO", "Household"):

            prefix = (
                "results/retraining_2026/candidate_datasets/"
                "taco_display_coordinates_2026_11_26/crops/"
                if row["source"] == "TACO"
                else "data/household-waste/images/"
            )

            path = safe_file(relative, prefix)
            source = source_indexes[row["source"]][relative]

            assert source["decision"] == "include"
            assert source["proposed_class"] == name
            assert source["sha256"] == row["sha256"]
            assert int(source["bytes"]) == int(row["bytes"])

        else:
            raise RuntimeError("Unexpected training source")

        digest = sha256_file(path)

        assert digest == row["sha256"]

        assert (
            source_mapping[row["source"]],
            relative, digest, name
        ) in audited_training
        assert path.stat().st_size == int(row["bytes"])
        assert digest not in val_hashes
        assert digest not in seen_hashes

        seen_hashes.add(digest)
        paths.append(relative)
        labels.append(label)

    assert len(paths) == len(set(paths)) == TRAIN_N

    assert [
        r["relative_path"] for r in rows
        if r["source"] == "TrashNet"
    ] == train

    assert {
        r["relative_path"] for r in rows
        if r["source"] == "TACO"
    } == set(source_indexes["TACO"])

    retained_household = {
        r["relative_path"] for r in rows
        if r["source"] == "Household"
    }

    excluded_path = MANIFEST_DIR / "excluded_exact_duplicates.csv"

    assert sha256_file(excluded_path) == (
        summary["excluded_manifest_sha256"]
    )

    excluded = read_csv(excluded_path)
    assert len(excluded) == 326

    excluded_household = {
        r["relative_path"] for r in excluded
    }

    assert len(excluded_household) == 326
    assert not retained_household & excluded_household

    assert (
        retained_household | excluded_household
    ) == set(source_indexes["Household"])

    retained_index = {
        r["relative_path"]: r for r in rows
    }

    for r in excluded:
        assert r["source"] == "Household"
        kept = retained_index[r["kept_path"]]

        assert kept["source"] == "Household"
        assert kept["sha256"] == r["sha256"]
        assert kept["class_name"] == r["class_name"]

    assert Counter(
        r["source"] for r in rows
    ) == SOURCE_COUNTS

    assert Counter(
        CLASS_NAMES[i] for i in labels
    ) == COUNTS

    assert not set(paths) & set(val)
    assert set(UNRESOLVED_VALIDATION).issubset(val)

    weights_path = MANIFEST_DIR / "class_weights.json"

    assert sha256_file(weights_path) == (
        summary["class_weights_sha256"]
    )

    assert sha256_file(weights_path) == CLASS_WEIGHTS_SHA256

    weights = json.loads(weights_path.read_text())

    assert weights["total_training_images"] == TRAIN_N
    assert weights["number_of_classes"] == 6

    assert weights["manifest_sha256"] == MANIFEST_SHA256
    assert weights["validation_weighted"] is False
    assert len(weights["classes"]) == 6

    fit_weights = {}

    for row in weights["classes"]:
        index = row["index"]
        name = row["class_name"]

        assert CLASS_NAMES[index] == name
        assert row["count"] == COUNTS[name]

        expected = TRAIN_N / (6 * COUNTS[name])

        assert math.isclose(
            row["weight"], expected,
            rel_tol=1e-12
        )

        fit_weights[index] = row["weight"]

    assert set(fit_weights) == set(range(6))

    val_labels = [
        CLASS_TO_INDEX[Path(p).parent.name]
        for p in val
    ]

    return paths, labels, val, val_labels, fit_weights
