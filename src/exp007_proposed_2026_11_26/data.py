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
    assert "real_test_dataset" not in relative

    path = (PROJECT_ROOT / relative).resolve()

    assert path.is_relative_to(
        (PROJECT_ROOT / prefix).resolve()
    )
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

    assert sha256_file(REALWASTE_MANIFEST) == REALWASTE_SHA256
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

    realwaste = read_csv(REALWASTE_MANIFEST)

    assert len(realwaste) == 3587

    realwaste_index = {
        r["source_path"]: r for r in realwaste
    }

    assert len(realwaste_index) == 3587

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

        elif row["source"] == "RealWaste":
            path = safe_file(
                relative, "data/realwaste-dataset/"
            )
            source = realwaste_index[relative]

            assert source["decision"] == "include"
            assert source["original_category"] != "Textile Trash"
            assert source["proposed_class"] == name
            assert source["sha256"] == row["sha256"]

        else:
            raise RuntimeError("Unexpected training source")

        digest = sha256_file(path)

        assert digest == row["sha256"]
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
        if r["source"] == "RealWaste"
    } == set(realwaste_index)

    assert Counter(r["source"] for r in rows) == {
        "TrashNet": 2016,
        "RealWaste": 3587,
    }

    assert Counter(
        CLASS_NAMES[i] for i in labels
    ) == COUNTS

    assert not set(paths) & set(val)
    assert set(UNRESOLVED_VALIDATION).issubset(val)

    weights_path = MANIFEST_DIR / "class_weights.json"

    assert sha256_file(weights_path) == (
        summary["class_weights_sha256"]
    )

    weights = json.loads(weights_path.read_text())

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
