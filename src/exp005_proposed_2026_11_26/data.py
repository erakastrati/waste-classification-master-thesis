"""Load the proposed EXP-005 membership. This module does not train."""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from src.exp005_proposed_2026_11_26.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    COMBINED_COUNTS,
    COMBINED_N,
    GARBAGE_MANIFEST,
    GARBAGE_TRAIN_EXCLUSIONS,
    GARBAGE_VAL_EXCLUSIONS,
    HELD_OUT_MARKERS,
    IMAGE_SIZE,
    HOUSEHOLD_EXCLUSIONS,
    HOUSEHOLD_MANIFEST,
    MANIFESTS_FROZEN,
    PREPARED_MANIFEST,
    PREPARED_MANIFEST_DIR,
    PREPARED_MANIFEST_STATUS,
    PROJECT_ROOT,
    REALWASTE_MANIFEST,
    TACO_COUNTS,
    TACO_EXCLUSIONS,
    TACO_MANIFEST,
    TACO_N,
    TRAINING_SEED,
    TRAIN_MANIFEST,
    TRAIN_SHA256,
    UNRESOLVED_VALIDATION,
    TRASHNET_TRAIN_COUNTS,
    VAL_COUNTS,
    VAL_MANIFEST,
    VAL_SHA256,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_lines(path):
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        raise ValueError(f"Repeated path in {path}")
    return lines


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def guard(path):
    text = str(path)
    if any(marker in text for marker in HELD_OUT_MARKERS):
        raise RuntimeError(f"Refusing held-out path: {path}")


def class_of(relative):
    name = Path(relative).parent.name
    if name not in CLASS_TO_INDEX:
        raise ValueError(f"Path is outside the six-class order: {relative}")
    return name


def load_split():
    if sha256_file(TRAIN_MANIFEST) != TRAIN_SHA256 or sha256_file(VAL_MANIFEST) != VAL_SHA256:
        raise RuntimeError("Frozen TrashNet manifest hash changed")
    train_paths = read_lines(TRAIN_MANIFEST)
    val_paths = read_lines(VAL_MANIFEST)
    if len(train_paths) != 2016 or len(val_paths) != 492:
        raise RuntimeError("Frozen split counts changed")
    if set(train_paths) & set(val_paths):
        raise RuntimeError("Frozen train and validation share a path")
    train_counts = Counter(class_of(path) for path in train_paths)
    val_counts = Counter(class_of(path) for path in val_paths)
    if dict(train_counts) != TRASHNET_TRAIN_COUNTS or dict(val_counts) != VAL_COUNTS:
        raise RuntimeError("Frozen class counts changed")
    for path in train_paths + val_paths:
        guard(path)
        if not (PROJECT_ROOT / path).is_file():
            raise FileNotFoundError(path)
    return train_paths, val_paths


def load_taco():
    rows = read_csv(TACO_MANIFEST)
    excluded = read_csv(TACO_EXCLUSIONS)
    if len(rows) != TACO_N or len(excluded) != 18:
        raise RuntimeError(f"TACO candidate is {len(rows)} rows with {len(excluded)} exclusions")
    excluded_ids = {row["review_id"] for row in excluded}
    if len(excluded_ids) != 18 or excluded_ids & {row["review_id"] for row in rows}:
        raise RuntimeError("An excluded TACO crop is in the training candidate")
    paths = []
    labels = []
    for row in rows:
        relative = row["source_path"]
        guard(relative)
        if class_of(relative) != row["proposed_class"] or row["proposed_class"] not in CLASS_NAMES:
            raise ValueError(f"TACO class does not match its directory: {relative}")
        if not (PROJECT_ROOT / relative).is_file():
            raise FileNotFoundError(relative)
        paths.append(relative)
        labels.append(CLASS_TO_INDEX[row["proposed_class"]])
    if len(paths) != len(set(paths)):
        raise RuntimeError("TACO candidate repeats a path")
    counts = Counter(CLASS_NAMES[label] for label in labels)
    if dict(counts) != TACO_COUNTS:
        raise RuntimeError(f"TACO class counts are {dict(counts)}")
    return paths, labels


def load_training_inventory():
    train_paths, val_paths = load_split()
    taco_paths, taco_labels = load_taco()
    if set(train_paths) & set(taco_paths):
        raise RuntimeError("TrashNet and TACO training paths overlap")
    labels = [CLASS_TO_INDEX[class_of(path)] for path in train_paths] + taco_labels
    paths = list(train_paths) + taco_paths
    if len(paths) != COMBINED_N:
        raise RuntimeError(f"Combined training count is {len(paths)}")
    counts = Counter(CLASS_NAMES[label] for label in labels)
    if dict(counts) != COMBINED_COUNTS:
        raise RuntimeError(f"Combined class counts are {dict(counts)}")
    val_labels = [CLASS_TO_INDEX[class_of(path)] for path in val_paths]
    return paths, labels, val_paths, val_labels


def assert_confirmed_leaks_absent():
    """The proposed manifests themselves omit the confirmed Garbage copies."""
    included = {
        "garbage": {row["source_path"] for row in read_csv(GARBAGE_MANIFEST)},
        "household": {row["source_path"] for row in read_csv(HOUSEHOLD_MANIFEST)},
        "realwaste": {row["source_path"] for row in read_csv(REALWASTE_MANIFEST)},
    }
    validation_rows = read_csv(GARBAGE_VAL_EXCLUSIONS)
    training_rows = read_csv(GARBAGE_TRAIN_EXCLUSIONS)
    validation_paths = {row["candidate_path"] for row in validation_rows}
    training_paths = {row["candidate_path"] for row in training_rows}
    reasons = Counter(row["reason"] for row in validation_rows)
    if len(validation_paths) != 434 or reasons["byte_identical_to_frozen_validation"] != 432:
        raise RuntimeError("The 432 exact validation copies are not the recorded exclusion set")
    if reasons["near_copy_of_frozen_validation"] != 2:
        raise RuntimeError("The two perceptual validation copies are not both excluded")
    if len(training_paths) != 1776 or validation_paths & training_paths:
        raise RuntimeError("The training-copy exclusion is not 1,776 disjoint files")
    if validation_paths & included["garbage"] or training_paths & included["garbage"]:
        raise RuntimeError("A confirmed Garbage copy remains in the proposed Garbage manifest")
    household_excluded = {row["source_path"] for row in read_csv(HOUSEHOLD_EXCLUSIONS)}
    if len(household_excluded) != 17 or household_excluded & included["household"]:
        raise RuntimeError("A conflicting Household file remains in the 5,983-image candidate")
    val_hashes = set()
    _, val_paths = load_split()
    for relative in val_paths:
        val_hashes.add(sha256_file(PROJECT_ROOT / relative))
    for name, path in (
        ("taco", TACO_MANIFEST),
        ("realwaste", REALWASTE_MANIFEST),
        ("household", HOUSEHOLD_MANIFEST),
        ("garbage", GARBAGE_MANIFEST),
    ):
        hits = [row["source_path"] for row in read_csv(path) if row["sha256"] in val_hashes]
        if hits:
            raise RuntimeError(f"Frozen validation bytes remain in {name}: {hits[:3]}")
    return {
        "validation_leakage_excluded": 434,
        "exact_validation_copies": 432,
        "perceptual_validation_copies": 2,
        "training_redundancy_excluded": 1776,
        "exclusion_lists_overlap": 0,
        "validation_bytes_remaining": 0,
    }


def epoch_index_order(n_images, training_seed):
    """Successive full-list shuffles from one random.Random(training_seed)."""
    order = list(range(n_images))
    rng = random.Random(training_seed)
    while True:
        rng.shuffle(order)
        yield list(order)


def first_epoch_order(n_images, training_seed):
    return next(epoch_index_order(n_images, training_seed))


def training_dataset(paths, labels, training_seed):
    """Infinite dataset. The arm name is not part of the shuffle."""
    import tensorflow as tf
    from src.retraining.data import load_batch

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


def validation_dataset(paths, labels):
    """Manifest order. This dataset is never shuffled and never class-weighted."""
    import tensorflow as tf
    from src.retraining.data import load_batch

    def generator():
        for start in range(0, len(paths), BATCH_SIZE):
            yield load_batch(paths[start:start + BATCH_SIZE], labels[start:start + BATCH_SIZE])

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


def frozen_weight_record():
    """Calculate the six weights from the frozen manifest. Refuses before a freeze."""
    if MANIFESTS_FROZEN is not True:
        raise RuntimeError(
            "Class weights stay uncalculated while the training manifest is unfrozen."
        )
    rows = read_csv(PREPARED_MANIFEST)
    summary = json.loads((PREPARED_MANIFEST_DIR / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "frozen" or summary.get("frozen") is not True:
        raise RuntimeError("The manifest summary is not a freeze record")
    if sha256_file(PREPARED_MANIFEST) != summary["manifest_sha256"]:
        raise RuntimeError("The frozen manifest hash does not match its summary")
    counts = Counter(row["class_name"] for row in rows)
    total = len(rows)
    if total != COMBINED_N or dict(counts) != COMBINED_COUNTS:
        raise RuntimeError("The frozen manifest no longer has the approved counts")
    weights = []
    for index, name in enumerate(CLASS_NAMES):
        denominator = len(CLASS_NAMES) * counts[name]
        weight = total / denominator
        weights.append({
            "index": index,
            "class": name,
            "count": counts[name],
            "numerator": total,
            "denominator": denominator,
            "weight": weight,
            "weight_repr": repr(weight),
        })
    return {
        "formula": "N / (6 * n_c)",
        "manifest_sha256": summary["manifest_sha256"],
        "total_training_images": total,
        "weights": weights,
        "applied_to": "model.fit class_weight on the training loss only",
        "validation": "unweighted",
    }


def prepare_training_manifest():
    """Write the freeze-ready membership file. This function does not freeze it."""
    if MANIFESTS_FROZEN is True:
        raise RuntimeError("Refusing to rewrite a manifest after the freeze flag is set")
    if PREPARED_MANIFEST_DIR.exists():
        raise RuntimeError(f"Prepared manifest directory already exists: {PREPARED_MANIFEST_DIR}")
    paths, labels, val_paths, val_labels = load_training_inventory()
    leaks = assert_confirmed_leaks_absent()
    if set(paths) & set(val_paths):
        raise RuntimeError("Training and validation paths overlap")
    taco_sha = {row["source_path"]: row["sha256"] for row in read_csv(TACO_MANIFEST)}
    val_sha = {sha256_file(PROJECT_ROOT / relative) for relative in val_paths}
    unresolved = []
    for relative in UNRESOLVED_VALIDATION:
        if relative not in val_paths or relative in paths:
            raise RuntimeError(f"Unresolved validation image is not only in validation: {relative}")
        unresolved.append(relative)
    rows = []
    training_sha = {}
    for index, (relative, label) in enumerate(zip(paths, labels)):
        guard(relative)
        source = "trashnet_train" if index < 2016 else "taco"
        digest = sha256_file(PROJECT_ROOT / relative)
        if source == "taco" and taco_sha.get(relative) != digest:
            raise RuntimeError(f"TACO provenance hash mismatch: {relative}")
        if digest in val_sha or digest in training_sha:
            raise RuntimeError(f"Training file repeats a hash: {relative}")
        training_sha[digest] = relative
        name = CLASS_NAMES[label]
        if class_of(relative) != name:
            raise RuntimeError(f"Label does not match the directory: {relative}")
        rows.append({
            "row_index": index,
            "source": source,
            "relative_path": relative,
            "class_name": name,
            "label": label,
            "sha256": digest,
            "bytes": (PROJECT_ROOT / relative).stat().st_size,
        })
    if len(rows) != COMBINED_N:
        raise RuntimeError("Prepared row count changed")
    counts = Counter(row["class_name"] for row in rows)
    if dict(counts) != COMBINED_COUNTS:
        raise RuntimeError(f"Prepared counts are {dict(counts)}")
    order = first_epoch_order(len(rows), TRAINING_SEED)
    PREPARED_MANIFEST_DIR.mkdir(parents=True)
    with PREPARED_MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    membership = "\n".join(row["relative_path"] for row in rows).encode("utf-8")
    summary = {
        "status": PREPARED_MANIFEST_STATUS,
        "frozen": False,
        "training_images": len(rows),
        "validation_images": len(val_paths),
        "class_order": list(CLASS_NAMES),
        "class_counts": {name: counts[name] for name in CLASS_NAMES},
        "sources": {"trashnet_train": 2016, "taco": TACO_N},
        "train_manifest_sha256": sha256_file(TRAIN_MANIFEST),
        "val_manifest_sha256": sha256_file(VAL_MANIFEST),
        "taco_manifest_sha256": sha256_file(TACO_MANIFEST),
        "membership_sha256": hashlib.sha256(membership).hexdigest(),
        "manifest_sha256": sha256_file(PREPARED_MANIFEST),
        "first_epoch_order_sha256": hashlib.sha256(
            ",".join(str(index) for index in order).encode("utf-8")
        ).hexdigest(),
        "shuffle": "random.Random(42) shuffles the full manifest order at every epoch; the arm name is not an input",
        "validation_order": "frozen val.txt order",
        "unresolved_validation_retained": unresolved,
        "confirmed_leak_check": leaks,
        "validation_hash_overlap": 0,
        "class_weights_calculated": False,
    }
    (PREPARED_MANIFEST_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    verify_prepared_manifest()
    return summary


def verify_prepared_manifest():
    summary = json.loads((PREPARED_MANIFEST_DIR / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] == PREPARED_MANIFEST_STATUS:
        if summary["frozen"] is not False or MANIFESTS_FROZEN is not False:
            raise RuntimeError("The unfrozen manifest disagrees with the package flag")
    elif summary["status"] == "frozen":
        if summary["frozen"] is not True or MANIFESTS_FROZEN is not True:
            raise RuntimeError("The frozen manifest disagrees with the package flag")
    else:
        raise RuntimeError(f"Unknown manifest status {summary['status']}")
    if sha256_file(PREPARED_MANIFEST) != summary["manifest_sha256"]:
        raise RuntimeError("Prepared manifest hash changed")
    if summary["train_manifest_sha256"] != TRAIN_SHA256 or summary["val_manifest_sha256"] != VAL_SHA256:
        raise RuntimeError("Prepared manifest does not cite the frozen TrashNet split")
    rows = read_csv(PREPARED_MANIFEST)
    paths, labels, val_paths, _val_labels = load_training_inventory()
    if [row["relative_path"] for row in rows] != paths:
        raise RuntimeError("Prepared manifest membership differs from the loader")
    if [int(row["label"]) for row in rows] != labels:
        raise RuntimeError("Prepared manifest labels differ from the loader")
    if len(val_paths) != 492 or summary["training_images"] != 5668:
        raise RuntimeError("Prepared manifest counts differ from the loader")

    # Verify actual training files against the frozen inventory.
    expected_hash = "c28dce98b40b405ea0c86420884bc06ceefb44926dbc184658f3821808fb2e6c"
    if sha256_file(PREPARED_MANIFEST) != expected_hash:
        raise RuntimeError("Unexpected EXP-005 manifest hash")

    if sha256_file(TACO_MANIFEST) != summary["taco_manifest_sha256"]:
        raise RuntimeError("TACO manifest changed")

    _, validation_paths = load_split()
    if len(validation_paths) != 492:
        raise RuntimeError("Unexpected validation count")

    validation_hashes = set()
    for relative in validation_paths:
        guard(relative)
        validation_hashes.add(sha256_file(PROJECT_ROOT / relative))

    seen_hashes = set()
    for row in read_csv(PREPARED_MANIFEST):
        relative = row["relative_path"]
        guard(relative)
        path = PROJECT_ROOT / relative
        actual = sha256_file(path)

        if actual != row["sha256"]:
            raise RuntimeError(f"Training image changed: {relative}")

        if path.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"Training file size changed: {relative}")

        if actual in validation_hashes:
            raise RuntimeError(f"Validation overlap: {relative}")

        if actual in seen_hashes:
            raise RuntimeError(f"Duplicate training image: {relative}")

        seen_hashes.add(actual)

    return summary
