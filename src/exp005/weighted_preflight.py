"""Read-only preflight for the seed-42 class-weighted EXP-005 arm.

This module does not call fit, does not create a run directory, and does not
read the 600-image set.
"""

import inspect
import json

import numpy as np
import tensorflow as tf
from keras.losses import SparseCategoricalCrossentropy
from keras.src.trainers.data_adapters.tf_dataset_adapter import (
    make_class_weight_map_fn,
)

from src.exp005.data import epoch_index_order, training_inventory
from src.exp005.evidence import assert_output_directory, configuration
from src.exp005.model import load_prepared_model, sha256_file, weight_checksum
from src.retraining.frozen_split_2026_11_21 import FROZEN_EXPECTED_VAL_N as CLEAN_EXPECTED_VAL_N
from src.exp005.protocol import (
    CLASS_NAMES,
    COMBINED_TRAIN_N,
    EXPECTED_COMBINED_COUNTS,
    HELD_OUT_MARKERS,
    PARENT_SHA256,
    PROJECT_ROOT,
    WEIGHTED_ARM,
    WEIGHTED_SEED,
    keras_fit_class_weight,
    run_directory,
)

AUDIT_PATH = PROJECT_ROOT / "results/retraining_2026/audit/EXP-005_weighted_preflight.json"
UNWEIGHTED_CONFIG = (
    PROJECT_ROOT / "experiments/EXP-005-corrected/runs/seed_42/config.json"
)
PROTECTED = {
    "experiments/EXP-005-corrected/runs/seed_42/best.keras": (
        "12bc5447d05c2eeb08709e614106e459760608144eb0d02b79806824df33f62a"
    ),
    "experiments/EXP-005-control/runs/seed_42/best.keras": (
        "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879"
    ),
    "experiments/EXP-005/runs/seed_42/best.keras": (
        "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10"
    ),
    "experiments/EXP-004/runs/seed_42/published.keras": PARENT_SHA256[42],
}


def _record(checks, name, status, detail):
    checks.append({"check": name, "status": status, "detail": detail})
    print(f"{status} {name}: {detail}")


def _protected_hashes():
    found = {}
    for relative, expected in PROTECTED.items():
        path = PROJECT_ROOT / relative
        digest = sha256_file(path) if path.is_file() else None
        found[relative] = {"sha256": digest, "expected": expected, "matches": digest == expected}
    found["unweighted_config"] = sha256_file(UNWEIGHTED_CONFIG)
    return found


def _write_audit(payload):
    relative = AUDIT_PATH.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != "results/retraining_2026/audit/EXP-005_weighted_preflight.json":
        raise RuntimeError(f"Refusing to write the weighted preflight to {relative}")
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = AUDIT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(AUDIT_PATH)


def _diff(left, right):
    diffs = []

    def walk(a, b, prefix):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b), key=str):
                path = prefix + (key,)
                if key not in a:
                    diffs.append((path, "missing", "present"))
                elif key not in b:
                    diffs.append((path, "present", "missing"))
                else:
                    walk(a[key], b[key], path)
            return
        if a != b:
            diffs.append((path if False else prefix, a, b))

    walk(left, right, ())
    return diffs


def main():
    checks = []
    before = _protected_hashes()
    planned = run_directory(WEIGHTED_ARM, WEIGHTED_SEED)
    saved = json.loads(UNWEIGHTED_CONFIG.read_text(encoding="utf-8"))
    unweighted_paths, unweighted_labels, unweighted_val, unweighted_val_labels, listing = (
        training_inventory("taco")
    )
    weighted_paths, weighted_labels, weighted_val, weighted_val_labels, weighted_listing = (
        training_inventory(WEIGHTED_ARM)
    )
    parent = saved["parent"]["sha256"]
    unweighted_config = configuration(
        "taco",
        42,
        unweighted_paths,
        unweighted_val,
        parent,
        listing,
        unweighted_labels,
    )
    weighted_config = configuration(
        WEIGHTED_ARM,
        42,
        weighted_paths,
        weighted_val,
        parent,
        weighted_listing,
        weighted_labels,
    )
    saved_without_git = {key: value for key, value in saved.items() if key != "git"}
    reconstruct = _diff(saved_without_git, unweighted_config)
    allowed = {("experiment",), ("arm",), ("class_weight",), ("class_weighting",)}
    weighted_diffs = _diff(saved_without_git, weighted_config)
    unexpected = [diff for diff in weighted_diffs if diff[0] not in allowed]
    if reconstruct or unexpected:
        detail = {
            "unweighted_reconstruction": [list(item[0]) for item in reconstruct[:12]],
            "unexpected_weighted_differences": [list(item[0]) for item in unexpected[:12]],
        }
        _record(checks, "1. configuration identity", "FAIL", json.dumps(detail))
    else:
        _record(
            checks,
            "1. configuration identity",
            "PASS",
            "Differences are experiment, arm, class_weight, and class_weighting. Git is added when a run starts.",
        )

    same_parent = (
        weighted_config["parent"]["file"] == saved["parent"]["file"]
        and weighted_config["parent"]["sha256"] == saved["parent"]["sha256"]
        and sha256_file(PROJECT_ROOT / saved["parent"]["file"]) == PARENT_SHA256[42]
    )
    _record(
        checks,
        "2. same EXP-004 parent",
        "PASS" if same_parent else "FAIL",
        weighted_config["parent"]["sha256"],
    )

    same_images = (
        weighted_paths == unweighted_paths
        and weighted_labels == unweighted_labels
        and weighted_val == unweighted_val
        and weighted_val_labels == unweighted_val_labels
        and weighted_listing == listing
        and len(weighted_paths) == COMBINED_TRAIN_N
        and len(weighted_val) == CLEAN_EXPECTED_VAL_N
    )
    _record(
        checks,
        "3. same images, labels, and order",
        "PASS" if same_images else "FAIL",
        f"{len(weighted_paths)} training and {len(weighted_val)} validation paths",
    )

    first_unweighted = next(epoch_index_order(len(unweighted_paths), 42))
    first_weighted = next(epoch_index_order(len(weighted_paths), 42))
    model, description = load_prepared_model(42)
    before_weights = weight_checksum(model)
    augmentation = [
        layer.get_config().get("seed")
        for layer in model.layers
        if layer.name in {"random_flip", "random_rotation", "random_zoom", "random_contrast"}
    ]
    same_procedure = (
        first_unweighted == first_weighted
        and len(augmentation) == 4
        and all(seed == 42 for seed in augmentation)
        and description["random_seed"] == 42
        and description["optimizer_iterations"] == 0
        and abs(description["learning_rate"] - 1e-5) < 1e-8
        and description["trainable_parameters"] == 164742
        and weighted_config["augmentation"] == saved["augmentation"]
        and weighted_config["optimizer"] == saved["optimizer"]
    )
    _record(
        checks,
        "4. same seed, shuffle, augmentation, and optimizer",
        "PASS" if same_procedure else "FAIL",
        f"first-epoch order length {len(first_weighted)}, augmentation seeds {augmentation}",
    )

    record = weighted_config["class_weighting"]
    counts = [record["counts_by_class"][name] for name in CLASS_NAMES]
    expected = [EXPECTED_COMBINED_COUNTS[name] for name in CLASS_NAMES]
    fit_weights = keras_fit_class_weight(record)
    formula_ok = all(
        row["weight"] == row["numerator"] / row["denominator"]
        and row["numerator"] == 4843
        and row["denominator"] == 6 * row["count"]
        and json.loads(json.dumps(row["weight"])) == row["weight"]
        for row in record["weights"]
    )
    _record(
        checks,
        "5. class weights match 4843 training samples",
        "PASS" if counts == expected and formula_ok and sum(counts) == 4843 else "FAIL",
        json.dumps(record["weights_by_class"]),
    )

    synthetic_labels = tf.constant([0, 1, 2, 3, 4, 5, 0, 5], dtype=tf.int32)
    synthetic = tf.data.Dataset.from_tensors((
        tf.zeros((8, 224, 224, 3), dtype=tf.float32),
        synthetic_labels,
    ))
    mapped = synthetic.map(make_class_weight_map_fn(fit_weights))
    _images, labels_out, sample_weight = next(iter(mapped))
    expected_sample_weight = np.array(
        [fit_weights[int(label)] for label in labels_out.numpy()], dtype=np.float32
    )
    probabilities = np.full((8, 6), 0.02, dtype=np.float32)
    for index, label in enumerate(labels_out.numpy()):
        probabilities[index, int(label)] = 0.90
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    loss_fn = SparseCategoricalCrossentropy()
    weighted_loss = float(loss_fn(labels_out, probabilities, sample_weight=sample_weight))
    per_sample = tf.keras.losses.sparse_categorical_crossentropy(
        labels_out, probabilities
    ).numpy()
    manual = float((per_sample * sample_weight.numpy()).sum() / len(per_sample))
    fit_source = inspect.getsource(
        __import__("src.exp005.train", fromlist=["run"]).run
    )
    keras_fit = inspect.getsource(model.fit)
    loss_ok = (
        np.allclose(sample_weight.numpy(), expected_sample_weight)
        and abs(weighted_loss - manual) < 1e-5
        and "class_weight=fit_class_weight" in fit_source
        and "validation_data=validation_dataset(val_paths, val_labels)" in fit_source
        and "class_weight=class_weight" in keras_fit
        and "sample_weight=val_sample_weight" in keras_fit
        and "class_weight=class_weight" not in keras_fit.split("Run validation.", 1)[-1]
        and weight_checksum(model) == before_weights
    )
    _record(
        checks,
        "6. weighted training loss",
        "PASS" if loss_ok else "FAIL",
        (
            f"sample weights match the formula; Keras reduction sum_over_batch_size "
            f"gives {weighted_loss:.8f}. Validation is constructed without class_weight. "
            f"fit was not called."
        ),
    )

    after_hashes = _protected_hashes()
    directory_absent = not planned.exists() and not (
        PROJECT_ROOT / "experiments/EXP-005-weighted"
    ).exists()
    try:
        assert_output_directory(planned)
        allowed_path = True
    except Exception as exc:
        allowed_path = False
        path_error = str(exc)
    else:
        path_error = planned.relative_to(PROJECT_ROOT).as_posix()
    try:
        assert_output_directory(
            PROJECT_ROOT / "experiments/EXP-005-corrected/runs/seed_42"
        )
        corrected_blocked = False
    except Exception:
        corrected_blocked = True
    from src.exp005.train import run

    created = False
    try:
        run(WEIGHTED_ARM, 42)
    except RuntimeError as exc:
        unauthorized = "not authorized" in str(exc)
    else:
        unauthorized = False
    created = planned.exists()
    protected_ok = (
        before == after_hashes
        and all(item["matches"] for key, item in before.items() if key != "unweighted_config")
        and directory_absent
        and not created
        and allowed_path
        and corrected_blocked
        and unauthorized
    )
    _record(
        checks,
        "7. completed files protected",
        "PASS" if protected_ok else "FAIL",
        path_error if protected_ok else json.dumps({
            "directory_absent": directory_absent,
            "unauthorized": unauthorized,
            "created": created,
            "corrected_blocked": corrected_blocked,
            "hashes": before,
        }),
    )

    held_out = [
        path for path in weighted_paths + weighted_val
        if any(marker in path for marker in HELD_OUT_MARKERS)
    ]
    _record(
        checks,
        "8. held-out set unused",
        "PASS" if not held_out and weighted_config["held_out_600_used"] is False else "FAIL",
        f"held-out paths {len(held_out)}",
    )

    decision = "PASS" if all(item["status"] == "PASS" for item in checks) else "NO-GO"
    payload = {
        "study": "EXP-005-weighted",
        "preflight": decision,
        "training_authorized": False,
        "training_started": False,
        "fit_called": False,
        "output_directory": planned.relative_to(PROJECT_ROOT).as_posix(),
        "output_directory_exists": planned.exists(),
        "parent": weighted_config["parent"],
        "class_weighting": record,
        "keras_class_weight": {str(key): value for key, value in fit_weights.items()},
        "checks": checks,
        "protected_hashes": before,
    }
    _write_audit(payload)
    print(json.dumps({"preflight": decision, "fit_called": False}))
    return payload


if __name__ == "__main__":
    main()
