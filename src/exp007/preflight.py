"""Read-only preflight for EXP-007-corrected seed 42.

This module does not call fit, does not create a run directory, and does not
read the 600-image set.
"""

import inspect
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras.losses import SparseCategoricalCrossentropy
from keras.src.trainers.data_adapters.tf_dataset_adapter import (
    make_class_weight_map_fn,
)

from src.exp007.data import (
    epoch_index_order,
    sha_collisions,
    training_inventory,
)
from src.exp007.evidence import assert_output_directory, configuration, write_audit
from src.exp007.model import (
    assert_parent_identity,
    load_prepared_model,
    sha256_file,
    weight_checksum,
)
from src.exp007.near_duplicates import training_guard
from src.retraining.frozen_split_2026_11_21 import FROZEN_EXPECTED_VAL_N as CLEAN_EXPECTED_VAL_N
from src.exp007.protocol import (
    CLASS_NAMES,
    COMBINED_TRAIN_N,
    EXPECTED_COMBINED_COUNTS,
    FORBIDDEN_PARENTS,
    PARENT_SHA256,
    PROJECT_ROOT,
    REALWASTE_EXPECTED_N,
    RUN_RELATIVE,
    TRAINING_SEED,
    keras_fit_class_weight,
    run_directory,
    steps_for,
)

AUDIT_PATH = PROJECT_ROOT / "results/retraining_2026/audit/EXP-007_corrected_preflight.json"
HISTORICAL_TRAINER = PROJECT_ROOT / "src/training/train_realwaste_finetune.py"
PROTECTED = {
    **FORBIDDEN_PARENTS,
    "experiments/EXP-005-weighted/runs/seed_42/best.keras": PARENT_SHA256,
    "experiments/EXP-005-weighted/runs/seed_42/config.json": None,
    "experiments/EXP-005-corrected/runs/seed_42/config.json": None,
    "experiments/EXP-005-control/runs/seed_42/config.json": None,
    "experiments/EXP-006/validation_exp004_seed42/report.md": None,
    "experiments/EXP-006/validation_exp005_weighted_seed42/integrity_audit.json": None,
    "results/retraining_2026/audit/EXP-007_realwaste_validation_near_duplicates/review/pair_decisions.json": None,
    "results/retraining_2026/audit/EXP-007_realwaste_validation_near_duplicates/review/measurements.json": None,
    "results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt": (
        "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
    ),
    "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt": (
        "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
    ),
}


def _record(checks, name, status, detail):
    checks.append({"check": name, "status": status, "detail": detail})
    print(f"{status} {name}: {detail}", flush=True)


def _protected_hashes():
    found = {}
    for relative, expected in PROTECTED.items():
        path = PROJECT_ROOT / relative
        digest = sha256_file(path) if path.is_file() else None
        found[relative] = {
            "sha256": digest,
            "expected": expected,
            "matches": True if expected is None else digest == expected,
            "present": path.is_file(),
        }
    return found


def main():
    checks = []
    before = _protected_hashes()
    planned = run_directory(TRAINING_SEED)
    inventory_error = None
    try:
        train_paths, train_labels, val_paths, val_labels, listing, provenance = (
            training_inventory()
        )
    except Exception as exc:
        train_paths = train_labels = val_paths = val_labels = listing = provenance = None
        inventory_error = f"{type(exc).__name__}: {exc}"

    realwaste_paths = []
    trashnet_paths = []
    if train_paths is not None:
        realwaste_paths = [
            path for path in train_paths
            if path.startswith("data/comment10_corrected/realwaste/")
        ]
        trashnet_paths = [path for path in train_paths if path not in set(realwaste_paths)]

    model_error = None
    model = description = None
    try:
        model, description = load_prepared_model(TRAINING_SEED)
        before_weights = weight_checksum(model)
    except Exception as exc:
        model_error = f"{type(exc).__name__}: {exc}"
        before_weights = None

    parent_ok = (
        description is not None
        and description["parent_sha256"] == PARENT_SHA256
        and description["parent_relative"] == "experiments/EXP-005-weighted/runs/seed_42/best.keras"
        and PARENT_SHA256 not in FORBIDDEN_PARENTS.values()
        and all(item["matches"] and item["present"] for item in before.values())
    )
    rejected = True
    for relative, digest in FORBIDDEN_PARENTS.items():
        try:
            assert_parent_identity(PROJECT_ROOT / relative, digest)
            rejected = False
        except ValueError:
            continue
    _record(
        checks,
        "1. parent hash and forbidden checkpoints",
        "PASS" if parent_ok and rejected else "FAIL",
        model_error or description["parent_sha256"] if description else inventory_error,
    )

    head_ok = (
        description is not None
        and description["trainable_parameters"] == 164742
        and description["batch_norm_layers"] == 49
        and description["batch_norm_trainable"] == 0
        and description["optimizer_iterations"] == 0
        and abs(description["learning_rate"] - 1e-5) <= 1e-8
        and description["augmentation_config"]["random_rotation"]["factor"] == [-0.15, 0.15]
        and description["head_dropout_rate"] == 0.3
    )
    _record(
        checks,
        "2. head-only parent and fresh Adam",
        "PASS" if head_ok else "FAIL",
        model_error or (
            f"trainable {description['trainable_parameters']}, "
            f"Adam iterations {description['optimizer_iterations']}, "
            f"lr {description['learning_rate']}"
        ),
    )

    manifest_ok = (
        train_paths is not None
        and len(trashnet_paths) == 2016
        and len(val_paths) == CLEAN_EXPECTED_VAL_N
        and listing is not None
    )
    _record(
        checks,
        "3. approved TrashNet manifests",
        "PASS" if manifest_ok else "FAIL",
        inventory_error or f"train {len(trashnet_paths)} val {len(val_paths)}",
    )

    provenance_ok = (
        provenance is not None
        and provenance["keep"] == REALWASTE_EXPECTED_N
        and provenance["exclude_textile"] == 318
        and len(realwaste_paths) == REALWASTE_EXPECTED_N
    )
    _record(
        checks,
        "4. corrected RealWaste inventory and textile exclusion",
        "PASS" if provenance_ok else "FAIL",
        inventory_error or json.dumps(provenance),
    )

    weight_error = None
    weights_ok = False
    fit_weights = None
    record = None
    if train_labels is not None:
        try:
            from src.exp007.protocol import build_class_weight_record

            record = build_class_weight_record(train_labels)
            counts = [record["counts_by_class"][name] for name in CLASS_NAMES]
            expected = [EXPECTED_COMBINED_COUNTS[name] for name in CLASS_NAMES]
            fit_weights = keras_fit_class_weight(record)
            formula_ok = all(
                row["weight"] == row["numerator"] / row["denominator"]
                and row["numerator"] == COMBINED_TRAIN_N
                and row["denominator"] == 6 * row["count"]
                for row in record["weights"]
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
            weights_ok = (
                counts == expected
                and sum(counts) == COMBINED_TRAIN_N
                and formula_ok
                and np.allclose(sample_weight.numpy(), expected_sample_weight)
                and abs(weighted_loss - manual) < 1e-5
            )
        except Exception as exc:
            weight_error = f"{type(exc).__name__}: {exc}"
    _record(
        checks,
        "5. class weights from the 5603 training images",
        "PASS" if weights_ok else "FAIL",
        weight_error or (
            json.dumps(record["weights_by_class"]) if record else inventory_error
        ),
    )

    overlap_ok = False
    overlap_detail = inventory_error
    if train_paths is not None:
        try:
            val_collisions = sha_collisions(train_paths, val_paths)
            train_collisions = sha_collisions(realwaste_paths, trashnet_paths)
            taco = [
                path for path in train_paths
                if "/taco" in path or path.startswith("data/taco")
            ]
            held = [path for path in train_paths + val_paths if "real_test_dataset" in path]
            path_overlap = set(train_paths) & set(val_paths)
            steps = steps_for(len(train_paths))
            first = next(epoch_index_order(len(train_paths), TRAINING_SEED))
            second = next(epoch_index_order(len(train_paths), TRAINING_SEED))
            overlap_ok = (
                not val_collisions
                and not train_collisions
                and not taco
                and not held
                and not path_overlap
                and steps == 176
                and first == second
                and len(set(first)) == len(train_paths)
            )
            overlap_detail = (
                f"path overlap {len(path_overlap)}, validation byte collisions "
                f"{len(val_collisions)}, RealWaste/TrashNet byte collisions "
                f"{len(train_collisions)}, steps {steps}"
            )
        except Exception as exc:
            overlap_detail = f"{type(exc).__name__}: {exc}"
    _record(
        checks,
        "6. disjoint data, no TACO replay, 176 steps",
        "PASS" if overlap_ok else "FAIL",
        overlap_detail,
    )

    near_report = None
    near_error = None
    if realwaste_paths and val_paths is not None:
        try:
            near_report = training_guard(realwaste_paths, val_paths)
        except Exception as exc:
            near_error = f"{type(exc).__name__}: {exc}"
    near_ok = (
        near_error is None
        and near_report is not None
        and near_report["status"] == "PASS"
        and near_report["blocking_for_training"] is False
        and near_report["n_cleared"] == 247
        and near_report["n_confirmed"] == 0
        and near_report["n_saved_decisions"] == 247
        and not near_report["failures"]
    )
    _record(
        checks,
        "7. perceptual near-duplicates against the validation manifest",
        "PASS" if near_ok else "FAIL",
        near_error or (
            f"raw unresolved {near_report['raw_unresolved']}, "
            f"cleared {near_report['n_cleared']}, "
            f"confirmed {near_report['n_confirmed']}, "
            f"failures {near_report['failures'][:3]}"
        ),
    )

    historical_text = HISTORICAL_TRAINER.read_text(encoding="utf-8")
    historical_ok = (
        'BASE_MODEL_PATH = "results/efficientnet_taco/efficientnet_taco.keras"' in historical_text
        and 'REALWASTE_PATH  = "data/realwaste-prepared"' in historical_text
        and 'OUTPUT_DIR      = "results/efficientnet_realwaste"' in historical_text
    )
    directory_absent = not planned.exists() and not (PROJECT_ROOT / "experiments/EXP-007").exists()
    try:
        assert_output_directory(planned)
        allowed_path = planned.relative_to(PROJECT_ROOT).as_posix() == RUN_RELATIVE
    except Exception as exc:
        allowed_path = False
        path_error = str(exc)
    else:
        path_error = planned.relative_to(PROJECT_ROOT).as_posix()
    blocked = {}
    for relative in (
        "experiments/EXP-007/runs/seed_42",
        "experiments/EXP-005-weighted/runs/seed_42",
        "experiments/EXP-005-corrected/runs/seed_42",
        "results/efficientnet_realwaste",
        "experiments/EXP-007-corrected/runs/seed_123",
    ):
        try:
            assert_output_directory(PROJECT_ROOT / relative)
            blocked[relative] = False
        except Exception:
            blocked[relative] = True
    from src.exp007.train import run

    created = False
    try:
        run(TRAINING_SEED)
    except RuntimeError as exc:
        unauthorized = "not authorized" in str(exc)
    else:
        unauthorized = False
    try:
        run_directory(123)
    except ValueError:
        wrong_seed = True
    else:
        wrong_seed = False
    created = planned.exists() or (PROJECT_ROOT / "experiments/EXP-007-corrected").exists()
    output_ok = (
        historical_ok
        and directory_absent
        and allowed_path
        and all(blocked.values())
        and unauthorized
        and wrong_seed
        and not created
    )
    _record(
        checks,
        "8. output protection and unauthorized run",
        "PASS" if output_ok else "FAIL",
        path_error if output_ok else json.dumps({
            "historical_trainer_unchanged": historical_ok,
            "directory_absent": directory_absent,
            "unauthorized": unauthorized,
            "wrong_seed": wrong_seed,
            "created": created,
            "blocked": blocked,
        }),
    )

    config_ok = False
    config_error = inventory_error or model_error
    config = None
    if None not in (train_paths, description, record):
        try:
            config = configuration(
                TRAINING_SEED,
                train_paths,
                train_labels,
                val_paths,
                description["parent_sha256"],
                listing,
                provenance,
            )
            fit_source = inspect.getsource(run)
            keras_fit = inspect.getsource(model.fit)
            config_ok = (
                config["held_out_600_used"] is False
                and config["taco_replay"] is False
                and config["class_weight"] == record["weights_by_class"]
                and config["sampler"] is None
                and config["parent"]["sha256"] == PARENT_SHA256
                and config["exposure"]["optimizer_steps_per_epoch"] == 176
                and config["exposure"]["max_optimizer_updates"] == 2640
                and config["exposure"]["taco_presentations_per_epoch"] == 0
                and "class_weight=fit_class_weight" in fit_source
                and "model.fit(" in fit_source
                and "approve_training is not True" in fit_source
                and "validation_data=validation_dataset(val_paths, val_labels)" in fit_source
                and "class_weight=class_weight" in keras_fit
                and "sample_weight=val_sample_weight" in keras_fit
                and "class_weight=class_weight" not in keras_fit.split("Run validation.", 1)[-1]
                and weight_checksum(model) == before_weights
            )
        except Exception as exc:
            config_error = f"{type(exc).__name__}: {exc}"
    _record(
        checks,
        "9. evidence configuration; fit not called",
        "PASS" if config_ok else "FAIL",
        config_error or (
            "configuration records the weighted parent, 5603-image weights, "
            "and validation without class weights. fit was not called."
        ),
    )

    after = _protected_hashes()
    held_in_paths = False
    if train_paths is not None and val_paths is not None:
        held_in_paths = any(
            "real_test_dataset" in path for path in train_paths + val_paths
        )
    preserved = before == after and not planned.exists() and not held_in_paths
    _record(
        checks,
        "10. protected files unchanged and held-out set unread",
        "PASS" if preserved else "FAIL",
        f"protected hashes unchanged {before == after}; output exists {planned.exists()}; held-out paths {held_in_paths}",
    )

    statuses = {item["status"] for item in checks}
    if "FAIL" in statuses:
        decision = "NO-GO"
    elif "UNVERIFIED" in statuses:
        decision = "NEEDS VERIFICATION"
    else:
        decision = "GO"
    payload = {
        "study": "EXP-007-corrected",
        "preflight": decision,
        "training_authorized": False,
        "training_started": False,
        "fit_called": False,
        "output_directory": RUN_RELATIVE,
        "output_directory_exists": planned.exists(),
        "parent": None if config is None else config["parent"],
        "class_weighting": record,
        "keras_class_weight": None if fit_weights is None else {
            str(key): value for key, value in fit_weights.items()
        },
        "near_duplicates": None if near_report is None else {
            "status": near_report["status"],
            "blocking_for_training": near_report["blocking_for_training"],
            "failures": near_report["failures"],
            "n_cleared": near_report["n_cleared"],
            "n_confirmed": near_report["n_confirmed"],
            "n_saved_decisions": near_report["n_saved_decisions"],
            "identity_binding": near_report["identity_binding"],
            "review_file_sha256_was_stored": near_report["review_file_sha256_was_stored"],
            "decisions_sha256": near_report.get("decisions_sha256"),
            "measurements_sha256": near_report.get("measurements_sha256"),
            "screen": near_report.get("screen"),
            "matches": near_report["matches"],
            "historical_screen_report": (
                "results/retraining_2026/audit/"
                "EXP-007_realwaste_validation_near_duplicates/report.json"
            ),
        },
        "checks": checks,
        "protected_hashes": before,
    }
    write_audit(AUDIT_PATH, payload)
    print(json.dumps({
        "preflight": decision,
        "fit_called": False,
        "training_authorized": False,
    }), flush=True)
    return payload


if __name__ == "__main__":
    result = main()
    raise SystemExit(0 if result["preflight"] == "GO" else 1)
