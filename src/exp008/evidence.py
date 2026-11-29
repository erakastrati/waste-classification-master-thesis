"""Evidence records for a future EXP-008 training run.

These functions describe the files a training run must write. They do not
create a checkpoint, do not call model.fit, and do not invent metrics.
"""

import json
from pathlib import Path

import numpy as np

from src.corrected_baselines.evidence import (
    environment_record,
    git_provenance,
    sha256_file,
    write_json,
    write_predictions,
    write_status,
)
from src.corrected_baselines.metrics import validation_metrics
from src.exp008.protocol import (
    AUGMENTATION,
    BATCH_NORM_LAYERS,
    BATCH_SIZE,
    CLASS_NAMES,
    COMBINED_TRAIN_N,
    DESIGN,
    EARLY_STOPPING_PATIENCE,
    EXPERIMENT,
    EXPECTED_VAL_COUNTS,
    HEAD_DROPOUT_RATE,
    HEAD_TRAINABLE_PARAMETERS,
    IMAGE_SIZE,
    LEARNING_RATE,
    LOSS,
    MAX_EPOCHS,
    PARENT_EXPERIMENT,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
    RUN_RELATIVE,
    SCREEN_LIMIT,
    TRAINING_SEED,
    VALIDATION_NOTE,
    exposure_record,
)
from src.retraining.protocol import ADAM_KWARGS

REQUIRED_ARTIFACTS = (
    "config.json",
    "environment.json",
    "history.json",
    "selection.json",
    "evaluation.json",
    "val_predictions.csv",
    "integrity_audit.json",
    "warnings.txt",
    "status.json",
)


def _reproducibility():
    return {
        "seed_function": "keras.utils.set_random_seed",
        "seed_effects": ["python", "numpy", "tensorflow"],
        "operation_determinism": False,
        "bitwise_identical_results": False,
        "training_order": "random.Random(42) shuffles the full index list every epoch",
    }


def configuration_record(lists, parent_digest, model_description):
    if parent_digest != PARENT_SHA256:
        raise ValueError("Configuration parent is not the accepted EXP-007 checkpoint")
    if model_description.get("batch_norm_layers") != BATCH_NORM_LAYERS:
        raise ValueError("Configuration does not preserve 49 frozen BatchNormalization layers")
    if model_description.get("trainable_parameters") != HEAD_TRAINABLE_PARAMETERS:
        raise ValueError("Configuration is not head-only")
    weighting = json.loads(
        (PROJECT_ROOT / "results/retraining_2026/manifests/exp008_household_v1/policy.json").read_text(
            encoding="utf-8"
        )
    )["class_weight_audit"]
    if weighting["capped"] or weighting["modified"] or weighting["unweighted_arm"]:
        raise ValueError("Class-weight audit no longer matches the approved unmodified weights")
    if weighting["counts_by_class"] != lists["train_counts"]:
        raise ValueError("Class-weight counts do not match the training manifest")
    steps = (COMBINED_TRAIN_N + BATCH_SIZE - 1) // BATCH_SIZE
    return {
        "study": EXPERIMENT,
        "design": DESIGN,
        "training_authorized": False,
        "training_seed": TRAINING_SEED,
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "loss": LOSS,
        "label_smoothing": None,
        "metrics": ["accuracy"],
        "class_weighting": weighting,
        "sampler": None,
        "unweighted_arm": False,
        "reproducibility": _reproducibility(),
        "optimizer": {"name": "Adam", **ADAM_KWARGS, "learning_rate": LEARNING_RATE, "fresh": True},
        "max_epochs": MAX_EPOCHS,
        "optimizer_steps_per_epoch": steps,
        "max_optimizer_updates": steps * MAX_EPOCHS,
        "patience_optimizer_updates": steps * EARLY_STOPPING_PATIENCE,
        "augmentation": {"preserved_from_parent": True, "layers": AUGMENTATION, "active": "training only"},
        "head_dropout_rate": HEAD_DROPOUT_RATE,
        "trainable_policy": "head_only",
        "trainable_parameters": HEAD_TRAINABLE_PARAMETERS,
        "batch_normalization": {
            "layers": BATCH_NORM_LAYERS,
            "trainable": 0,
            "policy": "frozen with the EfficientNetB0 base",
        },
        "early_stopping": {
            "monitor": "val_accuracy",
            "patience": EARLY_STOPPING_PATIENCE,
            "restore_best_weights": True,
        },
        "checkpoint": {
            "file": "best.keras",
            "monitor": "val_accuracy",
            "mode": "max",
            "save_best_only": True,
            "tie": "an equal val_accuracy does not replace the file",
        },
        "parent": {
            "experiment": PARENT_EXPERIMENT,
            "file": PARENT_RELATIVE,
            "sha256": parent_digest,
            "loaded_with_compile": False,
        },
        "provenance": {
            "manifest_hashes": lists["hashes"],
            "n_train": COMBINED_TRAIN_N,
            "train_counts": lists["train_counts"],
            "household_keep_counts": lists["keep_counts"],
            "n_validation": len(lists["validation_paths"]),
            "taco_replay": False,
            "realwaste_replay": False,
            "held_out_600_used": False,
            "historical_78_used": False,
        },
        "near_duplicate_screen_limit": SCREEN_LIMIT,
        "metric_set": "VALIDATION",
        "independent_test_set": False,
        "validation_note": VALIDATION_NOTE,
        "model_description": {
            key: model_description[key]
            for key in ("trainable_parameters", "batch_norm_layers", "batch_norm_trainable")
        },
    }


def assert_not_a_fabricated_run(directory):
    resolved = Path(directory).resolve()
    relative = None
    try:
        relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        relative = None
    if relative == RUN_RELATIVE or (relative or "").startswith("experiments/EXP-008"):
        raise RuntimeError("Refusing to write EXP-008 run results before training authorization")
    if resolved.name == "best.keras" or (resolved / "best.keras").exists():
        raise RuntimeError("Refusing to create or accompany a checkpoint")


def write_schema_fixture(directory):
    """Write an empty-of-metrics schema sample outside the experiment tree.

    The fixture proves the writer emits every required name. It is not a run.
    """
    directory = Path(directory)
    assert_not_a_fabricated_run(directory)
    if "real_test_dataset" in str(directory):
        raise RuntimeError("Refusing a held-out output path")
    directory.mkdir(parents=True, exist_ok=False)
    config = {
        "study": EXPERIMENT,
        "schema_fixture": True,
        "training_executed": False,
        "metrics": None,
        "required_artifacts": list(REQUIRED_ARTIFACTS),
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (directory / "environment.json").write_text("{}\n", encoding="utf-8")
    (directory / "history.json").write_text('{"epochs": [], "training_executed": false}\n', encoding="utf-8")
    (directory / "selection.json").write_text(
        '{"file": null, "training_executed": false, "rule": "highest val_accuracy; ties do not replace"}\n',
        encoding="utf-8",
    )
    (directory / "evaluation.json").write_text(
        json.dumps({
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "training_executed": False,
            "accuracy": None,
            "macro_f1": None,
            "per_class": None,
            "confusion_matrix": None,
            "note": VALIDATION_NOTE,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    write_predictions(
        directory / "val_predictions.csv",
        ["data/trashNet-dataset/cardboard/schema_fixture.jpg"],
        [0],
        [[1, 0, 0, 0, 0, 0]],
    )
    (directory / "integrity_audit.json").write_text(
        json.dumps({
            "held_out_600_used": False,
            "historical_78_used": False,
            "taco_replay": False,
            "training_executed": False,
            "screen_limit": SCREEN_LIMIT,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (directory / "warnings.txt").write_text("", encoding="utf-8")
    (directory / "status.json").write_text(
        '{"state": "not_trained", "training_executed": false}\n',
        encoding="utf-8",
    )
    missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Evidence schema is missing {missing}")
    if (directory / "best.keras").exists():
        raise RuntimeError("Schema fixture created a checkpoint")
    return sorted(path.name for path in directory.iterdir())


def assert_run_directory(run_dir):
    """Allow the one future seed-42 directory only when it does not already exist."""
    resolved = Path(run_dir).resolve()
    relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != RUN_RELATIVE:
        raise RuntimeError(f"Refusing to write outside the EXP-008 seed-42 run: {relative}")
    if resolved.exists():
        raise RuntimeError(f"Refusing to overwrite an existing run directory: {relative}")
    return resolved


def require_sha256(actual, expected, label):
    if not isinstance(actual, str) or actual != expected or len(actual) != 64:
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def require_guard_pass(decision):
    if decision.get("blocking_for_training") or decision.get("status") != "PASS":
        reason = "; ".join(decision.get("failures") or []) or decision.get("status")
        raise RuntimeError(f"Household near-duplicate guard is blocking: {reason}")
    if decision.get("n_cleared") != 4:
        raise RuntimeError("The guard did not clear exactly the four stored decisions")
    return decision


def refuse_held_out_paths(paths):
    for relative in paths:
        text = str(relative)
        if "real_test_dataset" in text or "historical_78" in text:
            raise ValueError(f"Refusing a held-out path: {text}")


def fit_class_weight(train_rows):
    from src.exp008.household import class_weight_audit

    counts = {name: 0 for name in CLASS_NAMES}
    for row in train_rows:
        label = row["corrected_label"]
        if label not in counts:
            raise ValueError(f"Training row has an unknown label: {label}")
        counts[label] += 1
    audit = class_weight_audit(counts)
    if audit["capped"] or audit["modified"] or audit["unweighted_arm"]:
        raise ValueError("Class weights were capped, modified, or paired with an unweighted arm")
    if audit["trash_weight"]["weight_repr"] != "9.81060606060606":
        raise ValueError(f"Trash weight is {audit['trash_weight']['weight_repr']}")
    return {row["index"]: row["weight"] for row in audit["weights"]}, audit


class HistoryStore:
    """Flush every completed epoch. A training run creates this before fit."""

    def __init__(self, path, exposure=None):
        self.path = Path(path)
        self.exposure = exposure_record() if exposure is None else exposure
        self.records = []
        self.write()

    def record_epoch(self, epoch_in_phase, logs):
        required = ("loss", "accuracy", "val_loss", "val_accuracy")
        if any(key not in logs for key in required):
            raise ValueError(f"Epoch logs are missing {required}")
        steps = int(self.exposure["optimizer_steps_per_epoch"])
        row = {
            "epoch_in_phase": int(epoch_in_phase),
            "global_epoch": int(epoch_in_phase),
            "loss": float(logs["loss"]),
            "accuracy": float(logs["accuracy"]),
            "val_loss": float(logs["val_loss"]),
            "val_accuracy": float(logs["val_accuracy"]),
            "optimizer_steps_this_epoch": steps,
            "optimizer_steps_cumulative": steps * int(epoch_in_phase),
            "trashnet_presentations_cumulative": (
                int(self.exposure["trashnet_presentations_per_epoch"]) * int(epoch_in_phase)
            ),
            "household_presentations_cumulative": (
                int(self.exposure["household_presentations_per_epoch"]) * int(epoch_in_phase)
            ),
            "realwaste_presentations_cumulative": 0,
            "taco_presentations_cumulative": 0,
        }
        self.records.append(row)
        self.write()
        return row

    def write(self):
        write_json(self.path, {
            "experiment": EXPERIMENT,
            "training_seed": TRAINING_SEED,
            "metric_set": "VALIDATION",
            "epochs_completed": len(self.records),
            "exposure": self.exposure,
            "epochs": self.records,
        })


def history_callback(store):
    import keras

    class _Flush(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            store.record_epoch(int(epoch) + 1, logs or {})

    return _Flush()


def build_evaluation(y_true, probabilities, val_loss, selection, class_weight):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(y_true), len(CLASS_NAMES)):
        raise ValueError(f"Probabilities have shape {probabilities.shape}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each prediction row must contain six class probabilities")
    predicted = probabilities.argmax(axis=1)
    metrics = validation_metrics(y_true, predicted)
    metrics.update({
        "comparison": "corrected_trashnet_seed42_dedup",
        "study": EXPERIMENT,
        "experiment": EXPERIMENT,
        "training_seed": TRAINING_SEED,
        "val_loss": float(val_loss),
        "val_accuracy": metrics["accuracy"],
        "held_out_600_used": False,
        "historical_78_used": False,
        "taco_replay": False,
        "realwaste_replay": False,
        "evaluated_file": "best.keras",
        "selection": selection,
        "prediction_file": "val_predictions.csv",
        "prediction_order": "val.txt",
        "class_weight": class_weight,
        "paired_comparison_ready": True,
        "table19_validation_fields": ["accuracy", "macro_f1", "per_class", "confusion_matrix"],
        "note": VALIDATION_NOTE,
    })
    if set(metrics["per_class"]) != set(CLASS_NAMES):
        raise ValueError("Evaluation is missing a class")
    if len(metrics["confusion_matrix"]) != 6 or any(len(row) != 6 for row in metrics["confusion_matrix"]):
        raise ValueError("Confusion matrix is not 6 by 6")
    supports = {name: metrics["per_class"][name]["support"] for name in CLASS_NAMES}
    if supports != dict(EXPECTED_VAL_COUNTS):
        raise ValueError(f"Validation supports are {supports}")
    return metrics


def selection_record(checkpoint_path, epoch_row):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Selected checkpoint is missing: {path}")
    return {
        "file": "best.keras",
        "sha256": sha256_file(path),
        "epoch": int(epoch_row["epoch_in_phase"]),
        "global_epoch": int(epoch_row["global_epoch"]),
        "val_accuracy": float(epoch_row["val_accuracy"]),
        "optimizer_steps_cumulative": int(epoch_row["optimizer_steps_cumulative"]),
        "rule": "highest val_accuracy; an equal val_accuracy does not replace best.keras",
    }


def integrity_audit(manifest_hashes, parent_sha256, class_weight, prediction_rows, checkpoint_sha256):
    if prediction_rows != 501:
        raise ValueError(f"Integrity audit expected 501 prediction rows, received {prediction_rows}")
    if parent_sha256 != PARENT_SHA256:
        raise ValueError("Integrity audit parent hash is not the accepted EXP-007 checkpoint")
    return {
        "held_out_600_used": False,
        "historical_78_used": False,
        "taco_replay": False,
        "realwaste_replay": False,
        "manifest_hashes": manifest_hashes,
        "parent_sha256": parent_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "class_weight": class_weight,
        "prediction_rows": prediction_rows,
        "prediction_probability_columns": 6,
        "screen_limit": SCREEN_LIMIT,
    }


def synthetic_validation_example():
    """A 501-row fixture with the approved class supports. It is not model output."""
    paths = []
    labels = []
    from src.exp008.protocol import CLASS_TO_INDEX

    for name in CLASS_NAMES:
        for index in range(EXPECTED_VAL_COUNTS[name]):
            paths.append(f"synthetic-fixture/{name}/{index}.jpg")
            labels.append(CLASS_TO_INDEX[name])
    probabilities = np.zeros((len(labels), len(CLASS_NAMES)), dtype=float)
    for row_index, label in enumerate(labels):
        probabilities[row_index, label] = 1.0
    return paths, labels, probabilities


def write_isolated_evidence_fixture(directory):
    """Write one valid evidence bundle outside the repository run tree.

    The checkpoint field hashes a non-model byte file. No training checkpoint
    is created.
    """
    directory = Path(directory)
    assert_not_a_fabricated_run(directory)
    if "real_test_dataset" in str(directory):
        raise RuntimeError("Refusing a held-out output path")
    directory.mkdir(parents=True, exist_ok=False)
    paths, labels, probabilities = synthetic_validation_example()
    hash_fixture = directory / "hash_fixture.bin"
    hash_fixture.write_bytes(b"isolated-hash-fixture")
    epoch = {
        "epoch_in_phase": 1,
        "global_epoch": 1,
        "val_accuracy": 1.0,
        "optimizer_steps_cumulative": exposure_record()["optimizer_steps_per_epoch"],
    }
    selection = selection_record(hash_fixture, epoch)
    selection["file"] = "best.keras"
    selection["fixture_hashed_file"] = "hash_fixture.bin"
    selection["training_executed"] = False
    weights, audit = fit_class_weight([
        {"corrected_label": name}
        for name, count in (
            ("cardboard", 765),
            ("glass", 1106),
            ("metal", 1226),
            ("paper", 1208),
            ("plastic", 2060),
            ("trash", 110),
        )
        for _ in range(count)
    ])
    config = {
        "study": EXPERIMENT,
        "design": DESIGN,
        "schema_fixture": True,
        "training_executed": False,
        "class_weight": {CLASS_NAMES[index]: value for index, value in weights.items()},
        "parent_sha256": PARENT_SHA256,
        "required_artifacts": list(REQUIRED_ARTIFACTS) + ["best.keras"],
    }
    write_json(directory / "config.json", config)
    write_json(directory / "environment.json", environment_record())
    store = HistoryStore(directory / "history.json")
    store.record_epoch(1, {"loss": 1.2, "accuracy": 0.6, "val_loss": 0.4, "val_accuracy": 1.0})
    write_json(directory / "selection.json", selection)
    write_predictions(directory / "val_predictions.csv", paths, labels, probabilities)
    evaluation = build_evaluation(
        labels,
        probabilities,
        val_loss=0.4,
        selection=selection,
        class_weight=config["class_weight"],
    )
    evaluation["schema_fixture"] = True
    evaluation["training_executed"] = False
    write_json(directory / "evaluation.json", evaluation)
    write_json(directory / "integrity_audit.json", integrity_audit(
        {"fixture": True},
        PARENT_SHA256,
        config["class_weight"],
        len(paths),
        selection["sha256"],
    ))
    (directory / "warnings.txt").write_text("", encoding="utf-8")
    write_status(directory / "status.json", "not_trained")
    if (directory / "best.keras").exists():
        raise RuntimeError("Isolated fixture created a checkpoint")
    if audit["trash_weight"]["weight_repr"] != "9.81060606060606":
        raise RuntimeError("Fixture class weights drifted from the approved trash weight")
    missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Evidence bundle is missing {missing}")
    return evaluation


def write_run_header(run_dir, config):
    destination = assert_run_directory(run_dir) if not Path(run_dir).exists() else Path(run_dir)
    relative = destination.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != RUN_RELATIVE:
        raise RuntimeError(f"Refusing to write a run header to {relative}")
    config = dict(config)
    config["git"] = git_provenance()
    config["training_executed"] = True
    write_json(destination / "config.json", config)
    write_json(destination / "environment.json", environment_record())
    write_status(destination / "status.json", "running")
    return config
