"""Evidence records for a future EXP-005 run.

These writers match the EXP-001 through EXP-004 files and add the arm,
parent checksum, and epoch exposure. They do not start training.
"""

import json
from pathlib import Path

import numpy as np

from src.corrected_baselines.evidence import (
    capture_warnings,
    environment_record,
    git_provenance,
    sha256_file,
    write_json,
    write_predictions,
    write_status,
)
from src.corrected_baselines.metrics import validation_metrics
from src.exp005.protocol import (
    ADAM_KWARGS,
    ARM_EXPERIMENT,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_VAL_COUNTS,
    HEAD_TRAINABLE_PARAMETERS,
    IMAGE_SIZE,
    LEARNING_RATE,
    LOSS,
    MAX_EPOCHS,
    PARENT_EXPERIMENT,
    PROJECT_ROOT,
    TACO_EXPECTED_COUNTS,
    TACO_PATH_LIST_SHA256,
    TRAIN_MANIFEST,
    TRAIN_TXT_SHA256,
    REPRODUCIBILITY,
    UNEQUAL_UPDATE_NOTE,
    VAL_MANIFEST,
    VAL_TXT_SHA256,
    VALIDATION_NOTE,
    WEIGHTED_ARM,
    build_class_weight_record,
    exposure_record,
    parent_checkpoint,
    uses_corrected_taco,
)
from src.retraining.data import class_counts


def assert_output_directory(run_dir):
    resolved = Path(run_dir).resolve()
    relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    allowed = (
        relative.startswith("experiments/EXP-005-corrected/runs/seed_")
        or relative.startswith("experiments/EXP-005-control/runs/seed_")
        or relative.startswith("experiments/EXP-005-weighted/runs/seed_")
    )
    if relative.startswith("experiments/EXP-005/runs/"):
        raise RuntimeError(
            "Refusing to write the historical EXP-005 TACO run: " + relative
        )
    if not allowed:
        raise RuntimeError(f"Refusing to write outside an EXP-005 run: {relative}")
    protected = (
        "data/",
        "results/",
        "src/",
        "experiments/EXP-001/",
        "experiments/EXP-002/",
        "experiments/EXP-003/",
        "experiments/EXP-004/",
    )
    for prefix in protected:
        if relative.startswith(prefix):
            raise RuntimeError(f"Refusing to write into protected path {relative}")
    if resolved.exists():
        raise RuntimeError(f"Run directory already exists: {relative}")
    return resolved


def configuration(
    arm,
    training_seed,
    train_paths,
    val_paths,
    parent_digest,
    taco_listing,
    train_labels=None,
):
    experiment = ARM_EXPERIMENT[arm]
    n_images = len(train_paths)
    exposure = exposure_record(arm, n_images)
    from src.retraining.frozen_split_2026_11_21 import (
        CONTAMINATED_PARENTS,
        FROZEN_EXPECTED_VAL_COUNTS,
        assert_active_manifest_files,
    )

    train_hash, val_hash = assert_active_manifest_files()
    if parent_digest in CONTAMINATED_PARENTS.values():
        raise RuntimeError(
            "Refusing a historical parent selected on the 501-image validation split"
        )
    if class_counts(val_paths) != FROZEN_EXPECTED_VAL_COUNTS:
        raise RuntimeError("Validation membership does not match the frozen 492-image split")
    weighting = None
    class_weight = None
    if arm == WEIGHTED_ARM:
        if train_labels is None:
            raise RuntimeError("The weighted arm needs the training labels")
        weighting = build_class_weight_record(train_labels)
        class_weight = dict(weighting["weights_by_class"])
    config = {
        "comparison": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
        "study": "EXP-005",
        "experiment": experiment,
        "arm": arm,
        "training_seed": int(training_seed),
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "loss": LOSS,
        "label_smoothing": None,
        "metrics": ["accuracy"],
        "class_weight": class_weight,
        "training_shuffle": "full index list shuffled by random.Random(training_seed) every epoch",
        "validation_order": "sorted val.txt",
        "reproducibility": dict(REPRODUCIBILITY),
        "selection_rule": (
            "highest val_accuracy within 15 epochs; "
            "an equal val_accuracy does not replace best.keras"
        ),
        "evaluated_file": "best.keras",
        "metric_set": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_used": False,
        "historical_78_used": False,
        "parent": {
            "experiment": PARENT_EXPERIMENT,
            "training_seed": int(training_seed),
            "file": parent_checkpoint(training_seed).relative_to(PROJECT_ROOT).as_posix(),
            "sha256": parent_digest,
            "loaded_with_compile": False,
        },
        "architecture": (
            "EXP-004 EfficientNetB0 checkpoint; GlobalAveragePooling2D, "
            "Dense 128 relu, Dropout 0.3, Dense 6 softmax"
        ),
        "preprocessing": (
            "decode, bilinear resize to 224, keras EfficientNet preprocess_input "
            "(no-op). The model stem rescales by 1/255 and applies ImageNet normalization."
        ),
        "augmentation": {
            "preserved_from_parent": True,
            "layers": ["random_flip", "random_rotation", "random_zoom", "random_contrast"],
            "active": "training only",
        },
        "trainable_policy": "head_only",
        "trainable_parameters": HEAD_TRAINABLE_PARAMETERS,
        "batch_normalization": (
            "After load, the complete EfficientNetB0 base is frozen, including "
            "all 49 BatchNormalization layers. The classification head stays trainable."
        ),
        "optimizer": {
            "name": "Adam",
            **ADAM_KWARGS,
            "learning_rate": LEARNING_RATE,
            "fresh": True,
            "inherited_state": False,
        },
        "max_epochs": MAX_EPOCHS,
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
        "exposure": exposure,
        "update_count_note": UNEQUAL_UPDATE_NOTE,
        "provenance": {
            "train_manifest": TRAIN_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
            "val_manifest": VAL_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
            "train_txt_sha256": train_hash,
            "val_txt_sha256": val_hash,
            "manifest_seed": 42,
            "training_seed": int(training_seed),
            "training_seed_redraws_split": False,
            "n_trashnet_train": EXPECTED_TRAIN_COUNTS and sum(EXPECTED_TRAIN_COUNTS.values()),
            "trashnet_train_class_counts": dict(EXPECTED_TRAIN_COUNTS),
            "n_validation": len(val_paths),
            "val_class_counts": class_counts(val_paths),
            "taco_directory": (
                "data/comment10_corrected/taco" if uses_corrected_taco(arm) else None
            ),
            "taco_crops": dict(TACO_EXPECTED_COUNTS) if uses_corrected_taco(arm) else None,
            "taco_path_list_sha256": taco_listing,
            "n_train": n_images,
            "validation_order": "val.txt order",
        },
    }
    if weighting is not None:
        config["class_weighting"] = weighting
    return config


def write_run_header(
    run_dir,
    arm,
    training_seed,
    train_paths,
    val_paths,
    parent_digest,
    taco_listing,
    train_labels=None,
):
    config = configuration(
        arm,
        training_seed,
        train_paths,
        val_paths,
        parent_digest,
        taco_listing,
        train_labels,
    )
    config["git"] = git_provenance()
    write_json(Path(run_dir) / "config.json", config)
    write_json(Path(run_dir) / "environment.json", environment_record())
    write_status(Path(run_dir) / "status.json", "running")
    return config


class HistoryStore:
    """Flush every completed epoch, including sample exposure and Adam steps."""

    def __init__(self, path, arm, training_seed, exposure):
        self.path = Path(path)
        self.arm = arm
        self.training_seed = int(training_seed)
        self.exposure = exposure
        self.records = []
        self.write()

    def record_epoch(self, epoch_in_phase, logs):
        steps = int(self.exposure["optimizer_steps_per_epoch"])
        trashnet = int(self.exposure["trashnet_presentations_per_epoch"])
        taco = int(self.exposure["taco_presentations_per_epoch"])
        row = {
            "epoch_in_phase": int(epoch_in_phase),
            "global_epoch": int(epoch_in_phase),
            "loss": float(logs["loss"]),
            "accuracy": float(logs["accuracy"]),
            "val_loss": float(logs["val_loss"]),
            "val_accuracy": float(logs["val_accuracy"]),
            "optimizer_steps_this_epoch": steps,
            "optimizer_steps_cumulative": steps * int(epoch_in_phase),
            "trashnet_presentations_cumulative": trashnet * int(epoch_in_phase),
            "taco_presentations_cumulative": taco * int(epoch_in_phase),
        }
        self.records.append(row)
        self.write()
        return row

    def write(self):
        write_json(self.path, {
            "experiment": ARM_EXPERIMENT[self.arm],
            "arm": self.arm,
            "training_seed": self.training_seed,
            "metric_set": "VALIDATION",
            "epochs_completed": len(self.records),
            "exposure": self.exposure,
            "update_count_note": UNEQUAL_UPDATE_NOTE,
            "epochs": self.records,
        })


def history_callback(store):
    import keras

    class _Flush(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            store.record_epoch(int(epoch) + 1, logs or {})

    return _Flush()


def build_evaluation(
    arm,
    training_seed,
    y_true,
    probabilities,
    val_loss,
    selection,
    class_weight=None,
):
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = probabilities.argmax(axis=1)
    metrics = validation_metrics(y_true, predicted)
    metrics.update({
        "comparison": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
        "study": "EXP-005",
        "experiment": ARM_EXPERIMENT[arm],
        "arm": arm,
        "training_seed": int(training_seed),
        "val_loss": float(val_loss),
        "val_accuracy": metrics["accuracy"],
        "held_out_600_used": False,
        "historical_78_used": False,
        "historical_seed_study_included": False,
        "evaluated_file": "best.keras",
        "selection_rule": (
            "highest val_accuracy within 15 epochs; "
            "an equal val_accuracy does not replace best.keras"
        ),
        "selection": selection,
        "prediction_file": "val_predictions.csv",
        "prediction_order": "val.txt",
        "class_weight": class_weight,
        "note": VALIDATION_NOTE,
    })
    return metrics


def preserve_interrupted_run(run_dir, exc):
    """Record an interrupt and leave history and checkpoints in place.

    A completed, failed, or already interrupted status is left unchanged.
    This function does not resume training and does not delete files.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    status_path = run_dir / "status.json"
    if status_path.is_file():
        try:
            current = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
        if current.get("state") in {"completed", "failed", "interrupted"}:
            return current
    write_status(status_path, "interrupted", exception=exc)
    return json.loads(status_path.read_text(encoding="utf-8"))


def write_audit(path, payload):
    destination = Path(path)
    relative = destination.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != "results/retraining_2026/audit/EXP-005_corrected_preflight.json":
        raise RuntimeError(f"Refusing to write the preflight report to {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
