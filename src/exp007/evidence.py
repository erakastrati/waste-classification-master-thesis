"""Evidence records for a future EXP-007-corrected run.

These writers do not start training and do not read the 600-image set.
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
from src.retraining.data import class_counts
from src.retraining.protocol import (
    ADAM_KWARGS,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
)
from src.exp007.protocol import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_VAL_COUNTS,
    EXPERIMENT,
    EXPOSURE_NOTE,
    HEAD_TRAINABLE_PARAMETERS,
    IMAGE_SIZE,
    LEARNING_RATE,
    LOSS,
    MAX_EPOCHS,
    PARENT_EXPERIMENT,
    PARENT_SHA256,
    PROJECT_ROOT,
    REALWASTE_EXPECTED_COUNTS,
    REALWASTE_PATH_LIST_SHA256,
    REPRODUCIBILITY,
    RUN_RELATIVE,
    TRAIN_TXT_SHA256,
    TRAINING_SEED,
    VAL_TXT_SHA256,
    VALIDATION_NOTE,
    build_class_weight_record,
    exposure_record,
    parent_checkpoint,
)


def assert_output_directory(run_dir):
    resolved = Path(run_dir).resolve()
    relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != RUN_RELATIVE:
        raise RuntimeError(f"Refusing to write outside EXP-007-corrected seed 42: {relative}")
    protected = (
        "data/",
        "results/",
        "src/",
        "experiments/EXP-001/",
        "experiments/EXP-002/",
        "experiments/EXP-003/",
        "experiments/EXP-004/",
        "experiments/EXP-005",
        "experiments/EXP-006/",
        "experiments/EXP-007/",
    )
    for prefix in protected:
        if relative.startswith(prefix):
            raise RuntimeError(f"Refusing to write into protected path {relative}")
    if resolved.exists():
        raise RuntimeError(f"Run directory already exists: {relative}")
    return resolved


def configuration(
    training_seed,
    train_paths,
    train_labels,
    val_paths,
    parent_digest,
    realwaste_listing,
    provenance,
):
    if int(training_seed) != TRAINING_SEED:
        raise RuntimeError("EXP-007-corrected is seed 42 only")
    from src.retraining.frozen_split_2026_11_21 import (
        CONTAMINATED_PARENTS,
        FROZEN_EXPECTED_VAL_COUNTS,
        assert_active_manifest_files,
    )

    if parent_digest in CONTAMINATED_PARENTS.values():
        raise RuntimeError(
            "Refusing a historical parent selected on the 501-image validation split"
        )
    train_hash, val_hash = assert_active_manifest_files()
    if class_counts(val_paths) != FROZEN_EXPECTED_VAL_COUNTS:
        raise RuntimeError("Validation membership does not match the frozen 492-image split")
    n_images = len(train_paths)
    exposure = exposure_record(n_images)
    weighting = build_class_weight_record(train_labels)
    if realwaste_listing != REALWASTE_PATH_LIST_SHA256:
        raise RuntimeError("RealWaste path-list hash does not match the audited inventory")
    return {
        "comparison": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
        "study": EXPERIMENT,
        "experiment": EXPERIMENT,
        "training_seed": TRAINING_SEED,
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "loss": LOSS,
        "label_smoothing": None,
        "metrics": ["accuracy"],
        "class_weight": dict(weighting["weights_by_class"]),
        "class_weighting": weighting,
        "sampler": None,
        "training_shuffle": "full index list shuffled by random.Random(42) every epoch",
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
        "taco_replay": False,
        "parent": {
            "experiment": PARENT_EXPERIMENT,
            "training_seed": TRAINING_SEED,
            "file": parent_checkpoint().relative_to(PROJECT_ROOT).as_posix(),
            "sha256": parent_digest,
            "loaded_with_compile": False,
        },
        "architecture": (
            "EXP-005-weighted EfficientNetB0 checkpoint; GlobalAveragePooling2D, "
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
        "update_count_note": EXPOSURE_NOTE,
        "provenance": {
            "train_manifest": TRAIN_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
            "val_manifest": VAL_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
            "train_txt_sha256": train_hash,
            "val_txt_sha256": val_hash,
            "manifest_seed": 42,
            "training_seed": TRAINING_SEED,
            "training_seed_redraws_split": False,
            "n_trashnet_train": sum(EXPECTED_TRAIN_COUNTS.values()),
            "trashnet_train_class_counts": dict(EXPECTED_TRAIN_COUNTS),
            "n_validation": len(val_paths),
            "val_class_counts": class_counts(val_paths),
            "realwaste_directory": "data/comment10_corrected/realwaste",
            "realwaste_counts": dict(REALWASTE_EXPECTED_COUNTS),
            "realwaste_path_list_sha256": realwaste_listing,
            "realwaste_provenance": provenance,
            "taco_replay": False,
            "n_train": n_images,
            "validation_order": "val.txt order",
        },
    }


def write_run_header(run_dir, training_seed, train_paths, train_labels, val_paths, parent_digest, listing, provenance):
    config = configuration(
        training_seed,
        train_paths,
        train_labels,
        val_paths,
        parent_digest,
        listing,
        provenance,
    )
    config["git"] = git_provenance()
    write_json(Path(run_dir) / "config.json", config)
    write_json(Path(run_dir) / "environment.json", environment_record())
    write_status(Path(run_dir) / "status.json", "running")
    return config


class HistoryStore:
    """Flush every completed epoch, including sample exposure and Adam steps."""

    def __init__(self, path, exposure):
        self.path = Path(path)
        self.exposure = exposure
        self.records = []
        self.write()

    def record_epoch(self, epoch_in_phase, logs):
        steps = int(self.exposure["optimizer_steps_per_epoch"])
        trashnet = int(self.exposure["trashnet_presentations_per_epoch"])
        realwaste = int(self.exposure["realwaste_presentations_per_epoch"])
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
            "realwaste_presentations_cumulative": realwaste * int(epoch_in_phase),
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
            "update_count_note": EXPOSURE_NOTE,
            "epochs": self.records,
        })


def history_callback(store):
    import keras

    class _Flush(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            store.record_epoch(int(epoch) + 1, logs or {})

    return _Flush()


def build_evaluation(training_seed, y_true, probabilities, val_loss, selection, class_weight):
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = probabilities.argmax(axis=1)
    metrics = validation_metrics(y_true, predicted)
    metrics.update({
        "comparison": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
        "study": EXPERIMENT,
        "experiment": EXPERIMENT,
        "training_seed": int(training_seed),
        "val_loss": float(val_loss),
        "val_accuracy": metrics["accuracy"],
        "held_out_600_used": False,
        "historical_78_used": False,
        "taco_replay": False,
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
    if relative != "results/retraining_2026/audit/EXP-007_corrected_preflight.json":
        raise RuntimeError(f"Refusing to write the preflight report to {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
