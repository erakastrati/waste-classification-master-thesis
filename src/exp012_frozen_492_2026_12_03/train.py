"""Train one frozen-split EXP-012 configuration in a fresh process.

The historical 2,022/505 runner is not modified. Learned weights are not
loaded from any other configuration or from EXP-001 through EXP-011.
"""

import argparse
import json
import sys
import time
import traceback

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from src.exp012_comment15.data import class_index, make_dataset
from src.exp012_comment15.safety import (
    CHECKPOINT_KWARGS,
    EARLY_STOPPING_KWARGS,
    EXPECTED_HEAD_TRAINABLE_PARAMS,
    FULL_EPOCHS,
    SELECTION_RULE,
    SHUFFLE_BUFFER_SIZE,
    TRAINING_SEED,
    first_strict_maximum,
)
from src.exp012_frozen_492_2026_12_03.guards import (
    assert_study_output,
    classification_metrics,
    metrics_from_csv,
    pinned_hash_errors,
    probability_text,
    resolve_termination,
    run_directory,
    sha256_file,
    write_json,
    write_prediction_csv,
)
from src.exp012_frozen_492_2026_12_03.protocol import (
    ACCEPTED_LIMITATIONS,
    CHECKPOINT,
    CLASS_NAMES,
    CONFIGS,
    EARLY_STOPPING,
    FULL_RUNS_ROOT,
    HELD_OUT_MARKER,
    LOSS,
    METRICS,
    PREFLIGHT_REPORT,
    STUDY_ID,
)
from src.models.efficientnet_model import build_efficientnet_model
from src.retraining.frozen_split_2026_11_21 import (
    FREEZE_RECORD_SHA256,
    FROZEN_TRAIN_SHA256,
    FROZEN_VAL_SHA256,
    read_frozen_split,
)
from src.seed_study.environment import environment_record


def pin_cpu():
    if tf.config.list_physical_devices("GPU"):
        tf.config.set_visible_devices([], "GPU")
    visible = [device.device_type for device in tf.config.list_logical_devices()]
    if not visible or any(device != "CPU" for device in visible):
        raise RuntimeError(f"Refusing to train on visible devices {visible}")


def parameter_count(weights):
    count = 0
    for weight in weights:
        size = 1
        for dim in weight.shape:
            size *= int(dim)
        count += size
    return count


def assert_frozen_feature_extractor(model, base_model):
    if base_model.trainable or any(layer.trainable for layer in base_model.layers):
        raise RuntimeError("Backbone is trainable. Refusing to fine-tune.")
    if parameter_count(base_model.trainable_weights) != 0:
        raise RuntimeError("Backbone has trainable weights. Refusing to fine-tune.")
    head_params = parameter_count(model.trainable_weights)
    if head_params != EXPECTED_HEAD_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Trainable head has {head_params} parameters, "
            f"expected {EXPECTED_HEAD_TRAINABLE_PARAMS}"
        )
    if tuple(model.inputs[0].shape) != (None, 224, 224, 3):
        raise RuntimeError(f"Unexpected input shape: {tuple(model.inputs[0].shape)}")
    layer_types = {type(layer).__name__ for layer in model.layers}
    if any(name.startswith("Random") for name in layer_types):
        raise RuntimeError(f"Augmentation layers are present: {sorted(layer_types)}")
    return head_params


def plain_float(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    return float(value)


class EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_seconds = []
        self._started = None
        self._train_started = time.perf_counter()

    def on_epoch_begin(self, epoch, logs=None):
        self._started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_seconds.append(time.perf_counter() - self._started)

    def on_train_end(self, logs=None):
        self.total_seconds = time.perf_counter() - self._train_started


def require_go_report():
    if not PREFLIGHT_REPORT.is_file():
        raise RuntimeError("Preflight report is missing. Refusing to train.")
    report = json.loads(PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    if report.get("decision") != "GO" or report.get("study_id") != STUDY_ID:
        raise RuntimeError("Preflight decision is not GO for this study. Refusing to train.")
    if report.get("replaces_historical_exp012") or report.get("authorizes_retraining_exp001_through_exp011"):
        raise RuntimeError("Preflight report exceeds the isolated-study authorization.")
    if report.get("held_out_600_opened") or report.get("split_regenerated"):
        raise RuntimeError("Preflight report records a forbidden action.")
    errors = pinned_hash_errors()
    if errors:
        raise RuntimeError("Pinned historical evidence changed: " + "; ".join(errors))
    return report, sha256_file(PREFLIGHT_REPORT)


def load_split():
    train_paths, val_paths = read_frozen_split()
    if any(HELD_OUT_MARKER in path for path in train_paths + val_paths):
        raise RuntimeError("Held-out path entered the frozen split.")
    if len(train_paths) != 2016 or len(val_paths) != 492 or set(train_paths) & set(val_paths):
        raise RuntimeError("Frozen split failed the count or overlap check.")
    return train_paths, val_paths


def config_by_id(config_id):
    matches = [item for item in CONFIGS if item["id"] == config_id]
    if len(matches) != 1:
        raise RuntimeError(f"Unknown configuration {config_id}")
    if EARLY_STOPPING_KWARGS != EARLY_STOPPING or CHECKPOINT_KWARGS != CHECKPOINT:
        raise RuntimeError("Callback settings no longer match the historical study.")
    if FULL_EPOCHS != 15 or TRAINING_SEED != 42:
        raise RuntimeError("Historical epoch budget or training seed changed.")
    return matches[0]


def predict_ordered(model, paths, batch_size):
    dataset = make_dataset(paths, training=False, batch_size=batch_size, training_seed=None)
    labels = []
    probabilities = []
    for images, batch_labels in dataset:
        batch_probabilities = model(images, training=False).numpy()
        probabilities.extend(batch_probabilities.tolist())
        labels.extend(int(value) for value in batch_labels.numpy().tolist())
    expected = [class_index(path) for path in paths]
    if labels != expected or len(probabilities) != len(paths):
        raise RuntimeError(
            f"Validation order mismatch: collected={len(labels)} expected={len(expected)}"
        )
    predicted = [max(range(len(row)), key=lambda index: (row[index], -index)) for row in probabilities]
    return labels, predicted, probabilities


def prediction_rows(paths, y_true, y_pred, probabilities):
    rows = []
    for path, true_index, predicted_index, probability in zip(paths, y_true, y_pred, probabilities):
        row = {
            "path": path,
            "true_index": true_index,
            "true_label": CLASS_NAMES[true_index],
            "predicted_index": predicted_index,
            "predicted_label": CLASS_NAMES[predicted_index],
        }
        for name, value in zip(CLASS_NAMES, probability):
            row["p_" + name] = probability_text(value)
        rows.append(row)
    return rows


def run_config(config_id):
    started = time.perf_counter()
    report, report_hash = require_go_report()
    pin_cpu()
    config = config_by_id(config_id)
    train_paths, val_paths = load_split()
    tf.keras.utils.set_random_seed(TRAINING_SEED)
    build_started = time.perf_counter()
    model, base_model = build_efficientnet_model()
    head_params = assert_frozen_feature_extractor(model, base_model)
    build_seconds = time.perf_counter() - build_started
    train_ds = make_dataset(
        train_paths,
        training=True,
        batch_size=config["batch_size"],
        training_seed=TRAINING_SEED,
    )
    val_ds = make_dataset(
        val_paths,
        training=False,
        batch_size=config["batch_size"],
        training_seed=None,
    )
    run_dir = run_directory(config["id"])
    if run_dir.exists():
        raise RuntimeError(f"Refusing to overwrite {run_dir}")
    FULL_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    checkpoint_path = assert_study_output(run_dir / "best.keras")
    try:
        write_json(
            run_dir / "config.json",
            {
                "study_id": STUDY_ID,
                "separate_versioned_study": True,
                "replaces_historical_exp012": False,
                "authorizes_retraining_exp001_through_exp011": False,
                "initialized_independently": True,
                "loaded_checkpoint": None,
                "configuration_id": config["id"],
                "architecture": "EfficientNetB0",
                "weights": "imagenet",
                "backbone_frozen": True,
                "fine_tuning": False,
                "augmentation": False,
                "class_weight": None,
                "preprocessing": "tensorflow.keras.applications.efficientnet.preprocess_input",
                "input_shape": [224, 224, 3],
                "trainable_head_params": head_params,
                "optimizer": "Adam",
                "learning_rate": config["learning_rate"],
                "loss": LOSS,
                "metrics": METRICS,
                "batch_size": config["batch_size"],
                "epochs": FULL_EPOCHS,
                "training_seed": TRAINING_SEED,
                "split_seed": report["split_seed"],
                "training_seed_reset_before_model_build": True,
                "classification_head": "freshly initialized after the training seed reset",
                "shuffle_buffer_size": SHUFFLE_BUFFER_SIZE,
                "validation_shuffle": False,
                "drop_remainder": False,
                "early_stopping": EARLY_STOPPING_KWARGS,
                "checkpoint": CHECKPOINT_KWARGS,
                "selection_rule": SELECTION_RULE,
                "n_train": len(train_paths),
                "n_validation": len(val_paths),
                "train_validation_overlap": 0,
                "train_manifest_sha256": FROZEN_TRAIN_SHA256,
                "validation_manifest_sha256": FROZEN_VAL_SHA256,
                "freeze_record_sha256": FREEZE_RECORD_SHA256,
                "preflight_report_sha256": report_hash,
                "accepted_limitations": list(ACCEPTED_LIMITATIONS),
                "environment": environment_record(),
            },
        )
        timer = EpochTimer()
        early_stop = EarlyStopping(**EARLY_STOPPING_KWARGS)
        checkpoint = ModelCheckpoint(filepath=str(checkpoint_path), **CHECKPOINT_KWARGS)
        model.compile(
            optimizer=Adam(learning_rate=config["learning_rate"]),
            loss=LOSS,
            metrics=METRICS,
        )
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=FULL_EPOCHS,
            callbacks=[timer, checkpoint, early_stop],
        )
        history_map = history.history
        required = ("accuracy", "loss", "val_accuracy", "val_loss")
        missing = [key for key in required if key not in history_map]
        if missing or len(timer.epoch_seconds) != len(history_map["loss"]):
            raise RuntimeError(f"Incomplete epoch history. Missing={missing}")
        val_accuracy = [plain_float(value) for value in history_map["val_accuracy"]]
        best_epoch, history_best = first_strict_maximum(val_accuracy)
        completed_epochs = len(val_accuracy)
        reason, final_epoch_flag = resolve_termination(
            completed_epochs,
            int(early_stop.stopped_epoch),
            FULL_EPOCHS,
        )
        early_best_epoch = int(early_stop.best_epoch) + 1
        checkpoint_best = plain_float(checkpoint.best)
        loaded = tf.keras.models.load_model(checkpoint_path)
        y_true, y_pred, probabilities = predict_ordered(loaded, val_paths, config["batch_size"])
        measured = classification_metrics(y_true, y_pred)
        reconstructed = measured["correct"] / measured["total"]
        selection_agrees = (
            measured["total"] == len(val_paths)
            and early_best_epoch == best_epoch
            and abs(checkpoint_best - history_best) <= 1e-6
            and abs(reconstructed - history_best) <= 1e-5
        )
        if not selection_agrees:
            raise RuntimeError(
                "Checkpoint selection and reported validation accuracy disagree: "
                f"history_epoch={best_epoch}, early_stopping_epoch={early_best_epoch}, "
                f"history={history_best}, checkpoint={checkpoint_best}, "
                f"recount={measured['correct']}/{measured['total']}"
            )
        rows = prediction_rows(val_paths, y_true, y_pred, probabilities)
        predictions_path = write_prediction_csv(run_dir / "val_predictions.csv", rows)
        reloaded, reloaded_rows = metrics_from_csv(predictions_path)
        if reloaded["correct"] != measured["correct"] or reloaded["confusion_matrix"] != measured["confusion_matrix"]:
            raise RuntimeError("Reloaded predictions do not reproduce the saved metrics")
        if len(reloaded_rows) != len(val_paths):
            raise RuntimeError("Prediction file does not contain every validation image")
        checkpoint_hash = sha256_file(checkpoint_path)
        if sha256_file(checkpoint_path) != checkpoint_hash:
            raise RuntimeError("Checkpoint hash changed while it was being recorded")
        epochs = []
        for index, duration in enumerate(timer.epoch_seconds):
            epochs.append(
                {
                    "epoch": index + 1,
                    "accuracy": plain_float(history_map["accuracy"][index]),
                    "loss": plain_float(history_map["loss"][index]),
                    "val_accuracy": val_accuracy[index],
                    "val_loss": plain_float(history_map["val_loss"][index]),
                    "duration_seconds": round(duration, 3),
                }
            )
        measured["confusion_matrix_rows_are_true_class"] = True
        measured["best_epoch"] = best_epoch
        measured["checkpoint_sha256"] = checkpoint_hash
        measured["predictions_match_metrics"] = True
        write_json(run_dir / "metrics.json", measured)
        write_json(
            run_dir / "history.json",
            {
                "configuration_id": config["id"],
                "learning_rate": config["learning_rate"],
                "batch_size": config["batch_size"],
                "training_seed": TRAINING_SEED,
                "n_train": len(train_paths),
                "n_validation": len(val_paths),
                "epochs": epochs,
                "fit_seconds": round(timer.total_seconds, 3),
                "model_build_seconds": round(build_seconds, 3),
                "total_seconds": round(time.perf_counter() - started, 3),
                "best_epoch": best_epoch,
                "best_val_accuracy": history_best,
                "completed_epochs": completed_epochs,
                "termination_reason": reason,
                "early_stopping_flag_on_final_epoch": final_epoch_flag,
                "early_stopping_stopped_epoch_attribute": int(early_stop.stopped_epoch),
                "early_stopping_best_epoch": early_best_epoch,
                "checkpoint_best_val_accuracy": checkpoint_best,
                "validation_correct": measured["correct"],
                "validation_total": measured["total"],
                "validation_accuracy_from_checkpoint": reconstructed,
                "macro_f1": measured["macro_f1"],
                "selection_agrees": True,
                "checkpoint_sha256": checkpoint_hash,
            },
        )
        trailing_errors = pinned_hash_errors()
        if trailing_errors:
            raise RuntimeError("Historical evidence changed during the run: " + "; ".join(trailing_errors))
        write_json(
            run_dir / "COMPLETE.json",
            {
                "status": "complete",
                "study_id": STUDY_ID,
                "configuration_id": config["id"],
                "completed_epochs": completed_epochs,
                "best_epoch": best_epoch,
                "termination_reason": reason,
                "early_stopping_flag_on_final_epoch": final_epoch_flag,
                "validation_correct": measured["correct"],
                "validation_total": measured["total"],
                "accuracy": reconstructed,
                "macro_f1": measured["macro_f1"],
                "checkpoint_sha256": checkpoint_hash,
                "fit_seconds": round(timer.total_seconds, 3),
                "total_seconds": round(time.perf_counter() - started, 3),
                "predictions_match_metrics": True,
            },
        )
    except Exception:
        write_json(
            run_dir / "error.json",
            {"configuration_id": config["id"], "traceback": traceback.format_exc()},
        )
        raise
    print(
        f"FROZEN_RUN_COMPLETE config={config['id']} best_epoch={best_epoch} "
        f"correct={measured['correct']}/{measured['total']} reason={reason}"
    )
    return measured


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Train one isolated frozen-split EXP-012 configuration.")
    parser.add_argument("--config", required=True, choices=[item["id"] for item in CONFIGS])
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    run_config(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
