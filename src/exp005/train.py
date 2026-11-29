"""Training entry point for EXP-005 and the TrashNet-only control.

run() raises unless approve_training is exactly True. The module's command
line does not call run() and does not create a run directory.
"""

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model

from src.exp005.data import (
    assert_byte_disjoint,
    steps_per_epoch,
    training_dataset,
    training_inventory,
    validation_dataset,
)
from src.exp005.protocol import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    MAX_EPOCHS,
    WEIGHTED_ARM,
    WEIGHTED_SEED,
    build_class_weight_record,
    exposure_record,
    keras_fit_class_weight,
    run_directory,
)
from src.retraining.data import load_batch
from src.exp005.evidence import (
    HistoryStore,
    assert_output_directory,
    build_evaluation,
    capture_warnings,
    history_callback,
    preserve_interrupted_run,
    write_json,
    write_predictions,
    write_run_header,
    write_status,
)
from src.exp005.model import initialize_run_seed, load_prepared_model, sha256_file


def _predict_validation(model, paths, labels):
    probabilities = []
    observed = []
    for start in range(0, len(paths), BATCH_SIZE):
        images, batch_labels = load_batch(
            paths[start:start + BATCH_SIZE],
            labels[start:start + BATCH_SIZE],
        )
        probabilities.append(model(images, training=False).numpy())
        observed.extend(int(label) for label in batch_labels)
    if observed != list(labels):
        raise RuntimeError("Validation predictions left manifest order")
    return np.concatenate(probabilities, axis=0)


def _write_evaluation(
    run_dir, arm, training_seed, model, paths, labels, selection, class_weight=None
):
    probabilities = _predict_validation(model, paths, labels)
    write_predictions(run_dir / "val_predictions.csv", paths, labels, probabilities)
    val_loss, val_accuracy = model.evaluate(
        validation_dataset(paths, labels),
        steps=steps_per_epoch(len(paths)),
        verbose=0,
    )
    evaluation = build_evaluation(
        arm,
        training_seed,
        labels,
        probabilities,
        val_loss,
        selection,
        class_weight,
    )
    if abs(evaluation["accuracy"] - float(val_accuracy)) > 1e-6:
        raise RuntimeError(
            f"Prediction accuracy {evaluation['accuracy']} disagrees with "
            f"evaluate() accuracy {val_accuracy}"
        )
    write_json(run_dir / "evaluation.json", evaluation)
    return evaluation


def run(arm, training_seed, approve_training=False):
    if approve_training is not True:
        raise RuntimeError(
            "EXP-005 training is not authorized. "
            "Call run(..., approve_training=True) only after a separate approval."
        )
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    require_clean_parent("EXP-005", training_seed)
    if arm == WEIGHTED_ARM and training_seed != WEIGHTED_SEED:
        raise RuntimeError("The class-weighted comparison is seed 42 only")
    initialize_run_seed(training_seed)
    train_paths, train_labels, val_paths, val_labels, taco_listing = training_inventory(arm)
    assert_byte_disjoint(train_paths, val_paths)
    weighting = build_class_weight_record(train_labels) if arm == WEIGHTED_ARM else None
    fit_class_weight = keras_fit_class_weight(weighting)
    if arm == WEIGHTED_ARM and fit_class_weight is None:
        raise RuntimeError("The weighted arm has no class weights")
    if arm != WEIGHTED_ARM and fit_class_weight is not None:
        raise RuntimeError("Class weights entered an unweighted arm")
    model, description = load_prepared_model(training_seed)
    exposure = exposure_record(arm, len(train_paths))
    run_dir = assert_output_directory(run_directory(arm, training_seed))
    train_steps = steps_per_epoch(len(train_paths))
    val_steps = steps_per_epoch(len(val_paths))
    if train_steps != exposure["optimizer_steps_per_epoch"]:
        raise RuntimeError("Epoch step count does not match the exposure record")

    try:
        run_dir.mkdir(parents=True)
        with capture_warnings(run_dir / "warnings.txt"):
            write_run_header(
                run_dir,
                arm,
                training_seed,
                train_paths,
                val_paths,
                description["parent_sha256"],
                taco_listing,
                train_labels,
            )
            store = HistoryStore(
                run_dir / "history.json", arm, training_seed, exposure
            )
            checkpoint = ModelCheckpoint(
                filepath=str(run_dir / "best.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1,
            )
            early_stopping = EarlyStopping(
                monitor="val_accuracy",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            )
            model.fit(
                training_dataset(train_paths, train_labels, training_seed),
                validation_data=validation_dataset(val_paths, val_labels),
                epochs=MAX_EPOCHS,
                steps_per_epoch=train_steps,
                validation_steps=val_steps,
                callbacks=[checkpoint, early_stopping, history_callback(store)],
                class_weight=fit_class_weight,
                verbose=2,
            )
            selected = load_model(run_dir / "best.keras")
            best_epoch = max(store.records, key=lambda row: row["val_accuracy"])
            selection = {
                "file": "best.keras",
                "sha256": sha256_file(run_dir / "best.keras"),
                "arm": arm,
                "epoch": best_epoch["epoch_in_phase"],
                "global_epoch": best_epoch["global_epoch"],
                "val_accuracy": best_epoch["val_accuracy"],
                "optimizer_steps_cumulative": best_epoch["optimizer_steps_cumulative"],
                "trashnet_presentations_cumulative": best_epoch[
                    "trashnet_presentations_cumulative"
                ],
                "taco_presentations_cumulative": best_epoch["taco_presentations_cumulative"],
                "rule": (
                    "highest val_accuracy; an equal val_accuracy does not "
                    "replace best.keras"
                ),
                "update_count_note": exposure["note"],
            }
            write_json(run_dir / "selection.json", selection)
            recorded_weights = None if weighting is None else dict(weighting["weights_by_class"])
            evaluation = _write_evaluation(
                run_dir,
                arm,
                training_seed,
                selected,
                val_paths,
                val_labels,
                selection,
                recorded_weights,
            )
            write_status(run_dir / "status.json", "completed")
            return evaluation
    except KeyboardInterrupt as exc:
        preserve_interrupted_run(run_dir, exc)
        raise
    except Exception as exc:
        if run_dir.exists():
            try:
                write_status(run_dir / "status.json", "failed", exception=exc)
            except Exception:
                pass
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()
        raise


if __name__ == "__main__":
    raise SystemExit(
        "EXP-005 training is not started from this module. "
        "Use python -m src.exp005.preflight for the non-training check."
    )
