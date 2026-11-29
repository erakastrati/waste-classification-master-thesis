"""Training entry point for EXP-007-corrected.

run() raises unless approve_training is exactly True. The module's command
line does not call run() and does not create a run directory.
"""

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model

from src.exp007.data import (
    assert_byte_disjoint,
    epoch_index_order,
    sha_collisions,
    steps_per_epoch,
    training_dataset,
    training_inventory,
    validation_dataset,
)
from src.exp007.evidence import (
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
from src.exp007.model import load_prepared_model, sha256_file
from src.exp007.near_duplicates import assert_no_blocking_near_duplicates
from src.exp007.protocol import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    MAX_EPOCHS,
    TRAINING_SEED,
    build_class_weight_record,
    exposure_record,
    keras_fit_class_weight,
    run_directory,
)
from src.retraining.data import load_batch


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


def _write_evaluation(run_dir, training_seed, model, paths, labels, selection, class_weight):
    probabilities = _predict_validation(model, paths, labels)
    write_predictions(run_dir / "val_predictions.csv", paths, labels, probabilities)
    val_loss, val_accuracy = model.evaluate(
        validation_dataset(paths, labels),
        steps=steps_per_epoch(len(paths)),
        verbose=0,
    )
    evaluation = build_evaluation(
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


def run(training_seed=TRAINING_SEED, approve_training=False):
    if approve_training is not True:
        raise RuntimeError(
            "EXP-007 training is not authorized. "
            "Call run(..., approve_training=True) only after a separate approval."
        )
    if int(training_seed) != TRAINING_SEED:
        raise RuntimeError("EXP-007-corrected is seed 42 only")
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    require_clean_parent("EXP-007", training_seed)
    train_paths, train_labels, val_paths, val_labels, listing, provenance = training_inventory()
    assert_byte_disjoint(train_paths, val_paths)
    realwaste_paths = [path for path in train_paths if path.startswith("data/comment10_corrected/realwaste/")]
    trashnet_paths = [path for path in train_paths if not path.startswith("data/comment10_corrected/realwaste/")]
    if sha_collisions(realwaste_paths, trashnet_paths):
        raise RuntimeError("A corrected RealWaste file is byte-identical to a TrashNet training image")
    assert_no_blocking_near_duplicates(realwaste_paths, val_paths)
    weighting = build_class_weight_record(train_labels)
    fit_class_weight = keras_fit_class_weight(weighting)
    model, description = load_prepared_model(training_seed)
    exposure = exposure_record(len(train_paths))
    run_dir = assert_output_directory(run_directory(training_seed))
    train_steps = steps_per_epoch(len(train_paths))
    val_steps = steps_per_epoch(len(val_paths))
    if train_steps != exposure["optimizer_steps_per_epoch"]:
        raise RuntimeError("Epoch step count does not match the exposure record")
    first_order = next(epoch_index_order(len(train_paths), training_seed))
    if len(first_order) != len(train_paths) or len(set(first_order)) != len(train_paths):
        raise RuntimeError("The first epoch shuffle is not a permutation")

    try:
        run_dir.mkdir(parents=True)
        with capture_warnings(run_dir / "warnings.txt"):
            write_run_header(
                run_dir,
                training_seed,
                train_paths,
                train_labels,
                val_paths,
                description["parent_sha256"],
                listing,
                provenance,
            )
            store = HistoryStore(run_dir / "history.json", exposure)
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
                "epoch": best_epoch["epoch_in_phase"],
                "global_epoch": best_epoch["global_epoch"],
                "val_accuracy": best_epoch["val_accuracy"],
                "optimizer_steps_cumulative": best_epoch["optimizer_steps_cumulative"],
                "trashnet_presentations_cumulative": best_epoch[
                    "trashnet_presentations_cumulative"
                ],
                "realwaste_presentations_cumulative": best_epoch[
                    "realwaste_presentations_cumulative"
                ],
                "taco_presentations_cumulative": 0,
                "rule": (
                    "highest val_accuracy; an equal val_accuracy does not "
                    "replace best.keras"
                ),
                "update_count_note": exposure["note"],
            }
            write_json(run_dir / "selection.json", selection)
            evaluation = _write_evaluation(
                run_dir,
                training_seed,
                selected,
                val_paths,
                val_labels,
                selection,
                dict(weighting["weights_by_class"]),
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
        "EXP-007 training is not started from this module. "
        "Use python -m src.exp007.preflight for the non-training check."
    )
