"""Training entry point for EXP-008 Design A.

run() raises unless training execution has been separately enabled and
approve_training is exactly True. This module's command line does not call
run() and does not create a run directory.
"""

from pathlib import Path

from src.exp008.protocol import (
    TRAINING_SEED,
    training_execution_permitted,
)


def run(training_seed=TRAINING_SEED, approve_training=False):
    if not training_execution_permitted(approve_training):
        raise RuntimeError(
            "EXP-008 training is not authorized. "
            "Execution requires TRAINING_EXECUTION_AUTHORIZED and approve_training=True."
        )
    if int(training_seed) != TRAINING_SEED:
        raise RuntimeError("EXP-008-corrected is seed 42 only")
    return _execute(TRAINING_SEED)


def _execute(training_seed):
    """Authorized training path. The historical EXP-007 parent is refused."""
    from src.retraining.frozen_split_2026_11_21 import require_clean_parent

    require_clean_parent("EXP-008", training_seed)
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.models import load_model

    from src.exp008.data import (
        assert_validation_file_hashes_disjoint,
        load_approved_lists,
    )
    from src.corrected_baselines.evidence import capture_warnings
    from src.exp008.evidence import (
        HistoryStore,
        assert_run_directory,
        build_evaluation,
        configuration_record,
        fit_class_weight,
        history_callback,
        integrity_audit,
        refuse_held_out_paths,
        require_guard_pass,
        selection_record,
        write_json,
        write_predictions,
        write_run_header,
        write_status,
    )
    from src.exp008.model import load_prepared_model
    from src.exp008.near_duplicates import training_guard
    from src.exp008.protocol import (
        CLASS_TO_INDEX,
        EARLY_STOPPING_PATIENCE,
        MAX_EPOCHS,
        exposure_record,
        run_directory,
    )
    from src.retraining.data import load_batch, steps_per_epoch, training_dataset, validation_dataset

    lists = load_approved_lists()
    train_paths = [row["path"] for row in lists["train"]]
    train_labels = [CLASS_TO_INDEX[row["corrected_label"]] for row in lists["train"]]
    val_paths = list(lists["validation_paths"])
    val_labels = [CLASS_TO_INDEX[Path(path).parent.name] for path in val_paths]
    refuse_held_out_paths(train_paths + val_paths)
    assert_validation_file_hashes_disjoint(lists["train"], val_paths)
    fit_weights, weighting = fit_class_weight(lists["train"])
    guard = training_guard(lists["keep_paths"], val_paths)
    require_guard_pass(guard)
    from src.exp005.model import initialize_run_seed

    initialize_run_seed(training_seed)
    model, description = load_prepared_model()
    if description["fit_called"] or description["parent_sha256"] is None:
        raise RuntimeError("Parent preparation did not leave fit uncalled")
    if abs(float(description["learning_rate"]) - 1e-5) > 1e-12:
        raise RuntimeError(f"Fresh Adam learning rate is {description['learning_rate']}")
    exposure = exposure_record()
    run_dir = assert_run_directory(run_directory(training_seed))
    train_steps = steps_per_epoch(len(train_paths))
    val_steps = steps_per_epoch(len(val_paths))
    if train_steps != exposure["optimizer_steps_per_epoch"]:
        raise RuntimeError("Epoch step count does not match the exposure record")

    try:
        run_dir.mkdir(parents=True)
        config = configuration_record(lists, description["parent_sha256"], description)
        config["training_authorized"] = True
        config["near_duplicate_guard"] = {
            "status": guard["status"],
            "n_cleared": guard["n_cleared"],
            "decisions_sha256": guard.get("decisions_sha256"),
            "measurements_sha256": guard.get("measurements_sha256"),
        }
        with capture_warnings(run_dir / "warnings.txt"):
            write_run_header(run_dir, config)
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
                class_weight=fit_weights,
                verbose=2,
            )
            if not store.records:
                raise RuntimeError("Training finished without a completed epoch")
            selected_model = load_model(run_dir / "best.keras")
            best_accuracy = max(row["val_accuracy"] for row in store.records)
            best_epoch = min(
                (row for row in store.records if row["val_accuracy"] == best_accuracy),
                key=lambda row: row["epoch_in_phase"],
            )
            selection = selection_record(run_dir / "best.keras", best_epoch)
            write_json(run_dir / "selection.json", selection)
            probabilities = _predict_validation(selected_model, val_paths, val_labels)
            write_predictions(run_dir / "val_predictions.csv", val_paths, val_labels, probabilities)
            val_loss, val_accuracy = selected_model.evaluate(
                validation_dataset(val_paths, val_labels),
                steps=val_steps,
                verbose=0,
            )
            evaluation = build_evaluation(
                val_labels,
                probabilities,
                val_loss,
                selection,
                {row["class"]: row["weight"] for row in weighting["weights"]},
            )
            if abs(evaluation["accuracy"] - float(val_accuracy)) > 1e-6:
                raise RuntimeError(
                    f"Prediction accuracy {evaluation['accuracy']} disagrees with "
                    f"evaluate() accuracy {val_accuracy}"
                )
            evaluation["training_executed"] = True
            write_json(run_dir / "evaluation.json", evaluation)
            write_json(run_dir / "integrity_audit.json", integrity_audit(
                lists["hashes"],
                description["parent_sha256"],
                evaluation["class_weight"],
                len(val_paths),
                selection["sha256"],
            ))
            write_status(run_dir / "status.json", "completed")
            return evaluation
    except KeyboardInterrupt as exc:
        if run_dir.exists():
            write_status(run_dir / "status.json", "interrupted", exception=exc)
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


def _predict_validation(model, paths, labels):
    import numpy as np

    from src.exp008.protocol import BATCH_SIZE
    from src.retraining.data import load_batch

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


if __name__ == "__main__":
    raise SystemExit(
        "EXP-008 training is not started from this module. "
        "Training execution is not authorized."
    )
