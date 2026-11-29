"""Train one corrected EXP-001 or EXP-002 seed.

Full training is refused unless approve_training=True. Running this file
does not pass that flag.
"""

import inspect
import shutil

import numpy as np
from tensorflow.keras.models import load_model

from src.corrected_baselines.data import (
    PREPROCESS,
    load_batch,
    load_split,
    steps_per_epoch,
    training_dataset,
    validation_dataset,
)
from src.corrected_baselines.evidence import (
    HistoryStore,
    RunTiming,
    StrictBest,
    build_evaluation,
    capture_warnings,
    checkpoint_inventory_record,
    finalize_completed_run,
    history_callback,
    mark_run_stopped,
    selected_checkpoint_record,
    write_checkpoint_inventory,
    write_json,
    write_predictions,
    write_run_header,
)
from src.corrected_baselines.snapshot import capture_source_snapshot
from src.retraining.image_content_reference import assert_image_content_reference
from src.corrected_baselines.models import (
    build_exp001,
    build_exp002,
    compile_exp001,
    compile_exp002_phase1,
    compile_exp002_phase2,
    exp002_callback_list,
)
from src.corrected_baselines.protocol import (
    BASELINE_EXPERIMENTS,
    PHASE1_EPOCHS,
    PHASE2_EPOCHS,
    SELECTION_RULE,
    TRAINING_SEEDS,
    assert_safe_output,
    refuse_existing_run,
)


def _guard(experiment, training_seed, approve_training):
    if approve_training is not True:
        raise RuntimeError(
            "Full training is not approved. Call run(..., approve_training=True) "
            "only after this preflight has been accepted."
        )
    if experiment not in BASELINE_EXPERIMENTS:
        raise RuntimeError(f"{experiment} is not trained by this package")
    if training_seed not in TRAINING_SEEDS:
        raise RuntimeError(f"Training seed must be one of {TRAINING_SEEDS}")
    from src.retraining.frozen_split_2026_11_21 import clean_run_directory

    run_dir = assert_safe_output(clean_run_directory(experiment, training_seed))
    refuse_existing_run(run_dir)
    return run_dir


def _predict_validation(model, paths, labels, preprocess):
    probabilities = []
    observed = []
    for start in range(0, len(paths), 32):
        images, batch_labels = load_batch(
            paths[start:start + 32],
            labels[start:start + 32],
            preprocess,
        )
        probabilities.append(model(images, training=False).numpy())
        observed.extend(int(label) for label in batch_labels)
    if observed != list(labels):
        raise RuntimeError("Validation predictions left manifest order")
    return np.concatenate(probabilities, axis=0)


def _evaluation(run_dir, experiment, training_seed, model, paths, labels, selection):
    preprocess = PREPROCESS[experiment]
    probabilities = _predict_validation(model, paths, labels, preprocess)
    write_predictions(run_dir / "val_predictions.csv", paths, labels, probabilities)
    loss, accuracy = model.evaluate(
        validation_dataset(paths, labels, preprocess),
        steps=steps_per_epoch(len(paths)),
        verbose=0,
    )
    evaluation = build_evaluation(
        experiment, training_seed, labels, probabilities, loss, selection
    )
    if abs(evaluation["accuracy"] - float(accuracy)) > 1e-6:
        raise RuntimeError(
            f"Prediction accuracy {evaluation['accuracy']} disagrees with "
            f"evaluate() accuracy {accuracy}"
        )
    write_json(run_dir / "evaluation.json", evaluation)
    return evaluation


def _run_exp001(run_dir, training_seed, train_paths, train_labels, val_paths, val_labels, store, clock):
    model = build_exp001(training_seed)
    compile_exp001(model)
    preprocess = PREPROCESS["EXP-001"]
    store.start_phase(1)
    clock.start_phase(1)
    history = model.fit(
        training_dataset(train_paths, train_labels, training_seed, preprocess),
        validation_data=validation_dataset(val_paths, val_labels, preprocess),
        epochs=PHASE1_EPOCHS,
        steps_per_epoch=steps_per_epoch(len(train_paths)),
        validation_steps=steps_per_epoch(len(val_paths)),
        callbacks=[history_callback(store, 1, 0)],
        verbose=2,
    )
    clock.end_phase(1)
    if len(history.history["loss"]) != PHASE1_EPOCHS:
        raise RuntimeError("EXP-001 did not complete 10 epochs")
    model_path = run_dir / "model.keras"
    model.save(model_path)
    selection = {
        "file": "model.keras",
        "phase": 1,
        "epoch": PHASE1_EPOCHS,
        "epoch_in_phase": PHASE1_EPOCHS,
        "global_epoch": PHASE1_EPOCHS,
        "rule": SELECTION_RULE["EXP-001"],
        **selected_checkpoint_record(run_dir, model_path),
    }
    write_json(run_dir / "selection.json", selection)
    evaluated = load_model(model_path)
    return _evaluation(
        run_dir, "EXP-001", training_seed, evaluated, val_paths, val_labels, selection
    )


def _phase2_file_callback(path, global_offset):
    """Save phase 2's own best file. It never writes best.keras.

    Its tracker starts below every finite accuracy, so the first completed
    phase-2 epoch is kept even when it does not beat phase 1. An equal
    later value does not replace it. The shared global callback is separate.
    """
    import keras

    class _Saver(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.tracker = StrictBest()
            self.saved = None

        def on_epoch_end(self, epoch, logs=None):
            epoch_in_phase = int(epoch) + 1
            global_epoch = global_offset + epoch_in_phase
            value = float((logs or {})["val_accuracy"])
            if self.tracker.observe((epoch_in_phase, global_epoch), value):
                self.model.save(path)
                self.saved = {
                    "epoch_in_phase": epoch_in_phase,
                    "global_epoch": global_epoch,
                    "val_accuracy": value,
                }

    return _Saver()


def _run_exp002(run_dir, training_seed, train_paths, train_labels, val_paths, val_labels, store, clock):
    model, base = build_exp002(training_seed)
    preprocess = PREPROCESS["EXP-002"]
    callbacks = exp002_callback_list(run_dir / "best.keras")
    compile_exp002_phase1(model)
    store.start_phase(1)
    clock.start_phase(1)
    history1 = model.fit(
        training_dataset(train_paths, train_labels, training_seed, preprocess),
        validation_data=validation_dataset(val_paths, val_labels, preprocess),
        epochs=PHASE1_EPOCHS,
        steps_per_epoch=steps_per_epoch(len(train_paths)),
        validation_steps=steps_per_epoch(len(val_paths)),
        callbacks=callbacks + [history_callback(store, 1, 0)],
        verbose=2,
    )
    clock.end_phase(1)
    if not (run_dir / "best.keras").is_file():
        raise RuntimeError("EXP-002 did not write best.keras during phase 1")
    shutil.copyfile(run_dir / "best.keras", run_dir / "phase1_best.keras")
    phase1 = _first_strict_maximum(history1.history, {"val_accuracy": []})
    preserved = [
        checkpoint_inventory_record(
            run_dir, "phase1_best", "phase1_best.keras",
            phase1["phase"], phase1["epoch_in_phase"], phase1["global_epoch"],
            phase1["val_accuracy"], False,
        )
    ]
    write_checkpoint_inventory(run_dir, preserved)
    compile_exp002_phase2(model, base)
    store.start_phase(2)
    clock.start_phase(2)
    phase2_saver = _phase2_file_callback(run_dir / "phase2_best.keras", len(store.records))
    history2 = model.fit(
        training_dataset(train_paths, train_labels, training_seed, preprocess),
        validation_data=validation_dataset(val_paths, val_labels, preprocess),
        epochs=PHASE2_EPOCHS,
        steps_per_epoch=steps_per_epoch(len(train_paths)),
        validation_steps=steps_per_epoch(len(val_paths)),
        callbacks=callbacks + [phase2_saver, history_callback(store, 2, len(store.records))],
        verbose=2,
    )
    clock.end_phase(2)
    if phase2_saver.saved is None or not (run_dir / "phase2_best.keras").is_file():
        raise RuntimeError("Phase 2 completed no epoch, so phase2_best.keras was not written")
    saved = phase2_saver.saved
    preserved.append(checkpoint_inventory_record(
        run_dir, "phase2_best", "phase2_best.keras",
        2, saved["epoch_in_phase"], saved["global_epoch"], saved["val_accuracy"], False,
    ))
    best_path = run_dir / "best.keras"
    if not best_path.is_file():
        raise RuntimeError("EXP-002 did not write best.keras")
    evaluated = load_model(best_path)
    selection = _first_strict_maximum(history1.history, history2.history)
    selection["file"] = "best.keras"
    selection["rule"] = SELECTION_RULE["EXP-002"]
    selection.update(selected_checkpoint_record(run_dir, best_path))
    preserved.append(checkpoint_inventory_record(
        run_dir, "global_best", "best.keras",
        selection["phase"], selection["epoch_in_phase"], selection["global_epoch"],
        selection["val_accuracy"], True,
    ))
    selection["preserved_checkpoints"] = write_checkpoint_inventory(run_dir, preserved)
    write_json(run_dir / "selection.json", selection)
    return _evaluation(
        run_dir, "EXP-002", training_seed, evaluated, val_paths, val_labels, selection
    )


def _first_strict_maximum(phase1, phase2):
    best_value = float("-inf")
    best = None
    global_epoch = 0
    for phase, history in ((1, phase1), (2, phase2)):
        for epoch, value in enumerate(history["val_accuracy"], start=1):
            global_epoch += 1
            value = float(value)
            if value > best_value:
                best_value = value
                best = {
                    "phase": phase,
                    "epoch_in_phase": epoch,
                    "global_epoch": global_epoch,
                    "val_accuracy": value,
                }
    return best


def run(experiment, training_seed, approve_training=False):
    run_dir = _guard(experiment, training_seed, approve_training)
    assert_image_content_reference()
    train_paths, train_labels, val_paths, val_labels = load_split()
    run_dir.mkdir(parents=True)
    clock = None
    try:
        with capture_warnings(run_dir / "warnings.txt"):
            write_run_header(run_dir, experiment, training_seed, train_paths, val_paths)
            capture_source_snapshot(run_dir)
            clock = RunTiming(run_dir / "timing.json")
            store = HistoryStore(run_dir / "history.json", experiment, training_seed)
            if experiment == "EXP-001":
                evaluation = _run_exp001(
                    run_dir, training_seed, train_paths, train_labels, val_paths, val_labels, store, clock
                )
            else:
                evaluation = _run_exp002(
                    run_dir, training_seed, train_paths, train_labels, val_paths, val_labels, store, clock
                )
        clock.finish()
        finalize_completed_run(run_dir, experiment)
        return evaluation
    except BaseException as exc:
        if clock is not None:
            clock.finish()
        mark_run_stopped(run_dir, exc)
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()
        raise


def trainer_uses_shared_exp002_callbacks():
    """True when both EXP-002 fit calls receive the one callback list."""
    source = inspect.getsource(_run_exp002)
    return source.count("exp002_callback_list(") == 1 and source.count("callbacks=callbacks") == 2


if __name__ == "__main__":
    raise SystemExit(
        "Full training is not started from this module. "
        "Use python -m src.corrected_baselines.preflight for the smoke test."
    )
