"""Gated EXP-005 entry point. Both arms refuse while the manifest is unfrozen."""

import argparse

from src.exp005_proposed_2026_11_26.protocol import (
    ARMS,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EXECUTION_AUTHORIZED,
    LEARNING_RATE,
    LOSS,
    MANIFESTS_FROZEN,
    MAX_EPOCHS,
    METRICS,
    PROJECT_ROOT,
    SELECTION_RULE,
    TRAINING_SEED,
    run_directory,
)


def run(arm):
    if arm not in ARMS:
        raise ValueError(f"Arm must be one of {ARMS}")
    destination = run_directory(arm)
    relative = destination.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if not relative.startswith("experiments/EXP-005-proposed-2026_11_26/"):
        raise RuntimeError(f"Refusing to write outside the proposed run root: {relative}")
    if EXECUTION_AUTHORIZED is not True or MANIFESTS_FROZEN is not True:
        raise RuntimeError(
            "EXP-005 training is not authorized. "
            f"{arm} would write {relative} only after the manifest is frozen."
        )
    if destination.exists():
        raise RuntimeError(f"Run directory already exists: {relative}")

    import numpy as np
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam

    from src.exp005_proposed_2026_11_26.comparison import class_weight_values
    from src.exp005_proposed_2026_11_26.data import (
        training_dataset,
        validation_dataset,
        verify_prepared_manifest,
    )
    from src.exp005_proposed_2026_11_26.model import describe_parent
    from src.corrected_baselines.evidence import write_predictions
    from src.corrected_baselines.metrics import validation_metrics

    summary = verify_prepared_manifest()
    if summary["frozen"] is not True:
        raise RuntimeError("Training requires a frozen manifest summary")
    from src.exp005_proposed_2026_11_26.data import load_training_inventory

    paths, labels, val_paths, val_labels = load_training_inventory()
    parent = describe_parent()
    import keras

    keras.utils.set_random_seed(TRAINING_SEED)
    from tensorflow.keras.models import load_model

    model = load_model(PROJECT_ROOT / parent["path"], compile=False)
    base = next(layer for layer in model.layers if layer.name == "efficientnetb0")
    base.trainable = False
    for layer in base.layers:
        layer.trainable = False
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE, beta_1=0.9, beta_2=0.999, epsilon=1e-7, amsgrad=False),
        loss=LOSS,
        metrics=list(METRICS),
    )
    fit_class_weight = None
    weight_record = None
    if arm == "weighted":
        weight_record = class_weight_values()
        if weight_record["manifest_sha256"] != summary["manifest_sha256"]:
            raise RuntimeError("Class weights were calculated from a different manifest")
        fit_class_weight = {row["index"]: row["weight"] for row in weight_record["weights"]}
    destination.mkdir(parents=True)
    import json

    (destination / "class_weight.json").write_text(
        json.dumps({"arm": arm, "record": weight_record}, indent=2) + "\n",
        encoding="utf-8",
    )
    history = model.fit(
        training_dataset(paths, labels, TRAINING_SEED),
        validation_data=validation_dataset(val_paths, val_labels),
        epochs=MAX_EPOCHS,
        steps_per_epoch=(len(paths) + BATCH_SIZE - 1) // BATCH_SIZE,
        validation_steps=(len(val_paths) + BATCH_SIZE - 1) // BATCH_SIZE,
        callbacks=[
            ModelCheckpoint(
                filepath=str(destination / "best.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_accuracy",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
        ],
        class_weight=fit_class_weight,
        verbose=2,
    )
    (destination / "history.json").write_text(
        json.dumps(history.history, indent=2) + "\n", encoding="utf-8"
    )
    from src.retraining.data import load_batch

    selected = load_model(destination / "best.keras", compile=False)
    probabilities = []
    for start in range(0, len(val_paths), BATCH_SIZE):
        images, batch_labels = load_batch(
            val_paths[start:start + BATCH_SIZE],
            val_labels[start:start + BATCH_SIZE],
        )
        if [int(label) for label in batch_labels] != list(val_labels[start:start + BATCH_SIZE]):
            raise RuntimeError("Validation predictions left manifest order")
        probabilities.append(selected(images, training=False).numpy())
    probabilities = np.concatenate(probabilities, axis=0)
    write_predictions(destination / "val_predictions.csv", val_paths, val_labels, probabilities)
    predicted = probabilities.argmax(axis=1)
    metrics = validation_metrics(val_labels, predicted)
    metrics["macro_precision"] = sum(row["precision"] for row in metrics["per_class"].values()) / len(metrics["per_class"])
    metrics["macro_recall"] = sum(row["recall"] for row in metrics["per_class"].values()) / len(metrics["per_class"])
    metrics["trash"] = metrics["per_class"]["trash"]
    metrics["selected_checkpoint"] = "best.keras"
    metrics["selection_rule"] = SELECTION_RULE
    metrics["single_seed"] = True
    metrics["checkpoint_selection_set"] = "the same 492 validation images"
    (destination / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Blocked EXP-005 training entry point")
    parser.add_argument("--arm", required=True, choices=ARMS)
    args = parser.parse_args(argv)
    try:
        run(args.arm)
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
