import json
import hashlib
import platform
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf
import keras

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)
from tensorflow.keras.models import load_model

from .protocol import *
from .data import (
    verify_inventory,
    training_dataset,
    validation_dataset,
    first_epoch_order,
    sha256_file,
)
from .model import prepare_model

from src.retraining.data import load_batch
from src.corrected_baselines.evidence import write_predictions
from src.corrected_baselines.metrics import validation_metrics


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run():
    if EXECUTION_AUTHORIZED is not True:
        raise RuntimeError("EXP-011 training is not authorized")

    assert HELD_OUT_600_AUTHORIZED is False
    assert DOWNSTREAM_ACTIVATED is False
    assert not RUN_DIR.exists()

    evidence_dir = PROJECT_ROOT / (
        "results/retraining_2026/audit/"
        "exp011_preflight_2026_11_27"
    )

    authorization = json.loads(
        (evidence_dir / "authorization.json").read_text()
    )

    assert authorization["authorized"] is True
    assert authorization["held_out_600_authorized"] is False
    assert authorization["manifest_sha256"] == MANIFEST_SHA256
    assert authorization["parent_sha256"] == PARENT_SHA256

    assert sha256_file(evidence_dir / "preflight.json") == (
        authorization["preflight_sha256"]
    )

    for name, digest in authorization["code_hashes"].items():
        assert sha256_file(
            PROJECT_ROOT / "src/exp011_proposed_2026_11_27" / name
        ) == digest

    preflight = json.loads(
        (evidence_dir / "preflight.json").read_text()
    )

    assert preflight["status"] == "PASS"
    assert preflight["checks_passed"] == 17

    assert authorization["shared_code_hashes"] == (
        preflight["shared_code_hashes"]
    )

    for name, digest in authorization["shared_code_hashes"].items():
        assert sha256_file(PROJECT_ROOT / name) == digest

    paths, labels, val, val_labels, weights = verify_inventory()

    model, facts = prepare_model(compile_model=True)

    assert len(paths) == TRAIN_N
    assert len(val) == VAL_N

    RUN_DIR.mkdir(parents=True, exist_ok=False)

    status = RUN_DIR / "status.json"
    stage = "initialization"

    try:
        save_json(status, {
            "state": "running",
            "started_at": now(),
            "stage": stage,
        })

        config = {
            "experiment": EXPERIMENT,
            "parent": facts,
            "training_seed": TRAINING_SEED,
            "training_images": TRAIN_N,
            "validation_images": VAL_N,
            "training_sources": SOURCE_COUNTS,
            "source_percentages": {
                k: v / TRAIN_N * 100
                for k, v in SOURCE_COUNTS.items()
            },
            "class_counts": COUNTS,
            "manifest_sha256": MANIFEST_SHA256,
            "validation_manifest_sha256": VAL_SHA256,
            "batch_size": BATCH_SIZE,
            "steps_per_epoch": TRAIN_STEPS,
            "validation_steps": VAL_STEPS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "adam_kwargs": ADAM_KWARGS,
            "loss": LOSS,
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "selection_rule": SELECTION_RULE,
            "validation_weighted": False,
            "taco_replay": True,
            "realwaste_replay": False,
            "garbage_v2_replay": True,
            "oversampling": False,
            "undersampling": False,
            "background_removal": False,
            "tta": False,
            "post_training_tta_planned": True,
            "held_out_600_accessed": False,
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "first_epoch_order_sha256": hashlib.sha256(
                ",".join(map(str, first_epoch_order(
                    TRAIN_N, TRAINING_SEED
                ))).encode()
            ).hexdigest(),
        }

        save_json(RUN_DIR / "run_config.json", config)

        save_json(RUN_DIR / "class_weight.json", {
            "applied_to_training": True,
            "validation_weighted": False,
            "manifest_sha256": MANIFEST_SHA256,
            "weights": weights,
        })

        stage = "training"

        save_json(status, {
            "state": "running",
            "stage": stage,
            "updated_at": now(),
        })

        history = model.fit(
            training_dataset(paths, labels, TRAINING_SEED),
            validation_data=validation_dataset(val, val_labels),
            epochs=MAX_EPOCHS,
            steps_per_epoch=TRAIN_STEPS,
            validation_steps=VAL_STEPS,
            callbacks=[
                ModelCheckpoint(
                    filepath=str(RUN_DIR / "best.keras"),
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
            class_weight=weights,
            verbose=2,
        )

        save_json(RUN_DIR / "history.json", history.history)

        stage = "training_completed"

        save_json(status, {
            "state": "running",
            "stage": stage,
            "updated_at": now(),
        })

        best_epoch = int(
            np.argmax(history.history["val_accuracy"])
        ) + 1

        save_json(RUN_DIR / "selection.json", {
            "selected_epoch": best_epoch,
            "epochs_completed": len(history.history["val_accuracy"]),
            "selected_val_accuracy": float(
                history.history["val_accuracy"][best_epoch - 1]
            ),
            "selection_rule": SELECTION_RULE,
            "checkpoint_sha256": sha256_file(
                RUN_DIR / "best.keras"
            ),
        })

        stage = "validation_inference"

        selected = load_model(
            RUN_DIR / "best.keras",
            compile=False
        )

        probabilities = []

        for start in range(0, VAL_N, BATCH_SIZE):
            images, batch_labels = load_batch(
                val[start:start + BATCH_SIZE],
                val_labels[start:start + BATCH_SIZE],
            )

            assert list(map(int, batch_labels)) == (
                val_labels[start:start + BATCH_SIZE]
            )

            probabilities.append(
                selected(images, training=False).numpy()
            )

        probabilities = np.concatenate(probabilities, axis=0)

        assert probabilities.shape == (VAL_N, 6)
        assert np.isfinite(probabilities).all()
        assert np.allclose(
            probabilities.sum(axis=1), 1, atol=1e-5
        )

        write_predictions(
            RUN_DIR / "val_predictions.csv",
            val,
            val_labels,
            probabilities,
        )

        stage = "reporting"

        predicted = probabilities.argmax(axis=1)
        metrics = validation_metrics(val_labels, predicted)

        for metric in ("precision", "recall"):
            metrics["macro_" + metric] = sum(
                r[metric] for r in metrics["per_class"].values()
            ) / 6

        metrics.update({
            "experiment": EXPERIMENT,
            "selected_epoch": best_epoch,
            "selected_checkpoint": "best.keras",
            "single_seed": True,
            "checkpoint_selection_set": "same 492 validation images",
            "independent_test_set": False,
            "held_out_600_accessed": False,
            "limitations": [
                "Single training seed.",
                "Validation set also used for checkpoint selection.",
                "Residual perceptual duplication risk.",
                "1212 strong training-pair candidates remain.",
                "Ten unclear TACO crops remain included.",
                "Same-object independence is not established.",
            ],
        })

        assert sha256_file(
            PROJECT_ROOT / PARENT_RELATIVE
        ) == PARENT_SHA256

        assert sha256_file(MANIFEST) == MANIFEST_SHA256
        assert sha256_file(VAL_MANIFEST) == VAL_SHA256

        save_json(RUN_DIR / "evaluation.json", metrics)

        save_json(status, {
            "state": "completed",
            "completed_at": now(),
            "training_completed": True,
            "evaluation_completed": True,
            "held_out_600_accessed": False,
            "downstream_activated": False,
        })

        print("PASS: EXP-011 completed")
        print("Selected epoch:", best_epoch)
        print("Validation accuracy:", metrics["accuracy"])
        print("Macro F1:", metrics["macro_f1"])

    except BaseException as exc:
        save_json(status, {
            "state": "failed",
            "stage": stage,
            "error": str(exc),
            "updated_at": now(),
        })
        raise


if __name__ == "__main__":
    run()
