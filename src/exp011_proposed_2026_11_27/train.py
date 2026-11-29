import json
import hashlib
import platform
import sys
import time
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


def write_learning_curves(path, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(history["val_accuracy"]) + 1))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].set_title("EXP-011 loss")
    axes[1].plot(epochs, history["accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"], label="validation")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].set_title("EXP-011 accuracy")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run():
    from .safeguards import assert_class_order, assert_training_permitted

    assert_class_order()
    assert_training_permitted()

    if MANIFEST_SHA256 == CONTAMINATED_MANIFEST_SHA256:
        raise RuntimeError("Refusing the invalid 16,578-image membership")
    if PARENT_SHA256 == CONTAMINATED_CHECKPOINT_SHA256:
        raise RuntimeError("Refusing contaminated checkpoint 655af589 as parent")
    if PARENT_SHA256 in FORBIDDEN_PARENT_SHA256:
        raise RuntimeError(
            "Refusing forbidden parent: " + FORBIDDEN_PARENT_SHA256[PARENT_SHA256]
        )
    if TRAIN_N == 16578:
        raise RuntimeError("Refusing TRAIN_N=16578")

    assert HELD_OUT_600_AUTHORIZED is False
    assert DOWNSTREAM_ACTIVATED is False
    assert MANIFEST_FROZEN is True
    assert EXECUTION_AUTHORIZED is True
    assert not RUN_DIR.exists()
    assert RUN_DIR.name != "seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27"

    authorization_path = PREFLIGHT_DIR / "authorization.json"
    if not authorization_path.is_file():
        raise RuntimeError("No 16,538 training authorization file")

    authorization = json.loads(authorization_path.read_text())
    if authorization.get("authorized") is not True:
        raise RuntimeError("16,538 training is not authorized")
    if authorization.get("manifest_frozen") is not True:
        raise RuntimeError("16,538 membership is not frozen")
    if authorization.get("held_out_600_authorized") is not False:
        raise RuntimeError("held-out 600 access is not denied in authorization")
    if authorization.get("manifest_sha256") != MANIFEST_SHA256:
        raise RuntimeError("authorization manifest SHA-256 mismatch")
    if authorization.get("parent_sha256") != PARENT_SHA256:
        raise RuntimeError("authorization parent SHA-256 mismatch")
    if authorization.get("manifest_sha256") == CONTAMINATED_MANIFEST_SHA256:
        raise RuntimeError("authorization still names the 16,578 CSV")

    preflight = json.loads((PREFLIGHT_DIR / "preflight.json").read_text())
    if preflight.get("frozen") is True and authorization.get("preflight_sha256"):
        assert sha256_file(PREFLIGHT_DIR / "preflight.json") == (
            authorization["preflight_sha256"]
        )

    paths, labels, val, val_labels, weights = verify_inventory()

    model, facts = prepare_model(compile_model=True)

    assert len(paths) == TRAIN_N
    assert len(val) == VAL_N

    RUN_DIR.mkdir(parents=True, exist_ok=False)

    status = RUN_DIR / "status.json"
    stage = "initialization"
    started_at = now()
    started_monotonic = time.time()

    try:
        save_json(status, {
            "state": "running",
            "started_at": started_at,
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
            "batch_norm_frozen": True,
            "mapping_policy": MAPPING_POLICY,
            "class_weight_formula": CLASS_WEIGHT_FORMULA,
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

        save_json(RUN_DIR / "environment.json", {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "interpreter": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
        })

        save_json(RUN_DIR / "class_weight.json", {
            "applied_to_training": True,
            "validation_weighted": False,
            "manifest_sha256": MANIFEST_SHA256,
            "weights": weights,
        })

        stage = "training"

        save_json(status, {
            "state": "running",
            "started_at": started_at,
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
        write_learning_curves(RUN_DIR / "learning_curves.png", history.history)

        stage = "training_completed"

        save_json(status, {
            "state": "running",
            "started_at": started_at,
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

        completed_at = now()
        save_json(status, {
            "state": "completed",
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": round(time.time() - started_monotonic, 3),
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
            "started_at": started_at,
            "stage": stage,
            "error": str(exc),
            "updated_at": now(),
            "duration_seconds": round(time.time() - started_monotonic, 3),
            "held_out_600_accessed": False,
        })
        raise


if __name__ == "__main__":
    run()
