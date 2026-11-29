"""Corrected EXP-009: inference-only five-view TTA."""

import csv
import json
import hashlib
import platform
from datetime import datetime, timezone
from collections import Counter

import numpy as np

from .protocol import *
from .views import prepared_views, center_crop_box


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def require_hash(path, expected):
    assert sha(path) == expected, str(path)


def validate_probabilities(values, shape):
    values = np.asarray(values, dtype=np.float64)

    assert values.shape == shape
    assert np.isfinite(values).all()
    assert (values >= 0).all()
    assert (values <= 1).all()

    assert np.allclose(
        values.sum(axis=-1),
        1.0,
        rtol=0,
        atol=PROBABILITY_SUM_TOLERANCE
    )

    return values


def verify_inputs():
    require_hash(CHECKPOINT, CHECKPOINT_SHA256)
    require_hash(
        BASELINE_PREDICTIONS,
        BASELINE_PREDICTIONS_SHA256
    )
    require_hash(
        PARENT_TRAIN_MANIFEST,
        PARENT_TRAIN_MANIFEST_SHA256
    )
    require_hash(TRAIN_MANIFEST, TRAIN_SHA256)
    require_hash(VAL_MANIFEST, VAL_SHA256)

    status = read_json(PARENT_DIR / "status.json")
    selection = read_json(PARENT_DIR / "selection.json")
    config = read_json(PARENT_DIR / "run_config.json")

    assert status["state"] == "completed"
    assert status["training_completed"] is True
    assert status["evaluation_completed"] is True
    assert status["held_out_600_accessed"] is False

    assert selection["selected_epoch"] == 1
    assert selection["checkpoint_sha256"] == CHECKPOINT_SHA256

    assert config["experiment"] == "EXP-008"
    assert config["training_seed"] == 42
    assert config["training_images"] == 11325
    assert config["validation_images"] == 492
    assert config["manifest_sha256"] == PARENT_TRAIN_MANIFEST_SHA256
    assert config["validation_manifest_sha256"] == VAL_SHA256

    assert config["tta"] is False
    assert config["background_removal"] is False

    paths = [
        p.strip()
        for p in VAL_MANIFEST.read_text().splitlines()
        if p.strip()
    ]

    assert len(paths) == len(set(paths)) == 492

    audit_inventory = PROJECT_ROOT / (
        "results/retraining_2026/audit/"
        "leakage_audit_comment10_candidates_2026_11_26/"
        "inventory.csv"
    )

    require_hash(
        audit_inventory,
        "837cf8511e4052516fad1b513baa852171"
        "82e9aa12676e98188398a89f98a837"
    )

    with audit_inventory.open() as f:
        inventory = {
            r["path"]: r
            for r in csv.DictReader(f)
            if r["dataset"] == "trashnet_val"
        }

    root = (
        PROJECT_ROOT / "data/trashNet-dataset"
    ).resolve()

    for relative in paths:
        assert relative.startswith("data/trashNet-dataset/")
        assert not any(m in relative for m in HELD_OUT_MARKERS)

        path = (PROJECT_ROOT / relative).resolve()

        assert path.is_relative_to(root)
        assert path.is_file()
        assert relative in inventory

        require_hash(
            path,
            inventory[relative]["file_sha256"]
        )

        assert inventory[relative]["class_name"] == path.parent.name

    labels = np.array([
        CLASS_TO_INDEX[p.split("/")[-2]]
        for p in paths
    ])

    assert dict(Counter(
        CLASS_NAMES[i] for i in labels
    )) == EXPECTED_VAL_COUNTS

    with BASELINE_PREDICTIONS.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 492
    assert [r["path"] for r in rows] == paths
    assert [int(r["index"]) for r in rows] == list(range(492))

    assert np.array_equal(
        labels,
        [int(r["true_index"]) for r in rows]
    )

    saved = validate_probabilities(
        [
            [float(r["prob_" + c]) for c in CLASS_NAMES]
            for r in rows
        ],
        (492, 6)
    )

    predicted = saved.argmax(axis=1)

    assert np.array_equal(
        predicted,
        [int(r["predicted_index"]) for r in rows]
    )

    assert int((predicted == labels).sum()) == BASELINE_CORRECT

    assert len(UNRESOLVED_VALIDATION) == 5
    assert set(UNRESOLVED_VALIDATION).issubset(paths)

    return paths, labels, saved


def metrics(y, predicted):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    p, r, f, s = precision_recall_fscore_support(
        y, predicted,
        labels=range(6),
        zero_division=0
    )

    return {
        "n_validation": len(y),
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_precision": float(precision_score(
            y, predicted, labels=range(6),
            average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y, predicted, labels=range(6),
            average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y, predicted, labels=range(6),
            average="macro", zero_division=0
        )),
        "correct_predictions": int((y == predicted).sum()),
        "class_names": list(CLASS_NAMES),
        "confusion_matrix": confusion_matrix(
            y, predicted, labels=range(6)
        ).tolist(),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i])
            }
            for i, c in enumerate(CLASS_NAMES)
        }
    }


def compare(y, original, tta):
    from scipy.stats import binomtest

    a = original == y
    b = tta == y

    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())

    discordant = only_a + only_b

    pvalue = (
        float(binomtest(
            only_a, discordant, 0.5,
            alternative="two-sided"
        ).pvalue)
        if discordant else 1.0
    )

    ma = metrics(y, original)
    mb = metrics(y, tta)

    return {
        "n": len(y),
        "EXP-008": ma,
        "EXP-009": mb,
        "accuracy_difference_pp": (
            mb["accuracy"] - ma["accuracy"]
        ) * 100,
        "macro_f1_difference_pp": (
            mb["macro_f1"] - ma["macro_f1"]
        ) * 100,
        "mcnemar": {
            "both_correct": int((a & b).sum()),
            "baseline_only_correct": only_a,
            "tta_only_correct": only_b,
            "both_wrong": int((~a & ~b).sum()),
            "discordant_pairs": discordant,
            "exact_two_sided_pvalue": pvalue,
            "alpha": 0.05,
            "significant_unadjusted": pvalue < 0.05
        }
    }


def write_predictions(path, paths, labels, probabilities):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "index", "path",
            "true_index", "predicted_index",
            "true_class", "predicted_class",
            *["prob_" + c for c in CLASS_NAMES]
        ])

        for i, (relative, label, probs) in enumerate(
            zip(paths, labels, probabilities)
        ):
            predicted = int(probs.argmax())

            writer.writerow([
                i, relative, int(label), predicted,
                CLASS_NAMES[label],
                CLASS_NAMES[predicted],
                *[f"{v:.8f}" for v in probs]
            ])


def code_hashes():
    package = PROJECT_ROOT / (
        "src/exp009_proposed_2026_11_27"
    )

    files = list(package.glob("*.py"))

    files += [
        PROJECT_ROOT / "src/retraining/data.py",
        PROJECT_ROOT / "src/retraining/protocol.py",
        PROJECT_ROOT / (
            "src/exp005_proposed_2026_11_26/protocol.py"
        ),
        PROJECT_ROOT / (
            "src/retraining/frozen_split_2026_11_21.py"
        )
    ]

    return {
        str(p.relative_to(PROJECT_ROOT)): sha(p)
        for p in sorted(files)
    }


def load_parent():
    import tensorflow as tf
    import keras

    assert tf.__version__ == "2.16.2"
    assert keras.__version__ == "3.10.0"

    model = keras.models.load_model(
        CHECKPOINT, compile=False
    )

    assert tuple(model.input_shape[1:]) == (224, 224, 3)
    assert model.output_shape[-1] == 6

    base = model.get_layer("efficientnetb0")

    bn = [
        layer for layer in base.layers
        if isinstance(
            layer, keras.layers.BatchNormalization
        )
    ]

    assert len(bn) == 49
    assert not base.trainable
    assert not any(layer.trainable for layer in bn)

    return model


def run():
    assert INFERENCE_EXECUTION_AUTHORIZED is True
    assert HELD_OUT_600_AUTHORIZED is False
    assert DOWNSTREAM_ACTIVATED is False
    assert not OUTPUT_DIR.exists()

    authorization = read_json(
        AUDIT_DIR / "authorization.json"
    )

    assert authorization["authorized"] is True
    assert authorization["experiment"] == EXPERIMENT
    assert authorization["held_out_600_authorized"] is False
    assert authorization["code_hashes"] == code_hashes()

    require_hash(
        AUDIT_DIR / "preflight.json",
        authorization["preflight_sha256"]
    )

    import tensorflow as tf
    import keras
    from tensorflow.keras.applications.efficientnet import (
        preprocess_input
    )
    from src.retraining.data import load_batch

    paths, labels, saved = verify_inputs()
    model = load_parent()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    save_json(OUTPUT_DIR / "status.json", {
        "state": "running",
        "started_at": now()
    })

    try:
        save_json(OUTPUT_DIR / "config.json", {
            "experiment": EXPERIMENT,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "baseline_predictions_sha256": (
                BASELINE_PREDICTIONS_SHA256
            ),
            "validation_manifest_sha256": VAL_SHA256,
            "views": list(VIEW_NAMES),
            "crop_ratios": CROP_RATIOS,
            "resize": RESIZE,
            "aggregation": AGGREGATION,
            "inference_class_weight": None,
            "training_mode": False,
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "code_hashes": code_hashes(),
            "held_out_600_accessed": False
        })

        original_batches = []

        for start in range(0, 492, BATCH_SIZE):
            images, targets = load_batch(
                paths[start:start + BATCH_SIZE],
                labels[start:start + BATCH_SIZE]
            )

            assert np.array_equal(
                targets,
                labels[start:start + BATCH_SIZE]
            )

            original_batches.append(
                model(images, training=False).numpy()
            )

        original = validate_probabilities(
            np.concatenate(original_batches),
            (492, 6)
        )

        difference = float(
            np.max(np.abs(original - saved))
        )

        assert difference <= PROBABILITY_TOLERANCE
        assert np.array_equal(
            original.argmax(axis=1),
            saved.argmax(axis=1)
        )

        save_json(
            OUTPUT_DIR / "original_view_agreement.json",
            {
                "status": "PASS",
                "rows": 492,
                "correct": BASELINE_CORRECT,
                "class_mismatches": 0,
                "max_abs_probability_difference": difference,
                "tolerance": PROBABILITY_TOLERANCE,
                "baseline_replaced": False
            }
        )

        print("PASS: Original-view baseline reproduced")

        all_views = []
        max_view_difference = 0.0

        for i, relative in enumerate(paths):
            decoded = tf.image.decode_image(
                tf.io.read_file(str(PROJECT_ROOT / relative)),
                channels=3,
                expand_animations=False
            )

            batch = tf.stack([
                preprocess_input(view)
                for view in prepared_views(decoded)
            ])

            probs = validate_probabilities(
                model(batch, training=False).numpy(),
                (5, 6)
            )

            delta = float(
                np.max(np.abs(probs[0] - original[i]))
            )

            assert delta <= PROBABILITY_TOLERANCE
            assert probs[0].argmax() == original[i].argmax()

            max_view_difference = max(
                max_view_difference, delta
            )

            all_views.append(probs)

            if (i + 1) % 50 == 0 or i == 491:
                print(f"TTA: {i + 1}/492", flush=True)

        all_views = validate_probabilities(
            np.stack(all_views),
            (492, 5, 6)
        )

        tta = validate_probabilities(
            all_views.mean(axis=1),
            (492, 6)
        )

        np.save(
            OUTPUT_DIR / "view_probabilities.npy",
            all_views
        )

        write_predictions(
            OUTPUT_DIR / "tta_predictions.csv",
            paths, labels, tta
        )

        baseline_pred = saved.argmax(axis=1)
        tta_pred = tta.argmax(axis=1)

        mask = np.array([
            p not in UNRESOLVED_VALIDATION
            for p in paths
        ])

        assert mask.sum() == 487

        primary = compare(
            labels, baseline_pred, tta_pred
        )

        sensitivity = compare(
            labels[mask],
            baseline_pred[mask],
            tta_pred[mask]
        )

        evaluation = metrics(labels, tta_pred)

        evaluation.update({
            "experiment": EXPERIMENT,
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "training_performed": False,
            "held_out_600_accessed": False,
            "single_parent_seed": 42,
            "max_original_view_difference": (
                max_view_difference
            ),
            "limitations": [
                "Parent selected using the same validation set.",
                "Single parent training seed.",
                "Residual perceptual duplication risk.",
                "Not evidence of real-world generalization."
            ]
        })

        save_json(
            OUTPUT_DIR / "evaluation.json",
            evaluation
        )

        save_json(
            OUTPUT_DIR / "paired_comparison.json",
            {
                "primary_492": primary,
                "sensitivity_487": sensitivity,
                "sensitivity_exclusions": sorted(
                    UNRESOLVED_VALIDATION
                ),
                "exploratory": True,
                "multiple_comparison_adjustment": None,
                "model_selection_performed": False,
                "held_out_600_accessed": False
            }
        )

        verify_inputs()

        assert not (OUTPUT_DIR / "best.keras").exists()

        save_json(
            OUTPUT_DIR / "integrity_audit.json",
            {
                "status": "PASS",
                "parent_sha256": sha(CHECKPOINT),
                "baseline_sha256": sha(BASELINE_PREDICTIONS),
                "tta_predictions_sha256": sha(
                    OUTPUT_DIR / "tta_predictions.csv"
                ),
                "view_probabilities_sha256": sha(
                    OUTPUT_DIR / "view_probabilities.npy"
                ),
                "training_performed": False,
                "checkpoint_written": False,
                "held_out_600_accessed": False
            }
        )

        save_json(OUTPUT_DIR / "status.json", {
            "state": "completed",
            "completed_at": now(),
            "inference_completed": True,
            "training_performed": False,
            "held_out_600_accessed": False,
            "downstream_activated": False
        })

        print("\nPASS: EXP-009 completed")
        print("Accuracy:", evaluation["accuracy"])
        print("Macro F1:", evaluation["macro_f1"])
        print("McNemar:", primary["mcnemar"])
        print("Sensitivity:", sensitivity["mcnemar"])

    except Exception as exc:
        save_json(OUTPUT_DIR / "status.json", {
            "state": "failed",
            "failed_at": now(),
            "error": repr(exc)
        })
        raise


if __name__ == "__main__":
    run()
