"""EXP-010: fixed three-member ensemble with and without TTA."""

import csv
import json
import hashlib
import platform
import sys

import numpy as np
import tensorflow as tf
import keras

from src.exp010_proposed_2026_11_27.protocol import *

from src.exp009_proposed_2026_11_27.infer import (
    verify_inputs,
    validate_probabilities,
    require_hash,
    metrics,
    compare,
    save_json,
    now,
    sha,
)

from src.exp009_proposed_2026_11_27.views import prepared_views

from src.retraining.data import load_batch


def read_json(path):
    return json.loads(path.read_text())


def read_predictions(path, paths, labels):

    with path.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == VALIDATION_N
    assert [r["path"] for r in rows] == paths
    assert [int(r["index"]) for r in rows] == list(range(VALIDATION_N))

    assert np.array_equal(
        [int(r["true_index"]) for r in rows],
        labels
    )

    for r in rows:
        assert r["true_class"] == CLASS_NAMES[int(r["true_index"])]
        assert r["predicted_class"] == CLASS_NAMES[int(r["predicted_index"])]

    probs = validate_probabilities(
        [
            [float(r["prob_" + c]) for c in CLASS_NAMES]
            for r in rows
        ],
        (VALIDATION_N, 6)
    )

    assert np.array_equal(
        probs.argmax(axis=1),
        [int(r["predicted_index"]) for r in rows]
    )

    return probs


def verify_members():

    paths, labels, baseline = verify_inputs()

    tables = {}

    for exp, member in MEMBERS.items():

        d = member_directory(exp)

        require_hash(
            d / "best.keras",
            member["checkpoint_sha256"]
        )

        require_hash(
            d / "val_predictions.csv",
            member["predictions_sha256"]
        )

        probs = read_predictions(
            d / "val_predictions.csv",
            paths,
            labels
        )

        assert int(
            (probs.argmax(axis=1) == labels).sum()
        ) == member["correct"]

        if exp != "EXP-005":

            status = read_json(d / "status.json")
            selection = read_json(d / "selection.json")
            config = read_json(d / "run_config.json")

            assert status["state"] == "completed"
            assert status["training_completed"] is True
            assert status["evaluation_completed"] is True
            assert status["held_out_600_accessed"] is False

            assert selection["checkpoint_sha256"] == member["checkpoint_sha256"]

            assert config["training_seed"] == TRAINING_SEED
            assert config["validation_images"] == VALIDATION_N
            assert config["validation_manifest_sha256"] == VAL_SHA256

            parent = (
                "EXP-005" if exp == "EXP-007"
                else "EXP-007"
            )

            assert config["parent"]["parent_sha256"] == (
                MEMBERS[parent]["checkpoint_sha256"]
            )

        tables[exp] = probs

        print("PASS:", exp, "checkpoint and predictions")

    require_hash(
        EXP009_DIR / "view_probabilities.npy",
        EXP009_VIEW_SHA256
    )

    require_hash(
        EXP009_DIR / "tta_predictions.csv",
        EXP009_PREDICTIONS_SHA256
    )

    config = read_json(EXP009_DIR / "config.json")
    status = read_json(EXP009_DIR / "status.json")

    assert status["state"] == "completed"
    assert status["inference_completed"] is True
    assert status["training_performed"] is False
    assert status["held_out_600_accessed"] is False

    assert config["views"] == list(VIEW_NAMES)
    assert config["crop_ratios"] == CROP_RATIOS
    assert config["resize"] == RESIZE
    assert config["aggregation"] == AGGREGATION
    assert config["checkpoint_sha256"] == MEMBERS["EXP-008"]["checkpoint_sha256"]
    assert config["baseline_predictions_sha256"] == MEMBERS["EXP-008"]["predictions_sha256"]
    assert config["validation_manifest_sha256"] == VAL_SHA256
    assert config["training_mode"] is False
    assert config["inference_class_weight"] is None

    for relative, digest in config["code_hashes"].items():
        require_hash(PROJECT_ROOT / relative, digest)

    cached = validate_probabilities(
        np.load(
            EXP009_DIR / "view_probabilities.npy",
            allow_pickle=False
        ),
        (VALIDATION_N, 5, 6)
    )

    reference_tta = read_predictions(
        EXP009_DIR / "tta_predictions.csv",
        paths,
        labels
    )

    assert np.allclose(
        cached.mean(axis=1),
        reference_tta,
        atol=1e-8,
        rtol=0
    )

    assert np.max(
        np.abs(cached[:, 0, :] - baseline)
    ) <= PROBABILITY_TOLERANCE

    assert np.array_equal(
        cached[:, 0, :].argmax(axis=1),
        baseline.argmax(axis=1)
    )

    assert int(
        (reference_tta.argmax(axis=1) == labels).sum()
    ) == 435

    print("PASS: EXP-009 cached views verified")

    return paths, np.asarray(labels), tables, cached, reference_tta


def load_member(exp):

    assert tf.__version__ == "2.16.2"
    assert keras.__version__ == "3.10.0"

    d = member_directory(exp)

    require_hash(
        d / "best.keras",
        MEMBERS[exp]["checkpoint_sha256"]
    )

    model = keras.models.load_model(
        d / "best.keras",
        compile=False
    )

    assert tuple(model.input_shape[1:]) == (224, 224, 3)
    assert model.output_shape[-1] == 6

    base = model.get_layer("efficientnetb0")

    bn = [
        layer for layer in base.layers
        if isinstance(layer, keras.layers.BatchNormalization)
    ]

    assert len(bn) == 49
    assert not any(layer.trainable for layer in bn)
    assert base.trainable is False

    return model


def infer_member(exp, paths, labels, baseline):

    model = load_member(exp)

    original = []

    for start in range(0, VALIDATION_N, 32):

        stop = min(start + 32, VALIDATION_N)

        images, batch_labels = load_batch(
            [str(PROJECT_ROOT / p) for p in paths[start:stop]],
            labels[start:stop]
        )

        assert np.array_equal(
            batch_labels,
            labels[start:stop]
        )

        original.append(
            np.asarray(model(images, training=False))
        )

    original = validate_probabilities(
        np.concatenate(original, axis=0),
        (VALIDATION_N, 6)
    )

    difference = float(
        np.max(np.abs(original - baseline))
    )

    assert difference <= PROBABILITY_TOLERANCE

    assert np.array_equal(
        original.argmax(axis=1),
        baseline.argmax(axis=1)
    )

    print("PASS:", exp, "original baseline reproduced")

    result = []
    max_view_difference = 0.0

    for i, relative in enumerate(paths):

        image = tf.image.decode_image(
            tf.io.read_file(str(PROJECT_ROOT / relative)),
            channels=3,
            expand_animations=False
        )

        views = prepared_views(image)

        batch = tf.stack([
            tf.keras.applications.efficientnet.preprocess_input(
                tf.cast(view, tf.float32)
            )
            for view in views
        ])

        probs = validate_probabilities(
            np.asarray(model(batch, training=False)),
            (5, 6)
        )

        delta = float(
            np.max(np.abs(probs[0] - original[i]))
        )

        assert delta <= PROBABILITY_TOLERANCE
        assert probs[0].argmax() == original[i].argmax()

        max_view_difference = max(max_view_difference, delta)

        result.append(probs)

        if (i + 1) % 50 == 0 or i + 1 == VALIDATION_N:
            print(f"{exp} TTA: {i + 1}/{VALIDATION_N}")

    result = validate_probabilities(
        np.asarray(result, dtype=np.float64),
        (VALIDATION_N, 5, 6)
    )

    del model
    keras.backend.clear_session()

    return result, {
        "baseline_max_abs_difference": difference,
        "original_view_max_abs_difference": max_view_difference,
        "class_mismatches": 0,
        "validation_images": VALIDATION_N,
        "status": "PASS"
    }


def aggregate(stack):

    stack = validate_probabilities(
        stack,
        (3, VALIDATION_N, 5, 6)
    )

    per_model = stack.mean(axis=2)

    ensemble_tta = per_model.mean(axis=0)

    direct = stack.mean(axis=(0, 2))

    assert np.allclose(
        ensemble_tta,
        direct,
        atol=1e-12,
        rtol=0
    )

    return validate_probabilities(
        ensemble_tta,
        (VALIDATION_N, 6)
    )


def write_predictions(path, paths, labels, probs):

    predicted = probs.argmax(axis=1)

    fields = [
        "index", "path", "true_index",
        "predicted_index", "true_class",
        "predicted_class"
    ] + ["prob_" + c for c in CLASS_NAMES]

    with path.open("x", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for i, relative in enumerate(paths):

            row = {
                "index": i,
                "path": relative,
                "true_index": int(labels[i]),
                "predicted_index": int(predicted[i]),
                "true_class": CLASS_NAMES[int(labels[i])],
                "predicted_class": CLASS_NAMES[int(predicted[i])]
            }

            row.update({
                "prob_" + c: f"{probs[i, j]:.8f}"
                for j, c in enumerate(CLASS_NAMES)
            })

            writer.writerow(row)


def code_hashes():

    package = PROJECT_ROOT / "src/exp010_proposed_2026_11_27"

    files = list(package.glob("*.py"))

    previous = read_json(EXP009_DIR / "config.json")

    files.extend(
        PROJECT_ROOT / p
        for p in previous["code_hashes"]
    )

    return {
        str(p.relative_to(PROJECT_ROOT)): sha(p)
        for p in sorted(set(files))
    }


def run():

    assert INFERENCE_EXECUTION_AUTHORIZED is True
    assert TRAINING_AUTHORIZED is False
    assert HELD_OUT_600_AUTHORIZED is False
    assert DOWNSTREAM_ACTIVATED is False

    authorization = read_json(
        AUDIT_DIR / "authorization.json"
    )

    assert authorization["authorized"] is True
    assert authorization["experiment"] == EXPERIMENT
    assert authorization["training_authorized"] is False
    assert authorization["held_out_600_authorized"] is False
    assert authorization["code_hashes"] == code_hashes()

    require_hash(
        AUDIT_DIR / "preflight.json",
        authorization["preflight_sha256"]
    )

    paths, labels, tables, cached, reference_tta = verify_members()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    save_json(OUTPUT_DIR / "status.json", {
        "state": "running",
        "started_at": now()
    })

    try:

        save_json(OUTPUT_DIR / "config.json", {
            "experiment": EXPERIMENT,
            "members": MEMBERS,
            "member_order": list(MEMBER_ORDER),
            "model_weights": list(MODEL_WEIGHTS),
            "view_weights": list(VIEW_WEIGHTS),
            "views": list(VIEW_NAMES),
            "crop_ratios": CROP_RATIOS,
            "resize": RESIZE,
            "aggregation": AGGREGATION,
            "primary_variant": PRIMARY_VARIANT,
            "secondary_variant": SECONDARY_VARIANT,
            "primary_reference": PRIMARY_REFERENCE,
            "validation_manifest_sha256": VAL_SHA256,
            "validation_images": VALIDATION_N,
            "training_seed": TRAINING_SEED,
            "inference_class_weight": None,
            "training_mode": False,
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "code_hashes": code_hashes(),
            "limitations": list(LIMITATIONS),
            "held_out_600_accessed": False
        })

        member_views = {}
        agreements = {}

        for exp in ("EXP-005", "EXP-007"):

            values, agreement = infer_member(
                exp, paths, labels, tables[exp]
            )

            member_views[exp] = values
            agreements[exp] = agreement

            np.save(
                OUTPUT_DIR / f"{exp}_view_probabilities.npy",
                values,
                allow_pickle=False
            )

            save_json(
                OUTPUT_DIR / f"{exp}_baseline_agreement.json",
                agreement
            )

        member_views["EXP-008"] = cached

        stack = np.stack([
            member_views[exp]
            for exp in MEMBER_ORDER
        ])

        ensemble_tta = aggregate(stack)

        ensemble_original = validate_probabilities(
            np.stack([
                tables[exp] for exp in MEMBER_ORDER
            ]).mean(axis=0),
            (VALIDATION_N, 6)
        )

        np.save(
            OUTPUT_DIR / "ensemble_member_views.npy",
            stack,
            allow_pickle=False
        )

        write_predictions(
            OUTPUT_DIR / "ensemble_tta_predictions.csv",
            paths, labels, ensemble_tta
        )

        write_predictions(
            OUTPUT_DIR / "ensemble_original_predictions.csv",
            paths, labels, ensemble_original
        )

        mask = np.array([
            p not in UNRESOLVED_VALIDATION
            for p in paths
        ])

        assert int(mask.sum()) == SENSITIVITY_N

        arms = {
            "EXP-008": tables["EXP-008"],
            "EXP-009": reference_tta,
            "ensemble_original": ensemble_original,
            "ensemble_tta": ensemble_tta
        }

        evaluations = {}

        for name, probs in arms.items():

            evaluations[name] = {
                "primary_492": metrics(
                    labels,
                    probs.argmax(axis=1)
                ),
                "sensitivity_487": metrics(
                    labels[mask],
                    probs[mask].argmax(axis=1)
                )
            }

        comparisons = {}

        pairs = [
            ("EXP-009", "ensemble_tta"),
            ("EXP-008", "ensemble_original"),
            ("ensemble_original", "ensemble_tta")
        ]

        for left, right in pairs:

            a = arms[left].argmax(axis=1)
            b = arms[right].argmax(axis=1)

            comparisons[f"{left}_vs_{right}"] = {
                "primary_492": compare(labels, a, b),
                "sensitivity_487": compare(
                    labels[mask],
                    a[mask],
                    b[mask]
                ),
                "exploratory": True,
                "multiple_testing_adjusted": False
            }

        evaluation = {
            "experiment": EXPERIMENT,
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "primary_variant": PRIMARY_VARIANT,
            "results": evaluations,
            "limitations": list(LIMITATIONS),
            "training_performed": False,
            "held_out_600_accessed": False
        }

        save_json(
            OUTPUT_DIR / "evaluation.json",
            evaluation
        )

        save_json(
            OUTPUT_DIR / "paired_comparison.json",
            comparisons
        )

        verify_members()

        assert authorization["code_hashes"] == code_hashes()

        save_json(OUTPUT_DIR / "integrity_audit.json", {
            "status": "PASS",
            "members": MEMBERS,
            "baseline_agreements": agreements,
            "exp009_cache_sha256": EXP009_VIEW_SHA256,
            "exp009_cache_reused": True,
            "new_tta_view_predictions": 4920,
            "new_original_view_predictions": 984,
            "artifact_hashes": {
                p.name: sha(p)
                for p in sorted(OUTPUT_DIR.iterdir())
                if p.is_file() and p.name != "status.json"
            },
            "training_performed": False,
            "checkpoint_written": False,
            "held_out_600_accessed": False
        })

        save_json(OUTPUT_DIR / "status.json", {
            "state": "completed",
            "completed_at": now(),
            "inference_completed": True,
            "training_performed": False,
            "held_out_600_accessed": False,
            "downstream_activated": False
        })

        print("\nPASS: EXP-010 completed")

        for name in ("ensemble_original", "ensemble_tta"):
            print(name, evaluations[name]["primary_492"])

        print("Comparisons:", comparisons)

    except Exception as exc:

        save_json(OUTPUT_DIR / "status.json", {
            "state": "failed",
            "failed_at": now(),
            "error": repr(exc)
        })

        raise


if __name__ == "__main__":
    run()
