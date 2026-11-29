
import csv
import json
import hashlib
import importlib.metadata as metadata
from pathlib import Path
from math import comb

import numpy as np
import tensorflow as tf
from PIL import Image
from rembg import new_session, remove
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import load_model

from src.retraining.data import load_batch
from src.corrected_baselines.metrics import validation_metrics
from src.corrected_baselines.evidence import (
    write_predictions,
    environment_record,
)
from src.exp005_proposed_2026_11_26.protocol import (
    VAL_MANIFEST,
    VAL_SHA256,
    CLASS_NAMES,
    UNRESOLVED_VALIDATION,
)

ROOT = Path.cwd()

CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG = json.loads(CONFIG_PATH.read_text())

OUTPUT = ROOT / (
    "experiments/EXP-006-proposed-2026_11_26/"
    "validation_exp005_weighted_seed42"
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    assert CONFIG["training_authorized"] is False
    assert CONFIG["held_out_600_authorized"] is False
    assert CONFIG["used_for_exp007_parent_selection"] is False

    for package, key in [
        ("rembg", "rembg_version"),
        ("onnxruntime", "onnxruntime_version"),
        ("pillow", "pillow_version"),
    ]:
        assert metadata.version(package) == CONFIG[key]

    checkpoint = ROOT / CONFIG["parent_checkpoint"]
    reference = ROOT / CONFIG["reference_predictions"]
    u2net = Path.home() / ".u2net/u2net.onnx"

    assert sha256(checkpoint) == CONFIG["parent_sha256"]
    assert sha256(reference) == CONFIG["reference_predictions_sha256"]
    assert sha256(u2net) == CONFIG["u2net_sha256"]
    assert sha256(VAL_MANIFEST) == VAL_SHA256
    assert VAL_SHA256 == CONFIG["validation_manifest_sha256"]

    paths = [
        line.strip()
        for line in VAL_MANIFEST.read_text().splitlines()
        if line.strip()
    ]

    assert len(paths) == len(set(paths)) == 492

    with reference.open() as f:
        rows = list(csv.DictReader(f))

    assert [r["path"] for r in rows] == paths

    labels = []

    for i, (path, row) in enumerate(zip(paths, rows)):
        assert path.startswith("data/trashNet-dataset/")
        assert "real_test_dataset" not in path

        image = (ROOT / path).resolve()

        assert image.is_relative_to(
            (ROOT / "data/trashNet-dataset").resolve()
        )
        assert image.is_file()
        assert int(row["index"]) == i

        label = CLASS_NAMES.index(Path(path).parent.name)

        assert label == int(row["true_index"])
        assert row["true_class"] == CLASS_NAMES[label]

        labels.append(label)

    return checkpoint, paths, labels, rows

def predict_original(model, paths, labels):
    batches = []

    for start in range(0, len(paths), 32):
        images, _ = load_batch(
            paths[start:start + 32],
            labels[start:start + 32],
        )
        batches.append(model(images, training=False).numpy())

    return np.concatenate(batches)

def predict_removed(model, paths, session):
    probabilities = []
    batch = []

    for index, path in enumerate(paths, start=1):
        with Image.open(ROOT / path) as image:
            image = image.convert("RGB")

            cutout = remove(
                image,
                session=session,
                alpha_matting=False,
                post_process_mask=False,
                bgcolor=None,
            )

        assert cutout.mode == "RGBA"

        white = Image.new(
            "RGB", cutout.size, (255, 255, 255)
        )

        white.paste(
            cutout,
            mask=cutout.getchannel("A"),
        )

        resized = tf.image.resize(
            np.asarray(white),
            (224, 224),
            method="bilinear",
        )

        batch.append(preprocess_input(resized).numpy())

        if len(batch) == 32 or index == len(paths):
            probabilities.append(
                model(
                    np.stack(batch),
                    training=False,
                ).numpy()
            )
            batch = []

            print(
                f"rembg {index}/{len(paths)}",
                flush=True,
            )

    return np.concatenate(probabilities)

def metrics(labels, probabilities):
    predicted = np.argmax(probabilities, axis=1)
    result = validation_metrics(labels, predicted)

    result["loss"] = float(np.mean(
        tf.keras.losses.sparse_categorical_crossentropy(
            np.asarray(labels, dtype=np.int32),
            probabilities,
        ).numpy()
    ))

    return result

def paired(labels, original, removed):
    truth = np.asarray(labels)
    a = np.argmax(original, axis=1) == truth
    b = np.argmax(removed, axis=1) == truth

    harmed = int(np.sum(a & ~b))
    corrected = int(np.sum(~a & b))
    n = harmed + corrected

    p = min(
        1.0,
        2 * sum(
            comb(n, k)
            for k in range(min(harmed, corrected) + 1)
        ) / (2 ** n)
    ) if n else 1.0

    return {
        "n": len(labels),
        "both_correct": int(np.sum(a & b)),
        "both_wrong": int(np.sum(~a & ~b)),
        "original_correct": int(a.sum()),
        "rembg_correct": int(b.sum()),
        "corrected_by_rembg": corrected,
        "made_incorrect_by_rembg": harmed,
        "accuracy_difference_pp": float(
            100 * (b.mean() - a.mean())
        ),
        "mcnemar_exact_two_sided_p": p,
        "interpretation": "exploratory",
    }

def main():
    assert not OUTPUT.exists()

    checkpoint, paths, labels, rows = verify()

    model = load_model(checkpoint, compile=False)

    original = predict_original(model, paths, labels)

    saved = np.asarray([
        [float(r[f"prob_{name}"]) for name in CLASS_NAMES]
        for r in rows
    ])

    saved_classes = np.asarray([
        int(r["predicted_index"]) for r in rows
    ])

    assert original.shape == saved.shape == (492, 6)
    assert np.isfinite(original).all()

    predicted = np.argmax(original, axis=1)

    mismatches = int(np.sum(predicted != saved_classes))
    max_difference = float(np.max(np.abs(original - saved)))
    correct = int(np.sum(predicted == np.asarray(labels)))

    assert mismatches == 0
    assert max_difference <= CONFIG["probability_tolerance"]
    assert correct == 444

    print("REPRODUCTION_PASS", flush=True)
    print("Original correct:", correct, "/492")
    print("Class mismatches:", mismatches)
    print("Maximum probability difference:", max_difference)

    if not CONFIG["execution_authorized"]:
        print("rembg execution remains blocked.")
        return

    OUTPUT.mkdir(parents=True)

    try:
        session = new_session("u2net")

        assert sha256(
            Path.home() / ".u2net/u2net.onnx"
        ) == CONFIG["u2net_sha256"]

        removed = predict_removed(model, paths, session)

        assert removed.shape == (492, 6)
        assert np.isfinite(removed).all()

        verify()

        write_predictions(
            OUTPUT / "original_predictions.csv",
            paths, labels, original,
        )

        write_predictions(
            OUTPUT / "rembg_predictions.csv",
            paths, labels, removed,
        )

        excluded = set(UNRESOLVED_VALIDATION)
        assert len(excluded) == 5
        assert excluded.issubset(set(paths))

        keep = np.asarray([
            p not in excluded for p in paths
        ])

        assert int(keep.sum()) == 487

        y = np.asarray(labels)

        report = {
            "experiment": "EXP-006",
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "configuration": CONFIG,
            "environment": environment_record(),
            "original": metrics(labels, original),
            "rembg": metrics(labels, removed),
            "paired_comparison": paired(
                labels, original, removed
            ),
            "sensitivity_487": {
                "original": metrics(y[keep], original[keep]),
                "rembg": metrics(y[keep], removed[keep]),
                "paired_comparison": paired(
                    y[keep], original[keep], removed[keep]
                ),
            },
            "reproduction_class_mismatches": mismatches,
            "reproduction_max_probability_difference": max_difference,
            "checkpoint_sha256_after": sha256(checkpoint),
            "validation_manifest_sha256": sha256(VAL_MANIFEST),
            "training_performed": False,
            "held_out_600_accessed": False,
            "used_for_exp007_parent_selection": False,
            "limitations": [
                "Single training seed.",
                "Validation also used for checkpoint selection.",
                "McNemar is exploratory.",
                "Residual perceptual duplication risk.",
                "Comment 24 remains open until final evaluation.",
            ],
        }

        (OUTPUT / "evaluation.json").write_text(
            json.dumps(report, indent=2)
        )

        (OUTPUT / "status.json").write_text(
            json.dumps({"state": "completed"})
        )

        print(json.dumps(
            report["paired_comparison"], indent=2
        ))

        print("PASS: EXP-006 completed")

    except Exception as exc:
        (OUTPUT / "status.json").write_text(
            json.dumps({
                "state": "failed",
                "error": str(exc),
            }, indent=2)
        )
        raise

if __name__ == "__main__":
    main()
