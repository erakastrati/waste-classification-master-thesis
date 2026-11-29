"""Paired validation comparison of background removal on EXP-004 seed 42.

The original-image predictions must match the saved EXP-004 table before any
background-removed image is scored. This module does not train, does not read
data/real_test_dataset, and does not call the historical evaluator.
"""

import importlib.metadata
import json
import traceback
import warnings
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from rembg import new_session, remove
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import load_model

from src.corrected_baselines.evidence import (
    environment_record,
    git_provenance,
    read_predictions,
    sha256_file,
    write_json,
    write_predictions,
)
from src.corrected_baselines.metrics import validation_metrics
from src.retraining.data import load_batch
from src.exp005.protocol import VAL_TXT_SHA256
from src.retraining.protocol import (
    CLASS_NAMES,
    IMAGE_SIZE,
    PROJECT_ROOT,
    VAL_MANIFEST,
)

PARENT_SHA256 = "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2"
PARENT_PATH = PROJECT_ROOT / "experiments/EXP-004/runs/seed_42/published.keras"
SAVED_PREDICTIONS = PROJECT_ROOT / "experiments/EXP-004/runs/seed_42/val_predictions.csv"
U2NET_PATH = Path.home() / ".u2net" / "u2net.onnx"
U2NET_SHA256 = "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
REMBG_VERSION = "2.0.59"
OUTPUT_DIR = PROJECT_ROOT / "experiments/EXP-006/validation_exp004_seed42"
PROBABILITY_TOLERANCE = 1e-5
HELD_OUT_MARKER = "data/real_test_dataset"


def _relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _assert_safe_paths(paths):
    for relative in paths:
        if HELD_OUT_MARKER in relative or relative.startswith("data/real_test_dataset"):
            raise RuntimeError(f"Refusing to read the held-out set: {relative}")
        if not (PROJECT_ROOT / relative).is_file():
            raise FileNotFoundError(relative)


def _predict(model, paths, labels):
    probabilities = []
    for start in range(0, len(paths), 32):
        images, _batch_labels = load_batch(
            paths[start:start + 32],
            labels[start:start + 32],
        )
        probabilities.append(model(images, training=False).numpy())
    return np.concatenate(probabilities, axis=0)


def _prepare_removed(path, session):
    """Remove the background, composite onto white, then use the training resize."""
    image = Image.open(PROJECT_ROOT / path).convert("RGB")
    cutout = remove(
        image,
        session=session,
        alpha_matting=False,
        post_process_mask=False,
        bgcolor=None,
    )
    if cutout.mode != "RGBA":
        raise RuntimeError(f"rembg returned {cutout.mode} for {path}")
    white = Image.new("RGB", cutout.size, (255, 255, 255))
    white.paste(cutout, mask=cutout.getchannel("A"))
    array = np.asarray(white)
    resized = tf.image.resize(array, IMAGE_SIZE, method="bilinear")
    resized = preprocess_input(resized)
    return resized.numpy()


def _predict_removed(model, paths, session):
    probabilities = []
    batch = []
    for index, path in enumerate(paths, start=1):
        batch.append(_prepare_removed(path, session))
        if len(batch) == 32 or index == len(paths):
            images = np.stack(batch)
            probabilities.append(model(images, training=False).numpy())
            batch = []
            print(f"rembg {index}/{len(paths)}", flush=True)
    return np.concatenate(probabilities, axis=0)


def _metrics(labels, probabilities):
    predicted = np.argmax(probabilities, axis=1)
    metrics = validation_metrics(labels, predicted)
    return metrics


def _verify_inputs():
    if importlib.metadata.version("rembg") != REMBG_VERSION:
        raise RuntimeError(f"rembg version is {importlib.metadata.version('rembg')}")
    if sha256_file(PARENT_PATH) != PARENT_SHA256:
        raise RuntimeError("EXP-004 seed 42 checkpoint hash does not match")
    if sha256_file(VAL_MANIFEST) != VAL_TXT_SHA256:
        raise RuntimeError("Validation manifest hash does not match")
    if sha256_file(U2NET_PATH) != U2NET_SHA256:
        raise RuntimeError("U2-Net checksum does not match the pinned file")
    if OUTPUT_DIR.exists():
        raise RuntimeError(f"EXP-006 output already exists: {OUTPUT_DIR}")


def _load_manifest():
    paths = [line.strip() for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(paths) != 501 or paths != sorted(paths):
        raise RuntimeError("Validation manifest is not the approved 501 sorted paths")
    _assert_safe_paths(paths)
    labels = []
    for relative in paths:
        class_name = relative.split("/")[2]
        if class_name not in CLASS_NAMES:
            raise RuntimeError(f"Unexpected class in {relative}")
        labels.append(CLASS_NAMES.index(class_name))
    return paths, labels


def _reproduction_error(paths, labels, probabilities):
    saved = read_predictions(SAVED_PREDICTIONS)
    if [row["path"] for row in saved] != list(paths):
        return "Reproduced paths are not the saved val.txt order"
    if [int(row["true_index"]) for row in saved] != list(labels):
        return "Reproduced labels do not match the saved prediction table"
    saved_predicted = np.array([int(row["predicted_index"]) for row in saved])
    saved_probabilities = np.array(
        [[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in saved],
        dtype=np.float64,
    )
    predicted = np.argmax(probabilities, axis=1)
    class_mismatches = int(np.sum(predicted != saved_predicted))
    max_abs = float(np.max(np.abs(probabilities - saved_probabilities)))
    if class_mismatches or max_abs > PROBABILITY_TOLERANCE:
        return (
            f"{class_mismatches} class mismatches and maximum probability "
            f"difference {max_abs}"
        )
    return None


def _paired(paths, labels, original, removed):
    original_pred = np.argmax(original, axis=1)
    removed_pred = np.argmax(removed, axis=1)
    truth = np.asarray(labels)
    original_correct = original_pred == truth
    removed_correct = removed_pred == truth
    corrected = np.flatnonzero(~original_correct & removed_correct)
    harmed = np.flatnonzero(original_correct & ~removed_correct)
    unchanged = np.flatnonzero(original_pred == removed_pred)
    return {
        "n": len(paths),
        "original_correct": int(original_correct.sum()),
        "rembg_correct": int(removed_correct.sum()),
        "corrected_by_rembg": int(corrected.size),
        "made_incorrect_by_rembg": int(harmed.size),
        "unchanged_predictions": int(unchanged.size),
        "changed_predictions": int(len(paths) - unchanged.size),
        "corrected_paths": [paths[index] for index in corrected],
        "harmed_paths": [paths[index] for index in harmed],
    }


def _report(original_metrics, removed_metrics, paired):
    return "\n".join([
        "# EXP-006 validation comparison",
        "",
        "Inference only, on the approved 501-image TrashNet validation manifest.",
        "The model is the corrected EXP-004 seed-42 checkpoint. No weights were updated.",
        "",
        f"Original images: accuracy {original_metrics['accuracy']:.4f}, "
        f"macro-F1 {original_metrics['macro_f1']:.4f}.",
        f"Background removed: accuracy {removed_metrics['accuracy']:.4f}, "
        f"macro-F1 {removed_metrics['macro_f1']:.4f}.",
        f"rembg corrected {paired['corrected_by_rembg']} images, made "
        f"{paired['made_incorrect_by_rembg']} incorrect, and left "
        f"{paired['unchanged_predictions']} predicted classes unchanged.",
        "",
        "These are validation results. The same 501 images selected this checkpoint.",
        "They are not an independent test and they do not score the 600-image set.",
        "U2-Net can remove part of a transparent or irregular object, and the white",
        "composite replaces the original background. The historical 78-image result",
        "is not this comparison.",
        "",
    ])


def main():
    from src.retraining.frozen_split_2026_11_21 import refuse_historical_execution

    refuse_historical_execution("EXP-006")
    _verify_inputs()
    paths, labels = _load_manifest()
    print("Loading EXP-004 seed 42", flush=True)
    model = load_model(PARENT_PATH, compile=False)
    original = _predict(model, paths, labels)
    error = _reproduction_error(paths, labels, original)
    if error:
        raise SystemExit(f"STOP reproduction failed: {error}")
    print("REPRODUCTION_PASS", flush=True)

    OUTPUT_DIR.mkdir(parents=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = new_session("u2net")
            if sha256_file(U2NET_PATH) != U2NET_SHA256:
                raise RuntimeError("U2-Net file changed while opening the session")
            removed = _predict_removed(model, paths, session)
        write_predictions(OUTPUT_DIR / "original_predictions.csv", paths, labels, original)
        write_predictions(OUTPUT_DIR / "rembg_predictions.csv", paths, labels, removed)
        original_metrics = _metrics(labels, original)
        removed_metrics = _metrics(labels, removed)
        paired = _paired(paths, labels, original, removed)
        config = {
            "study": "EXP-006",
            "experiment": "EXP-006",
            "mode": "inference_only",
            "training_performed": False,
            "training_seed": 42,
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "held_out_600_used": False,
            "historical_78_used": False,
            "historical_taco_checkpoint_used": False,
            "model": {
                "experiment": "EXP-004",
                "file": _relative(PARENT_PATH),
                "sha256": PARENT_SHA256,
                "loaded_with_compile": False,
            },
            "dataset": {
                "manifest": _relative(VAL_MANIFEST),
                "sha256": VAL_TXT_SHA256,
                "n_images": 501,
                "order": "val.txt",
            },
            "preprocessing": {
                "original": "tf decode, bilinear resize 224, EfficientNet preprocess_input no-op",
                "rembg": (
                    "PIL RGB, rembg remove defaults, alpha composited onto white, "
                    "then bilinear resize 224 and the same preprocess_input"
                ),
                "resize": "bilinear",
                "background": [255, 255, 255],
            },
            "rembg": {
                "version": REMBG_VERSION,
                "model": "u2net",
                "weights": str(U2NET_PATH),
                "sha256": U2NET_SHA256,
                "alpha_matting": False,
                "post_process_mask": False,
                "bgcolor": None,
                "settings_tuned_on_results": False,
            },
            "git": git_provenance(),
        }
        write_json(OUTPUT_DIR / "config.json", config)
        write_json(OUTPUT_DIR / "environment.json", environment_record())
        write_json(OUTPUT_DIR / "original_evaluation.json", original_metrics)
        write_json(OUTPUT_DIR / "rembg_evaluation.json", removed_metrics)
        write_json(OUTPUT_DIR / "paired_comparison.json", paired)
        warning_lines = [
            f"{item.category.__name__}: {item.filename}:{item.lineno}: {item.message}"
            for item in caught
        ]
        (OUTPUT_DIR / "warnings.txt").write_text(
            ("\n".join(warning_lines) + "\n") if warning_lines else "",
            encoding="utf-8",
        )
        (OUTPUT_DIR / "report.md").write_text(
            _report(original_metrics, removed_metrics, paired),
            encoding="utf-8",
        )
        write_json(OUTPUT_DIR / "status.json", {"state": "completed"})
        print(json.dumps({
            "status": "completed",
            "original_correct": paired["original_correct"],
            "rembg_correct": paired["rembg_correct"],
            "corrected_by_rembg": paired["corrected_by_rembg"],
            "made_incorrect_by_rembg": paired["made_incorrect_by_rembg"],
            "unchanged_predictions": paired["unchanged_predictions"],
        }), flush=True)
    except Exception as exc:
        if OUTPUT_DIR.exists():
            write_json(OUTPUT_DIR / "status.json", {
                "state": "failed",
                "exception_type": type(exc).__name__,
                "exception": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
        raise


if __name__ == "__main__":
    main()
