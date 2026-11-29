"""Paired validation comparison of background removal on EXP-005-weighted seed 42.

Inference only. The original-image predictions must match the saved
EXP-005-weighted table before any background-removed image is scored.
This module does not train, does not update a checkpoint, does not read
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
from src.exp005.protocol import VAL_TXT_SHA256
from src.retraining.data import load_batch
from src.retraining.protocol import (
    CLASS_NAMES,
    IMAGE_SIZE,
    PROJECT_ROOT,
    VAL_MANIFEST,
)

CHECKPOINT_SHA256 = "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e"
CHECKPOINT_RELATIVE = "experiments/EXP-005-weighted/runs/seed_42/best.keras"
CHECKPOINT_PATH = PROJECT_ROOT / CHECKPOINT_RELATIVE
SAVED_PREDICTIONS = (
    PROJECT_ROOT / "experiments/EXP-005-weighted/runs/seed_42/val_predictions.csv"
)
SAVED_VAL_LOSS = 0.3295007646083832
EXPECTED_ORIGINAL_CORRECT = 453
U2NET_PATH = Path.home() / ".u2net" / "u2net.onnx"
U2NET_SHA256 = "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
REMBG_VERSION = "2.0.59"
OUTPUT_DIR = PROJECT_ROOT / "experiments/EXP-006/validation_exp005_weighted_seed42"
PRESERVED_EXP004 = PROJECT_ROOT / "experiments/EXP-006/validation_exp004_seed42"
PROBABILITY_TOLERANCE = 1e-5
HELD_OUT_MARKER = "data/real_test_dataset"
FORBIDDEN_CHECKPOINTS = {
    "experiments/EXP-004/runs/seed_42/published.keras": (
        "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2"
    ),
    "experiments/EXP-005/runs/seed_42/best.keras": (
        "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10"
    ),
    "experiments/EXP-005-corrected/runs/seed_42/best.keras": (
        "12bc5447d05c2eeb08709e614106e459760608144eb0d02b79806824df33f62a"
    ),
    "experiments/EXP-005-control/runs/seed_42/best.keras": (
        "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879"
    ),
    "results/efficientnet_taco/efficientnet_taco.keras": (
        "1d8f3d6c21a8a9d0f0b6adfaed8a627ffac18338f0801167176bb3405514e5be"
    ),
    "results/efficientnet_taco/efficientnet_taco_best.keras": None,
}


def _relative(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _assert_checkpoint_identity():
    relative = _relative(CHECKPOINT_PATH)
    if relative != CHECKPOINT_RELATIVE:
        raise RuntimeError(f"Refusing checkpoint path {relative}")
    if relative in FORBIDDEN_CHECKPOINTS:
        raise RuntimeError(f"Refusing a forbidden checkpoint path: {relative}")
    digest = sha256_file(CHECKPOINT_PATH)
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError("EXP-005-weighted seed 42 checkpoint hash does not match")
    if digest in set(FORBIDDEN_CHECKPOINTS.values()):
        raise RuntimeError("Checkpoint hash matches a forbidden model")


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


def _mean_loss(labels, probabilities):
    per_sample = tf.keras.losses.sparse_categorical_crossentropy(
        np.asarray(labels, dtype=np.int32),
        probabilities,
    ).numpy()
    return float(np.mean(per_sample))


def _metrics(labels, probabilities):
    predicted = np.argmax(probabilities, axis=1)
    metrics = validation_metrics(labels, predicted)
    metrics["loss"] = _mean_loss(labels, probabilities)
    metrics["loss_definition"] = (
        "mean sparse categorical cross-entropy of the saved probabilities; "
        "the checkpoint was not compiled and model.evaluate was not called"
    )
    return metrics


def _verify_inputs():
    if OUTPUT_DIR.exists():
        raise RuntimeError(f"EXP-006 output already exists: {OUTPUT_DIR}")
    if not PRESERVED_EXP004.is_dir():
        raise RuntimeError("The completed EXP-004 EXP-006 evaluation is missing")
    if importlib.metadata.version("rembg") != REMBG_VERSION:
        raise RuntimeError(f"rembg version is {importlib.metadata.version('rembg')}")
    _assert_checkpoint_identity()
    if sha256_file(VAL_MANIFEST) != VAL_TXT_SHA256:
        raise RuntimeError("Validation manifest hash does not match")
    if sha256_file(U2NET_PATH) != U2NET_SHA256:
        raise RuntimeError("U2-Net checksum does not match the pinned file")
    if not SAVED_PREDICTIONS.is_file():
        raise RuntimeError("Saved EXP-005-weighted validation predictions are missing")


def _load_manifest():
    paths = [
        line.strip()
        for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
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
    correct = int(np.sum(predicted == np.asarray(labels)))
    if correct != EXPECTED_ORIGINAL_CORRECT:
        return f"Original correct count is {correct}, expected {EXPECTED_ORIGINAL_CORRECT}"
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
        "# EXP-006 validation comparison, EXP-005-weighted seed 42",
        "",
        "Validation-set paired preprocessing comparison on the already selected",
        "EXP-005-weighted seed-42 checkpoint. Inference only. No weights were",
        "updated, and rembg settings were not changed after these scores.",
        "",
        "This is not independent real-world test accuracy. The same 501 images",
        "selected the EXP-004 parent and this EXP-005-weighted checkpoint.",
        "The 600-image real-world set was not scored. The result was not used",
        "to select or replace the EXP-007 parent.",
        "",
        "Methodological issue resolved: the earlier corrected EXP-006 evaluation",
        "measured rembg on the EXP-004 seed-42 checkpoint. This file measures",
        "the same intervention on the approved TACO-lineage checkpoint,",
        f"`{CHECKPOINT_RELATIVE}`.",
        "",
        f"Original images: {paired['original_correct']}/501 correct, "
        f"accuracy {original_metrics['accuracy']:.6f}, "
        f"macro-F1 {original_metrics['macro_f1']:.6f}, "
        f"loss {original_metrics['loss']:.6f}.",
        f"Background removed: {paired['rembg_correct']}/501 correct, "
        f"accuracy {removed_metrics['accuracy']:.6f}, "
        f"macro-F1 {removed_metrics['macro_f1']:.6f}, "
        f"loss {removed_metrics['loss']:.6f}.",
        f"rembg corrected {paired['corrected_by_rembg']} images, made "
        f"{paired['made_incorrect_by_rembg']} incorrect, and left "
        f"{paired['unchanged_predictions']} predicted classes unchanged.",
        "",
        "The completed EXP-004 comparison remains in",
        "`experiments/EXP-006/validation_exp004_seed42/`.",
        "Historical 78-image and 600-image figures stay archived.",
        "Committee comment 24, EXP-006 and EXP-010 on the 600-image set,",
        "remains open. Comment 10 remains open.",
        "",
    ])


def main():
    from src.retraining.frozen_split_2026_11_21 import refuse_historical_execution

    refuse_historical_execution("EXP-006")
    _verify_inputs()
    paths, labels = _load_manifest()
    print("Loading EXP-005-weighted seed 42", flush=True)
    model = load_model(CHECKPOINT_PATH, compile=False)
    original = _predict(model, paths, labels)
    error = _reproduction_error(paths, labels, original)
    if error:
        raise SystemExit(f"STOP reproduction failed: {error}")
    saved_rows = read_predictions(SAVED_PREDICTIONS)
    saved_probabilities = np.array(
        [[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in saved_rows],
        dtype=np.float64,
    )
    reproduction_max_abs = float(np.max(np.abs(original - saved_probabilities)))
    print("REPRODUCTION_PASS", flush=True)
    _assert_checkpoint_identity()

    OUTPUT_DIR.mkdir(parents=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = new_session("u2net")
            if sha256_file(U2NET_PATH) != U2NET_SHA256:
                raise RuntimeError("U2-Net file changed while opening the session")
            removed = _predict_removed(model, paths, session)
        _assert_checkpoint_identity()
        write_predictions(OUTPUT_DIR / "original_predictions.csv", paths, labels, original)
        write_predictions(OUTPUT_DIR / "rembg_predictions.csv", paths, labels, removed)
        original_metrics = _metrics(labels, original)
        removed_metrics = _metrics(labels, removed)
        paired = _paired(paths, labels, original, removed)
        if paired["original_correct"] != EXPECTED_ORIGINAL_CORRECT:
            raise RuntimeError("Original correct count changed after the reproduction gate")
        config = {
            "study": "EXP-006",
            "experiment": "EXP-006",
            "label": (
                "validation-set paired preprocessing comparison on the already "
                "selected EXP-005-weighted checkpoint"
            ),
            "mode": "inference_only",
            "training_performed": False,
            "model_fit_called": False,
            "weights_updated": False,
            "used_for_checkpoint_selection": False,
            "used_for_exp007_parent_selection": False,
            "training_seed": 42,
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "held_out_600_used": False,
            "historical_78_used": False,
            "historical_taco_checkpoint_used": False,
            "methodological_issue_resolved": (
                "The earlier corrected EXP-006 evaluation used the EXP-004 "
                "seed-42 checkpoint. This evaluation applies the same rembg "
                "contrast to the approved EXP-005-weighted seed-42 checkpoint "
                "on the same 501 validation images."
            ),
            "committee_requirements_remaining_open": [
                "Comment 10 remains open until the thesis text is updated.",
                "Comment 24, EXP-006 and EXP-010 on the 600-image set, remains open.",
                "Comments 21, 28, and 35 keep the 600-image set out of this comparison.",
            ],
            "model": {
                "experiment": "EXP-005-weighted",
                "arm": "taco_weighted",
                "file": CHECKPOINT_RELATIVE,
                "sha256": CHECKPOINT_SHA256,
                "loaded_with_compile": False,
                "inference_training_flag": False,
            },
            "dataset": {
                "manifest": _relative(VAL_MANIFEST),
                "sha256": VAL_TXT_SHA256,
                "n_images": 501,
                "order": "val.txt",
                "split_regenerated": False,
            },
            "reproduction": {
                "saved_predictions": _relative(SAVED_PREDICTIONS),
                "probability_tolerance": PROBABILITY_TOLERANCE,
                "expected_original_correct": EXPECTED_ORIGINAL_CORRECT,
                "saved_val_loss_reference": SAVED_VAL_LOSS,
            },
            "preprocessing": {
                "original": "tf decode, bilinear resize 224, EfficientNet preprocess_input no-op",
                "rembg": (
                    "PIL RGB, rembg remove defaults, alpha composited onto white, "
                    "then bilinear resize 224 and the same preprocess_input"
                ),
                "resize": "bilinear",
                "background": [255, 255, 255],
                "settings_adjusted_after_results": False,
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
            "preserved_directories": [
                "experiments/EXP-006/validation_exp004_seed42",
                "results/rembg_eval",
                "results/efficientnet_taco",
            ],
            "git": git_provenance(),
        }
        environment = environment_record()
        environment["rembg"] = REMBG_VERSION
        environment["pillow"] = importlib.metadata.version("pillow")
        write_json(OUTPUT_DIR / "config.json", config)
        write_json(OUTPUT_DIR / "environment.json", environment)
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
        loss_delta = abs(original_metrics["loss"] - SAVED_VAL_LOSS)
        integrity = {
            "verdict": "PASS",
            "failures": [],
            "n": 501,
            "reproduction_class_mismatches": 0,
            "reproduction_max_abs_probability": reproduction_max_abs,
            "original_correct": paired["original_correct"],
            "rembg_correct": paired["rembg_correct"],
            "original_accuracy": original_metrics["accuracy"],
            "rembg_accuracy": removed_metrics["accuracy"],
            "original_loss": original_metrics["loss"],
            "rembg_loss": removed_metrics["loss"],
            "saved_val_loss_reference": SAVED_VAL_LOSS,
            "original_loss_abs_difference_from_saved": loss_delta,
            "original_macro_f1": original_metrics["macro_f1"],
            "rembg_macro_f1": removed_metrics["macro_f1"],
            "original_confusion_matrix": original_metrics["confusion_matrix"],
            "rembg_confusion_matrix": removed_metrics["confusion_matrix"],
            "corrected_by_rembg": paired["corrected_by_rembg"],
            "made_incorrect_by_rembg": paired["made_incorrect_by_rembg"],
            "unchanged_predictions": paired["unchanged_predictions"],
            "checkpoint_sha256_after_inference": sha256_file(CHECKPOINT_PATH),
            "manifest_sha256": sha256_file(VAL_MANIFEST),
            "held_out_600_paths": 0,
            "model_fit_called": False,
            "weights_updated": False,
            "used_for_exp007_parent_selection": False,
        }
        reproduced = read_predictions(OUTPUT_DIR / "original_predictions.csv")
        saved = read_predictions(SAVED_PREDICTIONS)
        saved_probabilities = np.array(
            [[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in saved],
            dtype=np.float64,
        )
        written_probabilities = np.array(
            [[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in reproduced],
            dtype=np.float64,
        )
        integrity["written_table_max_abs_probability"] = float(
            np.max(np.abs(written_probabilities - saved_probabilities))
        )
        integrity["reproduction_class_mismatches"] = int(sum(
            row["predicted_index"] != saved_row["predicted_index"]
            for row, saved_row in zip(reproduced, saved)
        ))
        if integrity["reproduction_class_mismatches"]:
            integrity["failures"].append("class mismatch against the saved table")
        if integrity["reproduction_max_abs_probability"] > PROBABILITY_TOLERANCE:
            integrity["failures"].append("probability tolerance exceeded")
        if integrity["written_table_max_abs_probability"] > PROBABILITY_TOLERANCE:
            integrity["failures"].append("written prediction table left the tolerance")
        if integrity["checkpoint_sha256_after_inference"] != CHECKPOINT_SHA256:
            integrity["failures"].append("checkpoint hash changed")
        if integrity["manifest_sha256"] != VAL_TXT_SHA256:
            integrity["failures"].append("manifest hash changed")
        if integrity["failures"]:
            integrity["verdict"] = "FAIL"
        write_json(OUTPUT_DIR / "integrity_audit.json", integrity)
        write_json(OUTPUT_DIR / "status.json", {
            "state": "completed" if integrity["verdict"] == "PASS" else "failed",
            "integrity": integrity["verdict"],
        })
        print(json.dumps({
            "status": integrity["verdict"],
            "original_correct": paired["original_correct"],
            "rembg_correct": paired["rembg_correct"],
            "original_loss": original_metrics["loss"],
            "rembg_loss": removed_metrics["loss"],
            "corrected_by_rembg": paired["corrected_by_rembg"],
            "made_incorrect_by_rembg": paired["made_incorrect_by_rembg"],
            "unchanged_predictions": paired["unchanged_predictions"],
        }), flush=True)
        if integrity["verdict"] != "PASS":
            raise RuntimeError(f"Integrity audit failed: {integrity['failures']}")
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
