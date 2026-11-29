"""Evidence schema for a future EXP-009 inference run.

The fixture writes synthetic rows outside the experiment tree. It does not
create a checkpoint or score a real image.
"""

import json
from pathlib import Path

import numpy as np

from src.corrected_baselines.evidence import (
    environment_record,
    git_provenance,
    write_json,
    write_predictions,
    write_status,
)
from src.exp009.agreement import comparison_record
from src.exp009.integrity import assert_not_completed_artifact
from src.exp009.protocol import (
    AGGREGATION,
    CHECKPOINT_RELATIVE,
    CHECKPOINT_SHA256,
    CLASS_NAMES,
    CROP_RATIOS,
    EXCLUDED_TRANSFORMS,
    EXPECTED_VAL_COUNTS,
    PARENT_CLASS_WEIGHTS,
    PROBABILITY_TOLERANCE,
    RESIZE,
    SCREEN_LIMIT,
    VALIDATION_NOTE,
    VIEW_NAMES,
    WEIGHTING_NOTE,
)
from src.retraining.protocol import CLASS_TO_INDEX


REQUIRED_ARTIFACTS = (
    "config.json",
    "environment.json",
    "original_view_agreement.json",
    "tta_predictions.csv",
    "evaluation.json",
    "paired_comparison.json",
    "integrity_audit.json",
    "warnings.txt",
    "status.json",
)


def configuration_record():
    return {
        "study": "EXP-009",
        "activity": "inference_only_tta",
        "training_executed": False,
        "checkpoint_written": False,
        "inference_authorized": False,
        "parent": {
            "experiment": "EXP-008-corrected",
            "file": CHECKPOINT_RELATIVE,
            "sha256": CHECKPOINT_SHA256,
            "weights_updated": False,
            "training_mode": False,
        },
        "views": [
            {"order": index + 1, "name": name, "crop_ratio": CROP_RATIOS.get(name)}
            for index, name in enumerate(VIEW_NAMES)
        ],
        "aggregation": AGGREGATION,
        "resize": RESIZE,
        "excluded_transforms": list(EXCLUDED_TRANSFORMS),
        "inference_class_weight": None,
        "parent_training_class_weights": PARENT_CLASS_WEIGHTS,
        "weighting_note": WEIGHTING_NOTE,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "baseline_agreement": "fail_closed_do_not_replace_exp008_predictions",
        "validation_manifest": "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt",
        "validation_manifest_sha256": "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5",
        "baseline_predictions": "experiments/EXP-008-corrected/runs/seed_42/val_predictions.csv",
        "metric_set": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_used": False,
        "historical_78_used": False,
        "near_duplicate_screen_limit": SCREEN_LIMIT,
        "validation_note": VALIDATION_NOTE,
        "required_artifacts": list(REQUIRED_ARTIFACTS),
    }


def synthetic_rows():
    paths = []
    labels = []
    probabilities = []
    for name in CLASS_NAMES:
        for index in range(EXPECTED_VAL_COUNTS[name]):
            label = CLASS_TO_INDEX[name]
            paths.append(f"synthetic-fixture/{name}/{index}.jpg")
            labels.append(label)
            row = np.zeros(len(CLASS_NAMES), dtype=np.float64)
            row[label] = 1.0
            probabilities.append(row)
    return paths, labels, np.vstack(probabilities)


def _baseline_rows(paths, labels):
    rows = []
    for index, (path, label) in enumerate(zip(paths, labels)):
        row = {
            "index": str(index),
            "path": path,
            "true_index": str(label),
            "predicted_index": str(label),
            "true_class": CLASS_NAMES[label],
            "predicted_class": CLASS_NAMES[label],
        }
        for class_index, name in enumerate(CLASS_NAMES):
            row[f"prob_{name}"] = "1.00000000" if class_index == label else "0.00000000"
        rows.append(row)
    return rows


def write_schema_fixture(directory):
    directory = Path(directory)
    assert_not_completed_artifact(directory)
    if "real_test_dataset" in str(directory):
        raise RuntimeError("Refusing a held-out output path")
    directory.mkdir(parents=True, exist_ok=False)
    paths, labels, probabilities = synthetic_rows()
    baseline = _baseline_rows(paths, labels)
    metrics, paired = comparison_record(labels, baseline, probabilities)
    config = configuration_record()
    config["schema_fixture"] = True
    config["training_executed"] = False
    write_json(directory / "config.json", config)
    write_json(directory / "environment.json", {"schema_fixture": True})
    write_json(directory / "original_view_agreement.json", {
        "max_abs_probability_difference": 0.0,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "baseline_replaced": False,
        "schema_fixture": True,
    })
    write_predictions(directory / "tta_predictions.csv", paths, labels, probabilities)
    metrics["schema_fixture"] = True
    write_json(directory / "evaluation.json", metrics)
    write_json(directory / "paired_comparison.json", paired)
    write_json(directory / "integrity_audit.json", {
        "held_out_600_used": False,
        "historical_78_used": False,
        "checkpoint_written": False,
        "parent_sha256": CHECKPOINT_SHA256,
        "prediction_rows": 501,
        "schema_fixture": True,
    })
    (directory / "warnings.txt").write_text("", encoding="utf-8")
    write_status(directory / "status.json", "not_inferred")
    if (directory / "best.keras").exists():
        raise RuntimeError("Schema fixture created a checkpoint")
    missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Evidence schema is missing {missing}")
    return metrics, paired


def write_run_header(directory, config):
    from src.exp009.protocol import OUTPUT_RELATIVE, PROJECT_ROOT

    destination = Path(directory)
    relative = destination.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != OUTPUT_RELATIVE:
        raise RuntimeError(f"Refusing to write a run header to {relative}")
    payload = dict(config)
    payload["git"] = git_provenance()
    payload["inference_executed"] = True
    write_json(destination / "config.json", payload)
    write_json(destination / "environment.json", environment_record())
    write_status(destination / "status.json", "running")
    return payload
