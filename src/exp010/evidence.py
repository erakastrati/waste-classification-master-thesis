"""Evidence schema for a future EXP-010 computation.

The fixture writes synthetic rows outside the experiment tree. It does not
average the saved 501-image tables or create a checkpoint.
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
from src.exp010.average import comparison_record, equal_weight_average
from src.exp010.integrity import assert_not_completed_artifact
from src.exp010.protocol import (
    AGGREGATION,
    CLASS_NAMES,
    DEPENDENCE_NOTE,
    EQUAL_WEIGHT_RATIONAL,
    EXPECTED_VAL_COUNTS,
    EXP009_DISTINCTION,
    MEMBERS,
    METHODOLOGICAL_DEVIATION,
    OUTPUT_RELATIVE,
    PROJECT_ROOT,
    ROLE_SELECTION_NOTE,
    SCREEN_LIMIT,
    VALIDATION_NOTE,
    VAL_MANIFEST_RELATIVE,
    VAL_MANIFEST_SHA256,
)
from src.retraining.protocol import CLASS_TO_INDEX


REQUIRED_ARTIFACTS = (
    "config.json",
    "environment.json",
    "member_manifest.json",
    "ensemble_predictions.csv",
    "evaluation.json",
    "paired_comparison.json",
    "integrity_audit.json",
    "warnings.txt",
    "status.json",
)


def configuration_record():
    return {
        "study": "EXP-010",
        "activity": "inference_only_equal_weight_ensemble",
        "training_executed": False,
        "checkpoint_written": False,
        "computation_authorized": False,
        "methodological_deviation": METHODOLOGICAL_DEVIATION,
        "role_selection": ROLE_SELECTION_NOTE,
        "member_dependence": DEPENDENCE_NOTE,
        "exp009_distinction": EXP009_DISTINCTION,
        "members": [
            {
                "role": member["role"],
                "experiment": member["experiment"],
                "seed": member["seed"],
                "checkpoint": member["checkpoint"],
                "checkpoint_sha256": member["checkpoint_sha256"],
                "predictions": member["predictions"],
                "predictions_sha256": member["predictions_sha256"],
                "weight_rational": EQUAL_WEIGHT_RATIONAL,
                "class_weight_enabled_during_training": member["class_weight_enabled"],
                "training_class_weights": member["class_weights"],
                "inference_class_weight": None,
                "reference": member["reference"],
            }
            for member in MEMBERS
        ],
        "aggregation": AGGREGATION,
        "tta_applied": False,
        "weights_optimized": False,
        "inference_class_weight": None,
        "class_order": list(CLASS_NAMES),
        "validation_manifest": VAL_MANIFEST_RELATIVE,
        "validation_manifest_sha256": VAL_MANIFEST_SHA256,
        "metric_set": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_used": False,
        "historical_78_used": False,
        "near_duplicate_screen_limit": SCREEN_LIMIT,
        "validation_note": VALIDATION_NOTE,
        "required_artifacts": list(REQUIRED_ARTIFACTS),
        "comment_10_open": True,
        "comment_24_open": True,
    }


def synthetic_member_tables():
    paths = []
    labels = []
    for name in CLASS_NAMES:
        for index in range(EXPECTED_VAL_COUNTS[name]):
            paths.append(f"synthetic-fixture/{name}/{index}.jpg")
            labels.append(CLASS_TO_INDEX[name])
    tables = []
    for _member in range(3):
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
        tables.append(rows)
    return paths, labels, tables


def write_schema_fixture(directory):
    directory = Path(directory)
    assert_not_completed_artifact(directory)
    if "real_test_dataset" in str(directory):
        raise RuntimeError("Refusing a held-out output path")
    directory.mkdir(parents=True, exist_ok=False)
    paths, labels, tables = synthetic_member_tables()
    stack = np.stack([
        np.array([[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in table], dtype=np.float64)
        for table in tables
    ], axis=0)
    averaged = equal_weight_average(stack)
    metrics, paired = comparison_record(labels, tables[-1], averaged)
    config = configuration_record()
    config["schema_fixture"] = True
    write_json(directory / "config.json", config)
    write_json(directory / "environment.json", {"schema_fixture": True})
    write_json(directory / "member_manifest.json", {
        "schema_fixture": True,
        "member_count": 3,
        "weight_rational": EQUAL_WEIGHT_RATIONAL,
        "ensemble_computed_from_saved_tables": False,
    })
    write_predictions(directory / "ensemble_predictions.csv", paths, labels, averaged)
    metrics["schema_fixture"] = True
    write_json(directory / "evaluation.json", metrics)
    write_json(directory / "paired_comparison.json", paired)
    write_json(directory / "integrity_audit.json", {
        "held_out_600_used": False,
        "historical_78_used": False,
        "checkpoint_written": False,
        "tta_applied": False,
        "prediction_rows": 501,
        "schema_fixture": True,
    })
    (directory / "warnings.txt").write_text("", encoding="utf-8")
    write_status(directory / "status.json", "not_computed")
    if (directory / "best.keras").exists():
        raise RuntimeError("Schema fixture created a checkpoint")
    missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Evidence schema is missing {missing}")
    return metrics, paired


def write_run_header(directory, config):
    destination = Path(directory)
    relative = destination.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != OUTPUT_RELATIVE:
        raise RuntimeError(f"Refusing to write a run header to {relative}")
    payload = dict(config)
    payload["git"] = git_provenance()
    payload["computation_executed"] = True
    payload["computation_authorized"] = True
    write_json(destination / "config.json", payload)
    write_json(destination / "environment.json", environment_record())
    write_status(destination / "status.json", "running")
    return payload
