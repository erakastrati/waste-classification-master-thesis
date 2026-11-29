"""Equal-weight averaging and paired comparison for EXP-010.

These helpers operate on arrays and prediction rows. They do not read the
saved 501-image tables unless a caller passes those rows in.
"""

import math
from pathlib import Path

import numpy as np

from src.corrected_baselines.evidence import PREDICTION_COLUMNS, paired_contingency
from src.corrected_baselines.metrics import validation_metrics
from src.exp010.protocol import (
    AGGREGATION,
    CLASS_NAMES,
    EQUAL_WEIGHT,
    EQUAL_WEIGHT_RATIONAL,
    EXPECTED_VAL_N,
    MEMBER_COUNT,
    PROBABILITY_SUM_TOLERANCE,
    REFERENCE_ROLE,
)


def require_prediction_columns(fieldnames):
    if tuple(fieldnames or ()) != PREDICTION_COLUMNS:
        raise ValueError(f"Prediction columns are {fieldnames}")
    return PREDICTION_COLUMNS


def probability_matrix(rows):
    matrix = np.empty((len(rows), len(CLASS_NAMES)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for class_index, name in enumerate(CLASS_NAMES):
            matrix[row_index, class_index] = float(row[f"prob_{name}"])
    reject_invalid_probabilities(matrix)
    return matrix


def reject_invalid_probabilities(array):
    values = np.asarray(array, dtype=np.float64)
    if values.size == 0 or values.shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"Probability array has shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("A probability is missing or non-finite")
    if np.any(values < -PROBABILITY_SUM_TOLERANCE) or np.any(values > 1 + PROBABILITY_SUM_TOLERANCE):
        raise ValueError("A probability is outside the unit interval")
    flat = values.reshape(-1, len(CLASS_NAMES))
    if not np.allclose(flat.sum(axis=1), 1.0, atol=PROBABILITY_SUM_TOLERANCE):
        raise ValueError("A probability vector does not sum to one")
    return values


def equal_weight_average(member_probabilities, weights=None):
    """Average member axis 0 with three fixed weights of one third."""
    array = reject_invalid_probabilities(np.asarray(member_probabilities, dtype=np.float64))
    if array.ndim != 3 or array.shape[0] != MEMBER_COUNT:
        raise ValueError(f"Expected three probability tables, received shape {array.shape}")
    chosen = np.full(MEMBER_COUNT, EQUAL_WEIGHT, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if chosen.shape != (MEMBER_COUNT,) or not np.allclose(chosen, EQUAL_WEIGHT) or not math.isclose(float(chosen.sum()), 1.0):
        raise ValueError(f"Ensemble weights are fixed at {EQUAL_WEIGHT_RATIONAL}")
    mean = np.tensordot(chosen, array, axes=(0, 0))
    if not np.allclose(mean, array.mean(axis=0)):
        raise ValueError(f"{AGGREGATION} did not match the arithmetic mean")
    reject_invalid_probabilities(mean)
    return mean


def assert_aligned_tables(member_tables, manifest_paths=None, full_validation=False):
    if len(member_tables) != MEMBER_COUNT:
        raise ValueError(f"Expected {MEMBER_COUNT} prediction tables")
    lengths = {len(rows) for rows in member_tables}
    if len(lengths) != 1:
        raise ValueError(f"Prediction tables have different lengths: {sorted(lengths)}")
    length = next(iter(lengths))
    if full_validation and (manifest_paths is None or len(manifest_paths) != EXPECTED_VAL_N or length != EXPECTED_VAL_N):
        raise ValueError("The full validation ensemble requires 501 manifest rows")
    reference_paths = [row["path"] for row in member_tables[0]]
    if len(reference_paths) != len(set(reference_paths)):
        raise ValueError("A prediction table repeats an image identifier")
    reference_labels = [row["true_index"] for row in member_tables[0]]
    reference_names = [row["true_class"] for row in member_tables[0]]
    if manifest_paths is not None and reference_paths != list(manifest_paths):
        raise ValueError("Prediction order does not match the validation manifest")
    for table in member_tables:
        if [row["path"] for row in table] != reference_paths:
            raise ValueError("Image identifiers differ between ensemble members")
        if [row["true_index"] for row in table] != reference_labels:
            raise ValueError("Ground-truth indexes differ between ensemble members")
        if [row["true_class"] for row in table] != reference_names:
            raise ValueError("Ground-truth labels differ between ensemble members")
        for row_index, row in enumerate(table):
            if CLASS_NAMES[int(row["true_index"])] != row["true_class"]:
                raise ValueError(f"Class order mismatch at row {row_index}")
            if CLASS_NAMES[int(row["predicted_index"])] != row["predicted_class"]:
                raise ValueError(f"Predicted class order mismatch at row {row_index}")
            if manifest_paths is not None and Path(row["path"]).parent.name != row["true_class"]:
                raise ValueError(f"Manifest label mismatch at row {row_index}")
            if any(marker in row["path"] for marker in ("real_test_dataset", "historical_78")):
                raise ValueError(f"Held-out path in a prediction table: {row['path']}")
        probability_matrix(table)
    return np.stack([probability_matrix(table) for table in member_tables], axis=0)


def comparison_record(labels, reference_rows, ensemble_probabilities):
    probabilities = reject_invalid_probabilities(np.asarray(ensemble_probabilities, dtype=np.float64))
    if probabilities.shape != (len(labels), len(CLASS_NAMES)):
        raise ValueError(f"Ensemble probabilities have shape {probabilities.shape}")
    predicted = np.argmax(probabilities, axis=1)
    metrics = validation_metrics(labels, predicted)
    metrics.update({
        "study": "EXP-010",
        "arm": "equal_weight_original_view_ensemble",
        "aggregation": AGGREGATION,
        "member_count": MEMBER_COUNT,
        "weight_rational": EQUAL_WEIGHT_RATIONAL,
        "weights_optimized": False,
        "tta_applied": False,
        "inference_class_weight": None,
        "held_out_600_used": False,
        "historical_78_used": False,
        "training_executed": False,
        "checkpoint_written": False,
        "reference_role": REFERENCE_ROLE,
    })
    paired = paired_contingency(reference_rows, _predicted_rows(reference_rows, predicted))
    return metrics, {
        "scope": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_opened": False,
        "left_arm": "EXP-008 original view",
        "right_arm": "EXP-010 equal-weight original-view ensemble",
        "both_correct": paired["both_correct"],
        "both_wrong": paired["both_wrong"],
        "reference_only_correct": paired["left_only_correct"],
        "ensemble_only_correct": paired["right_only_correct"],
        "mcnemar_exact_p": paired["mcnemar_exact_p"],
        "test": paired["test"],
        "n": paired["n"],
        "tta_applied": False,
        "note": (
            "Paired validation comparison on the fixed 501-image manifest. "
            "The members are nested fine-tunes selected on this manifest. "
            "This is not evidence of real-world generalization."
        ),
    }


def _predicted_rows(reference_rows, predicted):
    rows = []
    for reference, guess in zip(reference_rows, predicted):
        row = dict(reference)
        row["predicted_index"] = str(int(guess))
        row["predicted_class"] = CLASS_NAMES[int(guess)]
        rows.append(row)
    return rows
