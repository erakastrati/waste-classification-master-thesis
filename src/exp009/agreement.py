"""Baseline agreement, softmax averaging, and the paired validation comparison.

These helpers operate on arrays and saved prediction rows. They do not load
a model or read an image.
"""

import numpy as np

from src.corrected_baselines.evidence import paired_contingency
from src.corrected_baselines.metrics import validation_metrics
from src.exp009.protocol import (
    BASELINE_CORRECT,
    CLASS_NAMES,
    PROBABILITY_SUM_TOLERANCE,
    PROBABILITY_TOLERANCE,
    VIEW_NAMES,
)
from src.retraining.protocol import EXPECTED_VAL_N


def average_softmax(view_probabilities):
    array = np.asarray(view_probabilities, dtype=np.float64)
    if array.shape != (len(VIEW_NAMES), len(CLASS_NAMES)):
        raise ValueError(f"Expected five six-class vectors, received {array.shape}")
    if np.any(array < -PROBABILITY_SUM_TOLERANCE) or np.any(array > 1 + PROBABILITY_SUM_TOLERANCE):
        raise ValueError("A view probability is outside the unit interval")
    if not np.allclose(array.sum(axis=1), 1.0, atol=PROBABILITY_SUM_TOLERANCE):
        raise ValueError("A view probability vector does not sum to one")
    mean = array.mean(axis=0)
    if abs(float(mean.sum()) - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise ValueError("The averaged probability vector does not sum to one")
    return mean


def probability_matrix(rows):
    return np.array(
        [[float(row[f"prob_{name}"]) for name in CLASS_NAMES] for row in rows],
        dtype=np.float64,
    )


def assert_baseline_agreement(saved_rows, original_probabilities, paths, labels):
    """Fail closed unless the recomputed original view matches the saved table."""
    original = np.asarray(original_probabilities, dtype=np.float64)
    if len(saved_rows) != EXPECTED_VAL_N or original.shape != (EXPECTED_VAL_N, len(CLASS_NAMES)):
        raise RuntimeError("Baseline agreement did not receive 501 six-class rows")
    if [row["path"] for row in saved_rows] != list(paths):
        raise RuntimeError("Recomputed paths are not the saved EXP-008 manifest order")
    if [int(row["true_index"]) for row in saved_rows] != list(labels):
        raise RuntimeError("Recomputed labels do not match the saved EXP-008 table")
    saved = probability_matrix(saved_rows)
    predicted = np.argmax(original, axis=1)
    saved_predicted = np.array([int(row["predicted_index"]) for row in saved_rows])
    max_abs = float(np.max(np.abs(original - saved)))
    class_mismatches = int(np.sum(predicted != saved_predicted))
    correct = int(np.sum(predicted == np.asarray(labels)))
    if class_mismatches or max_abs > PROBABILITY_TOLERANCE or correct != BASELINE_CORRECT:
        raise RuntimeError(
            "Original-view probabilities do not match the saved EXP-008 baseline: "
            f"{class_mismatches} class mismatches, maximum absolute difference "
            f"{max_abs}, correct count {correct}."
        )
    return {
        "rows": EXPECTED_VAL_N,
        "max_abs_probability_difference": max_abs,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "class_mismatches": class_mismatches,
        "correct": correct,
        "baseline_replaced": False,
    }


def comparison_record(labels, baseline_rows, tta_probabilities):
    probabilities = np.asarray(tta_probabilities, dtype=np.float64)
    if probabilities.shape != (len(labels), len(CLASS_NAMES)):
        raise ValueError(f"TTA probabilities have shape {probabilities.shape}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=PROBABILITY_SUM_TOLERANCE):
        raise ValueError("A TTA probability row does not sum to one")
    predicted = np.argmax(probabilities, axis=1)
    metrics = validation_metrics(labels, predicted)
    metrics.update({
        "study": "EXP-009",
        "arm": "five_view_tta",
        "held_out_600_used": False,
        "historical_78_used": False,
        "inference_class_weight": None,
        "training_executed": False,
        "checkpoint_written": False,
    })
    paired = paired_contingency(baseline_rows, _tta_rows(baseline_rows, predicted))
    return metrics, {
        "scope": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_opened": False,
        "left_arm": "EXP-008 original view",
        "right_arm": "EXP-009 five-view TTA",
        "both_correct": paired["both_correct"],
        "both_wrong": paired["both_wrong"],
        "baseline_only_correct": paired["left_only_correct"],
        "tta_only_correct": paired["right_only_correct"],
        "mcnemar_exact_p": paired["mcnemar_exact_p"],
        "test": paired["test"],
        "n": paired["n"],
        "note": (
            "Paired validation comparison on the fixed 501-image manifest. "
            "This is not evidence of real-world generalization."
        ),
    }


def _tta_rows(baseline_rows, predicted):
    rows = []
    for baseline, guess in zip(baseline_rows, predicted):
        row = dict(baseline)
        row["predicted_index"] = str(int(guess))
        row["predicted_class"] = CLASS_NAMES[int(guess)]
        rows.append(row)
    return rows
