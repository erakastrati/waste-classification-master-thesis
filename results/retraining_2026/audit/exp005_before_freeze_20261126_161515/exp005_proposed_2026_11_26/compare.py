"""Paired comparison of the two EXP-005 arms. It does not score images now."""

import json
from pathlib import Path

from src.exp005_proposed_2026_11_26.protocol import (
    CLASS_NAMES,
    DOWNSTREAM_ARM_PROPOSAL,
    run_directory,
)


def mcnemar_exact(unweighted_predictions, weighted_predictions):
    """Two-sided exact test on discordant validation predictions.

    The caller must pass predictions in the same frozen validation order.
    This result is a single-seed comparison on the checkpoint-selection set.
    """
    from scipy.stats import binomtest

    if len(unweighted_predictions) != len(weighted_predictions):
        raise ValueError("The arms do not cover the same validation images")
    unweighted_only = 0
    weighted_only = 0
    for left, right in zip(unweighted_predictions, weighted_predictions):
        if left["correct"] == right["correct"]:
            continue
        if left["correct"]:
            unweighted_only += 1
        else:
            weighted_only += 1
    discordant = unweighted_only + weighted_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(weighted_only, discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "test": "exact McNemar",
        "unweighted_only_correct": unweighted_only,
        "weighted_only_correct": weighted_only,
        "discordant": discordant,
        "p_value": p_value,
        "independent_test": False,
        "seed_variability_estimated": False,
        "downstream_arm": DOWNSTREAM_ARM_PROPOSAL,
        "downstream_rule": "precommitted weighted arm; validation accuracy does not choose it",
    }


def _read_predictions(path):
    import csv

    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows


def compare_saved_arms():
    left_path = run_directory("unweighted") / "val_predictions.csv"
    right_path = run_directory("weighted") / "val_predictions.csv"
    if not left_path.is_file() or not right_path.is_file():
        raise RuntimeError(
            "Both prediction files are absent. McNemar is specified and not computed."
        )
    left = _read_predictions(left_path)
    right = _read_predictions(right_path)
    if [row["path"] for row in left] != [row["path"] for row in right]:
        raise RuntimeError("Prediction identifiers or ordering differ")
    paired = []
    for unweighted, weighted in zip(left, right):
        paired.append({
            "correct": unweighted["true_index"] == unweighted["predicted_index"],
            "weighted_correct": weighted["true_index"] == weighted["predicted_index"],
        })
    result = mcnemar_exact(
        [{"correct": row["correct"]} for row in paired],
        [{"correct": row["weighted_correct"]} for row in paired],
    )
    per_class = {}
    for name in CLASS_NAMES:
        per_class[name] = "read from each arm evaluation.json after both runs"
    result["per_class_source"] = per_class
    return result


def main():
    try:
        result = compare_saved_arms()
    except RuntimeError as exc:
        print(exc)
        return 0
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
