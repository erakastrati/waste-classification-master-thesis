"""Weighted versus unweighted EXP-005 protocol.

The numeric weights are not calculated here. The manifests are not frozen.
"""

from src.exp005_proposed_2026_11_26.protocol import (
    ADAM_KWARGS,
    BATCH_SIZE,
    CLASS_WEIGHT_FORMULA,
    CLASS_WEIGHTS_CALCULATED,
    MANIFESTS_FROZEN,
    DOWNSTREAM_ARM_PROPOSAL,
    DOWNSTREAM_ARM_REASON,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MAX_EPOCHS,
    PARENT_RELATIVE,
    PARENT_SHA256,
    SELECTION_RULE,
    TRAINING_SEED,
)


SHARED = {
    "parent": PARENT_RELATIVE,
    "parent_sha256": PARENT_SHA256,
    "training_seed": TRAINING_SEED,
    "optimizer": "Adam",
    "adam": dict(ADAM_KWARGS),
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "selection_rule": SELECTION_RULE,
    "augmentation": "preserved from the parent; training only",
    "trainable_layers": "classification head only",
    "batch_normalization": "all 49 base layers frozen",
    "validation_manifest": "frozen 492-image val.txt",
    "held_out_600_used_for_selection": False,
}

METRICS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "per_class_precision",
    "per_class_recall",
    "per_class_f1",
    "confusion_matrix",
    "paired_predictions",
    "absolute_metric_differences",
    "trash_precision_recall_f1",
)

PAIRED_TEST = {
    "name": "exact McNemar",
    "unit": "the same 492 validation images",
    "statistic": "discordant pairs between the weighted and unweighted predictions",
    "limitations": (
        "One seed cannot estimate seed variability. The 492 images also select "
        "each arm's checkpoint, so the p-value is not an independent test."
    ),
}


def class_weight_values():
    """Return the six weights only after the manifest status is frozen."""
    if CLASS_WEIGHTS_CALCULATED is not True or MANIFESTS_FROZEN is not True:
        raise RuntimeError(
            "Class weights are not calculated until the training manifest is approved and frozen. "
            f"The formula remains {CLASS_WEIGHT_FORMULA}."
        )
    from src.exp005_proposed_2026_11_26.data import frozen_weight_record

    return frozen_weight_record()


def comparison_record():
    return {
        "arms": ("unweighted", "weighted"),
        "only_difference": "class weighting",
        "shared": SHARED,
        "formula": CLASS_WEIGHT_FORMULA,
        "values": class_weight_values() if CLASS_WEIGHTS_CALCULATED else "not calculated",
        "metrics": METRICS,
        "paired_test": PAIRED_TEST,
        "proposed_downstream_arm": DOWNSTREAM_ARM_PROPOSAL,
        "downstream_reason": DOWNSTREAM_ARM_REASON,
        "downstream_activated": False,
    }
