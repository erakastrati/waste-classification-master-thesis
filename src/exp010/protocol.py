"""Frozen EXP-010 ensemble settings.

Membership follows the historical TACO, RealWaste, and Household roles.
The calculation is an equal average of saved original-view probabilities.
Nothing in this module loads a model, averages the 501-image tables, or
opens the held-out 600-image set.
"""

from src.retraining.protocol import (
    CLASS_NAMES,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    PROJECT_ROOT,
)

EXPERIMENT = "EXP-010"
ACTIVITY = "inference_only_equal_weight_ensemble"
TRAINING_SEED = 42
COMPUTATION_EXECUTION_AUTHORIZED = False

VAL_MANIFEST_RELATIVE = "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
VAL_MANIFEST_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
TRAIN_MANIFEST_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
OUTPUT_RELATIVE = "experiments/EXP-010-corrected/validation_equal_weight_seed42"

MEMBER_COUNT = 3
EQUAL_WEIGHT = 1.0 / 3.0
EQUAL_WEIGHT_RATIONAL = "1/3"
AGGREGATION = "equal_arithmetic_mean_of_three_original_view_softmax_vectors"
REFERENCE_ROLE = "household"
PROBABILITY_SUM_TOLERANCE = 1e-4

METHODOLOGICAL_DEVIATION = (
    "Historical EXP-010 averaged five-view TTA softmaxes from three "
    "contaminated EfficientNet checkpoints. This corrected study averages the "
    "saved original-view probabilities of the three role-mapped corrected "
    "checkpoints with fixed weights of one third. It is a methodological "
    "variant, not a reproduction of historical EXP-010."
)
ROLE_SELECTION_NOTE = (
    "The TACO member is EXP-005-weighted because that checkpoint is the "
    "accepted lineage parent, not because its validation accuracy is highest. "
    "The unweighted TACO arm is the controlled ablation and is not a member. "
    "EXP-008 is the paired reference because it is the lineage head and the "
    "historical comparison target. Its validation accuracy is lower than the "
    "other two members, so the reference was not chosen by score."
)
DEPENDENCE_NOTE = (
    "The three checkpoints are nested fine-tunes. EXP-007-corrected was "
    "trained from EXP-005-weighted, and EXP-008-corrected was trained from "
    "EXP-007-corrected. They are not independent models. Early stopping for "
    "each one used this same 501-image manifest."
)
EXP009_DISTINCTION = (
    "EXP-009 averages five views of the single EXP-008 checkpoint. EXP-010 "
    "does not use those TTA probabilities, does not apply TTA, and averages "
    "three original-view probability tables."
)
SCREEN_LIMIT = (
    "The Household perceptual screen used the identity transform only. It does "
    "not apply the eight dihedral transforms, and it does not prove the absence "
    "of rotated, cropped, or semantic duplicates. The RealWaste review rejected "
    "247 candidate pairs and confirmed none. Exact path, file, and pixel checks "
    "are separate from that residual uncertainty. The 600-image duplicate audit "
    "remains open."
)
VALIDATION_NOTE = (
    "VALIDATION comparison of a fixed three-member equal-weight ensemble on "
    "the corrected 501-image TrashNet manifest. The reference arm is the saved "
    "EXP-008 original view. This is not real-world generalization. The "
    "600-image set was not opened. Historical 78-image results are excluded."
)
HELD_OUT_MARKERS = ("data/real_test_dataset", "real_test_dataset", "historical_78")
EXCLUDED_MEMBER_PREFIXES = (
    "results/efficientnet_household/",
    "results/efficientnet_taco/",
    "results/efficientnet_realwaste/",
    "experiments/EXP-005/runs/",
)

MEMBERS = (
    {
        "role": "taco",
        "experiment": "EXP-005-weighted",
        "seed": 42,
        "architecture": "EfficientNetB0",
        "checkpoint": "experiments/EXP-005-weighted/runs/seed_42/best.keras",
        "checkpoint_sha256": "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e",
        "predictions": "experiments/EXP-005-weighted/runs/seed_42/val_predictions.csv",
        "predictions_sha256": "d489dcfff8d7189aa8ae33f45bce3141da62fff0b575ed4bbfc38290f80a82ec",
        "evaluation": "experiments/EXP-005-weighted/runs/seed_42/evaluation.json",
        "config": "experiments/EXP-005-weighted/runs/seed_42/config.json",
        "class_weight_enabled": True,
        "class_weights": {
            "cardboard": 1.5492642354446577,
            "glass": 1.4336885731201894,
            "metal": 1.0321824381926683,
            "paper": 1.4013310185185186,
            "plastic": 0.7130447585394581,
            "trash": 0.6360651431573418,
        },
        "reference": False,
    },
    {
        "role": "realwaste",
        "experiment": "EXP-007-corrected",
        "seed": 42,
        "architecture": "EfficientNetB0",
        "checkpoint": "experiments/EXP-007-corrected/runs/seed_42/best.keras",
        "checkpoint_sha256": "cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087",
        "predictions": "experiments/EXP-007-corrected/runs/seed_42/val_predictions.csv",
        "predictions_sha256": "071a82ca350dcaaaad4b409786d54d4549a59dc3e34b7de4528ac163141a557e",
        "evaluation": "experiments/EXP-007-corrected/runs/seed_42/evaluation.json",
        "config": "experiments/EXP-007-corrected/runs/seed_42/config.json",
        "class_weight_enabled": True,
        "class_weights": {
            "cardboard": 1.1911139455782314,
            "glass": 1.1388211382113822,
            "metal": 0.8360190987764846,
            "paper": 0.9617233093031239,
            "plastic": 0.7150331801939765,
            "trash": 1.543526170798898,
        },
        "reference": False,
    },
    {
        "role": "household",
        "experiment": "EXP-008-corrected",
        "seed": 42,
        "architecture": "EfficientNetB0",
        "checkpoint": "experiments/EXP-008-corrected/runs/seed_42/best.keras",
        "checkpoint_sha256": "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90",
        "predictions": "experiments/EXP-008-corrected/runs/seed_42/val_predictions.csv",
        "predictions_sha256": "b153fff5e1a322677e720b331877c53703b07459095720d49eac87f17f2618c4",
        "evaluation": "experiments/EXP-008-corrected/runs/seed_42/evaluation.json",
        "config": "experiments/EXP-008-corrected/runs/seed_42/config.json",
        "class_weight_enabled": True,
        "class_weights": {
            "cardboard": 1.4106753812636166,
            "glass": 0.9757383966244726,
            "metal": 0.8802338227297444,
            "paper": 0.8933498896247241,
            "plastic": 0.5238673139158576,
            "trash": 9.81060606060606,
        },
        "reference": True,
    },
)


def output_directory():
    return PROJECT_ROOT / OUTPUT_RELATIVE


def computation_execution_permitted(approve_computation):
    return COMPUTATION_EXECUTION_AUTHORIZED is True and approve_computation is True
