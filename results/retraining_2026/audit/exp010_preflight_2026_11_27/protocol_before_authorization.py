"""Frozen EXP-010 methodological protocol."""

from src.exp009_proposed_2026_11_27.protocol import (
    PROJECT_ROOT,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    VIEW_NAMES,
    CROP_RATIOS,
    RESIZE,
    VAL_MANIFEST,
    VAL_SHA256,
    UNRESOLVED_VALIDATION,
    PROBABILITY_TOLERANCE,
    PROBABILITY_SUM_TOLERANCE,
)

EXPERIMENT = "EXP-010"
TRAINING_SEED = 42
VALIDATION_N = 492
SENSITIVITY_N = 487

INFERENCE_EXECUTION_AUTHORIZED = False
TRAINING_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False

MEMBERS = {
    "EXP-005": {
        "checkpoint_sha256":
            "0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534",
        "predictions_sha256":
            "4fd070f7314a8e3410a42761f0bd08e4f717134d585c08ca1c7c9ffc62cf432a",
        "correct": 444,
    },
    "EXP-007": {
        "checkpoint_sha256":
            "e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513",
        "predictions_sha256":
            "2aa79206d11fcdf6e6e36bf7176dae6322124dd05aaca667328038de071c8349",
        "correct": 445,
    },
    "EXP-008": {
        "checkpoint_sha256":
            "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4",
        "predictions_sha256":
            "1c1652de3ba7cb1146c204331d6951fd815f80a11821d827b1089ea5b5649bd9",
        "correct": 439,
    },
}

MEMBER_ORDER = tuple(MEMBERS)

MODEL_WEIGHTS = (1/3, 1/3, 1/3)
VIEW_WEIGHTS = (1/5,) * 5

PRIMARY_VARIANT = "ensemble_tta"
SECONDARY_VARIANT = "ensemble_original"

PRIMARY_REFERENCE = "EXP-009"

AGGREGATION = "equal_arithmetic_mean_of_softmax"

INFERENCE_CLASS_WEIGHT = None

EXP009_DIR = PROJECT_ROOT / (
    "experiments/EXP-009-proposed-2026_11_27/"
    "validation_exp008_seed42"
)

EXP009_VIEW_SHA256 = (
    "43bad64e39c7820caee318184cbb151a4"
    "b2911536428416d720f12b7ca587ee8"
)

EXP009_PREDICTIONS_SHA256 = (
    "c3c03247d52e165bf431fbe8688002c68"
    "c7d4d7f94568fe55cfd5f4e545125ee"
)

OUTPUT_DIR = PROJECT_ROOT / (
    "experiments/EXP-010-proposed-2026_11_27/"
    "validation_ensemble_seed42"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp010_preflight_2026_11_27"
)

LIMITATIONS = (
    "Members share sequential checkpoint lineage.",
    "Single training seed per member.",
    "Validation used for parent checkpoint selection.",
    "Residual perceptual duplication risk.",
    "Historical PIL preprocessing replaced by TensorFlow bilinear.",
    "Statistical comparisons are exploratory.",
    "Historical held-out evaluation exposure predates this protocol.",
)

def member_directory(exp):
    assert exp in MEMBERS
    return PROJECT_ROOT / (
        f"experiments/{exp}-proposed-2026_11_26/"
        "weighted/seed_42"
    )
