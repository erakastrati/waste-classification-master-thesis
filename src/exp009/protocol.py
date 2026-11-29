"""Frozen EXP-009 inference settings.

The five views and the equal softmax average are pre-specified. Nothing in
this module loads a model, reads an image, or opens the held-out 600-image set.
"""

from src.retraining.protocol import (
    CLASS_NAMES,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    IMAGE_SIZE,
    PROJECT_ROOT,
)

EXPERIMENT = "EXP-009"
ACTIVITY = "inference_only_tta"
TRAINING_SEED = 42
INFERENCE_EXECUTION_AUTHORIZED = False

CHECKPOINT_RELATIVE = "experiments/EXP-008-corrected/runs/seed_42/best.keras"
CHECKPOINT_SHA256 = "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90"
BASELINE_PREDICTIONS = (
    "experiments/EXP-008-corrected/runs/seed_42/val_predictions.csv"
)
BASELINE_PREDICTIONS_SHA256 = (
    "b153fff5e1a322677e720b331877c53703b07459095720d49eac87f17f2618c4"
)
BASELINE_CORRECT = 448
VAL_MANIFEST_RELATIVE = "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
VAL_MANIFEST_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
TRAIN_MANIFEST_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
OUTPUT_RELATIVE = "experiments/EXP-009-corrected/validation_exp008_seed42"

# Same absolute tolerance used when EXP-006 reproduced a saved softmax table.
# The baseline CSV stores eight decimal places, so rounding alone is below
# 5e-9. The remaining margin covers ordinary CPU floating-point variation.
# A larger difference fails closed and does not replace the EXP-008 table.
PROBABILITY_TOLERANCE = 1e-5
PROBABILITY_SUM_TOLERANCE = 1e-4

PARENT_CLASS_WEIGHTS = {
    "cardboard": 1.4106753812636166,
    "glass": 0.9757383966244726,
    "metal": 0.8802338227297444,
    "paper": 0.8933498896247241,
    "plastic": 0.5238673139158576,
    "trash": 9.81060606060606,
}
INFERENCE_CLASS_WEIGHT = None
WEIGHTING_NOTE = (
    "These weights trained the frozen EXP-008 parent. EXP-009 does not apply "
    "them at inference, does not recompute them, and does not add an unweighted "
    "arm. The EXP-005 weighted-versus-unweighted comparison remains the "
    "controlled ablation. It does not establish the causal effect of the "
    "EXP-008 weights."
)

VIEW_NAMES = (
    "original",
    "horizontal_flip",
    "center_crop_0.85",
    "center_crop_0.70",
    "horizontal_flip_of_center_crop_0.85",
)
CROP_RATIOS = {
    "center_crop_0.85": 0.85,
    "center_crop_0.70": 0.70,
    "horizontal_flip_of_center_crop_0.85": 0.85,
}
AGGREGATION = "equal_arithmetic_mean_of_softmax"
RESIZE = {"size": list(IMAGE_SIZE), "method": "bilinear", "order": "crop_before_resize"}
EXCLUDED_TRANSFORMS = (
    "rotation",
    "vertical_flip",
    "contrast",
    "zoom",
    "brightness",
    "translation",
)

SCREEN_LIMIT = (
    "The Household perceptual screen used the identity transform only. It does "
    "not apply the eight dihedral transforms, and it does not prove the absence "
    "of rotated, cropped, or semantic duplicates. Exact path, file, and pixel "
    "checks are separate from that residual uncertainty."
)
VALIDATION_NOTE = (
    "VALIDATION comparison of the frozen EXP-008 checkpoint on the corrected "
    "501-image TrashNet manifest. Arm A is the original view. Arm B is the "
    "pre-specified five-view average. This is not real-world generalization. "
    "The 600-image set was not opened. Historical 78-image results are excluded."
)

HELD_OUT_MARKERS = ("data/real_test_dataset", "real_test_dataset", "historical_78")


def checkpoint_path():
    return PROJECT_ROOT / CHECKPOINT_RELATIVE


def baseline_predictions_path():
    return PROJECT_ROOT / BASELINE_PREDICTIONS


def output_directory():
    return PROJECT_ROOT / OUTPUT_RELATIVE


def inference_execution_permitted(approve_inference):
    return INFERENCE_EXECUTION_AUTHORIZED is True and approve_inference is True
