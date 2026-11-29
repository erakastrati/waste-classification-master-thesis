
"""Frozen protocol for corrected EXP-009."""

from pathlib import Path

from src.exp005_proposed_2026_11_26.protocol import (
    PROJECT_ROOT,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    IMAGE_SIZE,
    BATCH_SIZE,
    TRAIN_MANIFEST,
    TRAIN_SHA256,
    VAL_MANIFEST,
    VAL_SHA256,
    UNRESOLVED_VALIDATION,
)

EXPERIMENT = "EXP-009"
ACTIVITY = "inference_only_tta"
TRAINING_SEED = 42

INFERENCE_EXECUTION_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False

EXPECTED_TRAIN_N = 2016
EXPECTED_VAL_N = 492
EXPECTED_VAL_COUNTS = dict(zip(
    CLASS_NAMES, (80, 100, 78, 112, 96, 26)
))

PARENT_DIR = PROJECT_ROOT / (
    "experiments/EXP-008-proposed-2026_11_26/"
    "weighted/seed_42"
)

CHECKPOINT = PARENT_DIR / "best.keras"
CHECKPOINT_SHA256 = (
    "93d3317978b5732cedf4757125fd092f"
    "cc89182c99b5a682155299ac23127ae4"
)

BASELINE_PREDICTIONS = PARENT_DIR / "val_predictions.csv"
BASELINE_PREDICTIONS_SHA256 = (
    "1c1652de3ba7cb1146c204331d6951fd8"
    "15f80a11821d827b1089ea5b5649bd9"
)

BASELINE_CORRECT = 439

PARENT_TRAIN_MANIFEST = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp008_proposed_11325_2026_11_26/"
    "training_manifest.csv"
)

PARENT_TRAIN_MANIFEST_SHA256 = (
    "4c45ad1a434eca0e4d7f68d8b2a0e22"
    "fd2ced29dd9d63c5e0787a68176c2826a"
)

PARENT_CLASS_WEIGHTS = dict(zip(
    CLASS_NAMES,
    (
        1.8201542912246866,
        1.485051140833989,
        1.1181872037914693,
        1.143939393939394,
        0.3742811818362086,
        2.967767295597484,
    )
))

OUTPUT_DIR = PROJECT_ROOT / (
    "experiments/EXP-009-proposed-2026_11_27/"
    "validation_exp008_seed42"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp009_preflight_2026_11_27"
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

RESIZE = {
    "size": [224, 224],
    "method": "bilinear",
    "order": "crop_before_resize",
}

EXCLUDED_TRANSFORMS = (
    "rotation",
    "vertical_flip",
    "contrast",
    "zoom",
    "brightness",
    "translation",
)

PROBABILITY_TOLERANCE = 1e-5
PROBABILITY_SUM_TOLERANCE = 1e-4

INFERENCE_CLASS_WEIGHT = None

HELD_OUT_MARKERS = (
    "real_test_dataset",
    "old_real_test_dataset",
    "historical_78",
)
