from src.exp005_proposed_2026_11_26.protocol import (
    PROJECT_ROOT,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    TRAIN_MANIFEST,
    TRAIN_SHA256,
    VAL_MANIFEST,
    VAL_SHA256,
    REALWASTE_MANIFEST,
    TRAINING_SEED,
    IMAGE_SIZE,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    ADAM_KWARGS,
    LOSS,
    METRICS,
    SELECTION_RULE,
    UNRESOLVED_VALIDATION,
)

EXPERIMENT = "EXP-007"

PARENT_RELATIVE = (
    "experiments/EXP-005-proposed-2026_11_26/"
    "weighted/seed_42/best.keras"
)

PARENT_SHA256 = (
    "0e12dcaa42d55ade0314a332703c69a0a"
    "03118388ee9c5c5ba74bbca20ae3534"
)

MANIFEST_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp007_proposed_5603_2026_11_26"
)

MANIFEST = MANIFEST_DIR / "training_manifest.csv"

MANIFEST_SHA256 = (
    "275a18612d3d49c5f46f3d57d7a419e7"
    "fafc13c55fb848bb746550a44c46cfa5"
)

REALWASTE_SHA256 = (
    "e44a6a015c30f25dd0cf6902ace43c505"
    "3f4ae4b1d661b7a7b769acff75a737f"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)

COMPARISON = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp005_weighted_vs_unweighted_2026_11_26/"
    "comparison.json"
)

RUN_DIR = PROJECT_ROOT / (
    "experiments/EXP-007-proposed-2026_11_26/"
    "weighted/seed_42"
)

COUNTS = {
    "cardboard": 784,
    "glass": 820,
    "metal": 1117,
    "paper": 971,
    "plastic": 1306,
    "trash": 605,
}

TRAIN_N = 5603
VAL_N = 492
TRAIN_STEPS = 176
VAL_STEPS = 16

EXECUTION_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False
