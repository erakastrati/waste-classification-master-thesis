"""Approved EXP-008 Design A settings.

Nothing in this module reads the 600-image set, writes a checkpoint, or
starts training. Manifest hashes are filled after the immutable files exist
and are checked on every later load.
"""

from pathlib import Path

from src.retraining.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    EXPECTED_TRAIN_COUNTS,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    IMAGE_SIZE,
    PROJECT_ROOT,
)

LOSS = "sparse_categorical_crossentropy"
METRICS = ["accuracy"]
MAX_EPOCHS = 15
LEARNING_RATE = 1e-5
EARLY_STOPPING_PATIENCE = 5
HEAD_TRAINABLE_PARAMETERS = 164742
BATCH_NORM_LAYERS = 49
TRAINING_SEED = 42
TRAINING_AUTHORIZED = False
TRAINING_EXECUTION_AUTHORIZED = False

TRAIN_TXT_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_TXT_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"

PARENT_EXPERIMENT = "EXP-007-corrected"
PARENT_RELATIVE = "experiments/EXP-007-corrected/runs/seed_42/best.keras"
PARENT_SHA256 = "cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087"
FORBIDDEN_PARENTS = {
    "experiments/EXP-005-weighted/runs/seed_42/best.keras": (
        "2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e"
    ),
    "experiments/EXP-005-corrected/runs/seed_42/best.keras": (
        "12bc5447d05c2eeb08709e614106e459760608144eb0d02b79806824df33f62a"
    ),
    "experiments/EXP-005/runs/seed_42/best.keras": (
        "e9004155df6a0517e4804cf69a39273cdfe7a3608cc3097b85ce8e39f2269d10"
    ),
    "experiments/EXP-005-control/runs/seed_42/best.keras": (
        "681574837221efa16e28c8aa847801f3e4b41d1ee88898a427551f17b2fc6879"
    ),
    "results/efficientnet_household/efficientnet_household.keras": None,
    "results/efficientnet_realwaste/efficientnet_realwaste.keras": (
        "cd25d480aa3116ae9b6e6bd810aea431b3c673c8d1797ea2432fc9d50085c1c3"
    ),
    "results/efficientnet_taco/efficientnet_taco.keras": (
        "1d8f3d6c21a8a9d0f0b6adfaed8a627ffac18338f0801167176bb3405514e5be"
    ),
}

HOUSEHOLD_DIR = PROJECT_ROOT / "data/comment10_corrected/household"
HOUSEHOLD_DISK_N = 4750
HOUSEHOLD_KEEP_N = 4459
HOUSEHOLD_EXCLUDE_N = 291
HOUSEHOLD_KEEP_COUNTS = {
    "cardboard": 442,
    "glass": 706,
    "metal": 899,
    "paper": 737,
    "plastic": 1675,
    "trash": 0,
}
EXPECTED_COMBINED_COUNTS = {
    "cardboard": 765,
    "glass": 1106,
    "metal": 1226,
    "paper": 1208,
    "plastic": 2060,
    "trash": 110,
}
COMBINED_TRAIN_N = EXPECTED_TRAIN_N + HOUSEHOLD_KEEP_N
CLASS_WEIGHT_FORMULA = "total_training_images / (6 * training_count[class])"
TRASH_WEIGHT_NUMERATOR = COMBINED_TRAIN_N
TRASH_WEIGHT_DENOMINATOR = 6 * EXPECTED_COMBINED_COUNTS["trash"]

MANIFEST_DIR = PROJECT_ROOT / "results/retraining_2026/manifests/exp008_household_v1"
KEEP_JSONL = MANIFEST_DIR / "keep.jsonl"
EXCLUDE_JSONL = MANIFEST_DIR / "exclude.jsonl"
POLICY_JSON = MANIFEST_DIR / "policy.json"
TRAIN_JSONL = PROJECT_ROOT / "results/retraining_2026/manifests/exp008_train_v1/train.jsonl"
REVIEW_DIR = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/EXP-008_household_validation_near_duplicates/review"
)
DECISIONS_PATH = REVIEW_DIR / "pair_decisions.json"
MEASUREMENTS_PATH = REVIEW_DIR / "measurements.json"

# Filled after the first immutable write. Empty means the files have not been pinned.
KEEP_JSONL_SHA256 = "1f78dc72e509a566c9046a0141d83df07fae8c63a2bc25f8f3f63f0a71af08e5"
EXCLUDE_JSONL_SHA256 = "4500a9257a358164d597392ff836b5fbf1f7d5788e27f697daf9c66eab649471"
POLICY_JSON_SHA256 = "b357ddceed9d653bf6eaaffd9f70485c35e937dbb6d08345ec6a80a4dc9350d8"
TRAIN_JSONL_SHA256 = "b6a065bb6c3c5dbe23cf676e15d3f1397aa083ef9db0e5592d55f1053feb6c9e"
DECISIONS_SHA256 = "3001b996bde3ca246573c41be281d0f672bae018116bab71ccf4942c78050b64"
MEASUREMENTS_SHA256 = "7218023608399e47d5774b80779bcf398da5ff6a7330dc85537c7eebe8407810"

PROVENANCE_JSONL = (
    PROJECT_ROOT
    / "results/retraining_2026/audit/comment10_implementation/provenance.jsonl"
)
PROVENANCE_SHA256 = "b762280e67e8677ab256bee08f8cd0a4bbcededbd88d0474d9d5749ceb6a6721"

EXPERIMENT = "EXP-008-corrected"
RUN_RELATIVE = "experiments/EXP-008-corrected/runs/seed_42"
DESIGN = "A"
TACO_REPLAY = False
REALWASTE_REPLAY = False

AUGMENTATION = {
    "random_flip": {"mode": "horizontal", "seed": 42},
    "random_rotation": {"factor": [-0.15, 0.15], "seed": 42},
    "random_zoom": {"height_factor": 0.15, "width_factor": None, "seed": 42},
    "random_contrast": {"factor": [0, 0.2], "seed": 42},
}
HEAD_DROPOUT_RATE = 0.3

NEAR_DUPLICATE_HASH_T = 10
NEAR_DUPLICATE_CONFIRM_ZNCC = 0.90
NEAR_DUPLICATE_REVIEW_ZNCC = 0.75

SCREEN_LIMIT = (
    "The perceptual screen uses the identity transform only. It does not apply "
    "the eight dihedral transforms, and it does not prove the absence of "
    "rotated, cropped, or semantic duplicates. Hash candidates with 32x32 ZNCC "
    "below 0.75 are rejected by the numeric rule and are not individually "
    "whitelisted. A new review-band pair blocks training until it has its own "
    "stored decision."
)

VALIDATION_NOTE = (
    "VALIDATION accuracy on the corrected 501-image TrashNet split. "
    "The same images selected the preceding corrected checkpoints. "
    "This is not independent test accuracy. "
    "The 600-image real-world set stays held out and is not scored here. "
    "The historical 78-image set is excluded from the final thesis."
)


def parent_checkpoint():
    return PROJECT_ROOT / PARENT_RELATIVE


def run_directory(training_seed=TRAINING_SEED):
    if int(training_seed) != TRAINING_SEED:
        raise ValueError("EXP-008-corrected is seed 42 only")
    return PROJECT_ROOT / RUN_RELATIVE


def steps_for(n_images):
    if n_images != COMBINED_TRAIN_N:
        raise ValueError(f"EXP-008 Design A has {n_images} images, expected {COMBINED_TRAIN_N}")
    return (n_images + BATCH_SIZE - 1) // BATCH_SIZE


def exposure_record():
    steps = steps_for(COMBINED_TRAIN_N)
    return {
        "images_per_epoch": COMBINED_TRAIN_N,
        "trashnet_presentations_per_epoch": EXPECTED_TRAIN_N,
        "household_presentations_per_epoch": HOUSEHOLD_KEEP_N,
        "realwaste_presentations_per_epoch": 0,
        "taco_presentations_per_epoch": 0,
        "taco_replay": False,
        "realwaste_replay": False,
        "optimizer_steps_per_epoch": steps,
        "max_epochs": MAX_EPOCHS,
        "max_optimizer_updates": steps * MAX_EPOCHS,
        "patience_epochs": EARLY_STOPPING_PATIENCE,
        "patience_optimizer_updates": steps * EARLY_STOPPING_PATIENCE,
    }


def training_execution_permitted(approve_training):
    """True only after a future edit sets the execution flag and the caller passes True."""
    return TRAINING_EXECUTION_AUTHORIZED is True and approve_training is True


def assert_training_not_authorized():
    if training_execution_permitted(True):
        raise RuntimeError("EXP-008 training authorization flag was changed without a new review")
    raise RuntimeError("EXP-008 training is not authorized")
