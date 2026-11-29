"""Proposed EXP-005 constants. These values are not a frozen training manifest.

Class-weight numbers are intentionally absent. They stay uncomputed until the
training manifest is approved and frozen.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

TRAINING_SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
LOSS = "sparse_categorical_crossentropy"
METRICS = ("accuracy",)
LEARNING_RATE = 1e-5
MAX_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5
ADAM_KWARGS = {
    "beta_1": 0.9,
    "beta_2": 0.999,
    "epsilon": 1e-7,
    "amsgrad": False,
}

PARENT_RELATIVE = "experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras"
PARENT_SHA256 = "1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926"
PARENT_PHASE = 1
PARENT_GLOBAL_EPOCH = 7

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)
VAL_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
TRAIN_SHA256 = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA256 = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"

TACO_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/taco_quality_excluded_proposal_2026_11_26/included_manifest.csv"
)
TACO_EXCLUSIONS = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/taco_quality_excluded_proposal_2026_11_26/excluded_quality_crops.csv"
)
TACO_N = 3652
TACO_COUNTS = {
    "cardboard": 272,
    "glass": 166,
    "metal": 462,
    "paper": 206,
    "plastic": 2020,
    "trash": 526,
}
TRASHNET_TRAIN_COUNTS = {
    "cardboard": 323,
    "glass": 400,
    "metal": 327,
    "paper": 471,
    "plastic": 385,
    "trash": 110,
}
VAL_COUNTS = {
    "cardboard": 80,
    "glass": 100,
    "metal": 78,
    "paper": 112,
    "plastic": 96,
    "trash": 26,
}
COMBINED_COUNTS = {
    name: TRASHNET_TRAIN_COUNTS[name] + TACO_COUNTS[name] for name in CLASS_NAMES
}
COMBINED_N = 5668

GARBAGE_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/garbage_v2_no_trashnet_copies_proposal_2026_11_26/included_manifest.csv"
)
GARBAGE_VAL_EXCLUSIONS = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/garbage_v2_no_trashnet_copies_proposal_2026_11_26/excluded_validation_copies.csv"
)
GARBAGE_TRAIN_EXCLUSIONS = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/garbage_v2_no_trashnet_copies_proposal_2026_11_26/excluded_training_copies.csv"
)
HOUSEHOLD_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/household_single_label_5983_2026_11_26/included_manifest.csv"
)
HOUSEHOLD_EXCLUSIONS = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/household_single_label_5983_2026_11_26/excluded_label_conflicts.csv"
)
REALWASTE_MANIFEST = (
    PROJECT_ROOT
    / "results/retraining_2026/candidate_datasets/comment10_category_policy_2026_11_26/realwaste/included_manifest.csv"
)

ARMS = ("unweighted", "weighted")
RUN_ROOT = PROJECT_ROOT / "experiments/EXP-005-proposed-2026_11_26"
EXECUTION_AUTHORIZED = False
MANIFESTS_FROZEN = False
CLASS_WEIGHTS_CALCULATED = False
CLASS_WEIGHT_FORMULA = "N / (6 * n_c), from the frozen training labels only"
PREPARED_MANIFEST_DIR = (
    PROJECT_ROOT / "results/retraining_2026/manifests/exp005_proposed_5668_2026_11_26"
)
PREPARED_MANIFEST = PREPARED_MANIFEST_DIR / "training_manifest.csv"
PREPARED_MANIFEST_STATUS = "freeze_ready_not_frozen"
UNRESOLVED_VALIDATION = (
    "data/trashNet-dataset/cardboard/cardboard110.jpg",
    "data/trashNet-dataset/paper/paper294.jpg",
    "data/trashNet-dataset/plastic/plastic2.jpg",
    "data/trashNet-dataset/plastic/plastic59.jpg",
    "data/trashNet-dataset/plastic/plastic150.jpg",
)
PROPOSED_DOWNSTREAM_PARENT = (
    "experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras"
)
DOWNSTREAM_ACTIVATED = False
DOWNSTREAM_ARM_PROPOSAL = "weighted"
DOWNSTREAM_ARM_REASON = (
    "The historical fine-tuning experiments applied class weights. "
    "The unweighted arm measures that choice. Precommitting the weighted arm "
    "avoids a second selection on the same 492 validation images."
)

SELECTION_RULE = (
    "highest val_accuracy within 15 epochs; an equal val_accuracy does not replace best.keras"
)
def run_directory(arm):
    if arm not in ARMS:
        raise ValueError(f"Arm must be one of {ARMS}")
    return RUN_ROOT / arm / f"seed_{TRAINING_SEED}"


HELD_OUT_MARKERS = ("real_test_dataset", "old_real_test_dataset")
HISTORICAL_PACKAGE = PROJECT_ROOT / "src/exp005/protocol.py"
HISTORICAL_TACO_N = 2827
HISTORICAL_VAL_SHA256 = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
HISTORICAL_PARENT_SHA256 = "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2"
