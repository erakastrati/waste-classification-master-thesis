from src.exp005_proposed_2026_11_26.protocol import (
    PROJECT_ROOT,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    TRAIN_MANIFEST,
    TRAIN_SHA256,
    VAL_MANIFEST,
    VAL_SHA256,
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

EXPERIMENT = "EXP-008"

PARENT_RELATIVE = (
    "experiments/EXP-007-proposed-2026_11_26/"
    "weighted/seed_42/best.keras"
)

PARENT_SHA256 = (
    "e2bdff0b8cfce21423c9be0522d8c62e2"
    "a3fcc70d29f74a85ddfe442ebbd8513"
)

MANIFEST_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp008_proposed_11325_2026_11_26"
)

MANIFEST = MANIFEST_DIR / "training_manifest.csv"

MANIFEST_SHA256 = (
    "4c45ad1a434eca0e4d7f68d8b2a0e22fd2"
    "ced29dd9d63c5e0787a68176c2826a"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)

RUN_DIR = PROJECT_ROOT / (
    "experiments/EXP-008-proposed-2026_11_26/"
    "weighted/seed_42"
)

COUNTS = {
    "cardboard": 1037,
    "glass": 1271,
    "metal": 1688,
    "paper": 1650,
    "plastic": 5043,
    "trash": 636,
}

TRAIN_N = 11325
VAL_N = 492
TRAIN_STEPS = 354
VAL_STEPS = 16

EXECUTION_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False


SOURCE_COUNTS = {
    "TrashNet": 2016,
    "TACO": 3652,
    "Household": 5657,
}

CLASS_WEIGHTS_SHA256 = (
    "4da63b936953c407ff266c33db1e7d51e0"
    "511256ae78e1a0aa5e5b7336ea6725"
)

BINDING_SHA256 = (
    "e0324a99b2d3e7cba8e88ae5b2ce7d566"
    "f6e9a1e8ef98779ae90848c9016c849"
)

CANDIDATE_DIR = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets"
)

TACO_MANIFEST = CANDIDATE_DIR / (
    "taco_quality_excluded_proposal_2026_11_26/"
    "included_manifest.csv"
)

HOUSEHOLD_MANIFEST = CANDIDATE_DIR / (
    "household_single_label_5983_2026_11_26/"
    "included_manifest.csv"
)

TACO_SHA256 = (
    "4b98e1019a069f16a952c9bb1f5efe4a38"
    "e0479040e62173b560f551cb9b8553"
)

HOUSEHOLD_SHA256 = (
    "d7cbcb05285746327a1ece0ffef0127ab"
    "ffb89ec58441f92f4f4f649dfadd843"
)
