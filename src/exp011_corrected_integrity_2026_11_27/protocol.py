"""Constants for the future corrected EXP-011. Training is not authorized."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
TRAINING_SEED = 42

EXECUTION_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
MANIFEST_FROZEN = False

PARENT_RELATIVE = (
    "experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/best.keras"
)
PARENT_SHA256 = (
    "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4"
)

CONTAMINATED_MANIFEST_SHA256 = (
    "d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce"
)
CONTAMINATED_CHECKPOINT_SHA256 = (
    "655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c"
)
CONTAMINATED_AUTHORIZATION_SHA256 = (
    "d5a8f272fb3ff25d14c315d020df8d8e0f7f5190797a79877219166caa7338d7"
)
CONTAMINATED_CHECKPOINT_RELATIVE = (
    "experiments/EXP-011-proposed-2026_11_27/weighted/"
    "seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27/best.keras"
)

TRAIN_SPLIT = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)
VAL_SPLIT = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
VAL501_SPLIT = PROJECT_ROOT / (
    "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt"
)
TRAIN_SPLIT_SHA256 = (
    "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
)
VAL_SPLIT_SHA256 = (
    "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"
)
VAL501_SHA256 = (
    "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
)

CONTAMINATED_MANIFEST = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp011_proposed_2026_11_27/training_manifest.csv"
)

LEAKAGE_AUDIT = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)
COMMENT10 = PROJECT_ROOT / (
    "results/retraining_2026/audit/comment10_implementation"
)
GARBAGE_CANDIDATE = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "garbage_v2_no_trashnet_copies_proposal_2026_11_26"
)
FREEZE_DECISIONS = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "corrected_split_eight_orientation_2026_11_21/decision_register.json"
)
HOUSEHOLD_CONFLICTS = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "household_single_label_5983_2026_11_26/excluded_label_conflicts.csv"
)
AUTHORIZATION_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_preflight_2026_11_27"
)
WEBP_PATHS = (
    "data/garbage-v2/original/paper/paper_1227.jpg",
    "data/garbage-v2/original/paper/paper_1272.jpg",
)

VISUAL_TRAIN_SIDE_REGISTER = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_train_side_sift_review_2026_11_27/"
    "author_confirmed_same_photograph_register.json"
)
VISUAL_REVIEW_CSV = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_train_side_sift_review_2026_11_27/review.csv"
)
VISUAL_REVIEW_PENDING_PRESERVED = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_train_side_sift_review_2026_11_27/"
    "review_pending_before_author_verdicts.csv"
)

HELD_OUT_MARKERS = ("real_test_dataset", "historical_78", "old_real_test_dataset")
