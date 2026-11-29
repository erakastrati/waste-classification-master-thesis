from src.exp005_proposed_2026_11_26.protocol import *

EXPERIMENT = "EXP-011"

PARENT_RELATIVE = (
    "experiments/EXP-008-proposed-2026_11_26/"
    "weighted/seed_42/best.keras"
)

PARENT_SHA256 = (
    "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4"
)

CONTAMINATED_MANIFEST_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp011_proposed_2026_11_27"
)
CONTAMINATED_MANIFEST = CONTAMINATED_MANIFEST_DIR / "training_manifest.csv"
CONTAMINATED_MANIFEST_SHA256 = (
    "d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce"
)
CONTAMINATED_CHECKPOINT_SHA256 = (
    "655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c"
)
CONTAMINATED_CHECKPOINT_RELATIVE = (
    "experiments/EXP-011-proposed-2026_11_27/weighted/"
    "seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27/best.keras"
)
CONTAMINATED_AUTHORIZATION_SHA256 = (
    "d5a8f272fb3ff25d14c315d020df8d8e0f7f5190797a79877219166caa7338d7"
)
CONTAMINATED_PREFLIGHT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_preflight_2026_11_27"
)

MANIFEST_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp011_proposed_16538_2026_11_27"
)
MANIFEST = MANIFEST_DIR / "training_manifest.csv"
MANIFEST_SHA256 = (
    "bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437"
)
CLASS_WEIGHTS_PATH = MANIFEST_DIR / "class_weights.json"
CLASS_WEIGHTS_SHA256 = (
    "49e8c3922afd7beebc92074aec6c93341edef6d58c72ceecf8e23ff3ae0485e8"
)
UNFROZEN_SUMMARY_SHA256 = (
    "5eb9851e6075052e3da3ac905f2bb3384ad338b306a0f9e4c0dbe802c0764720"
)
FROZEN_SUMMARY = MANIFEST_DIR / "frozen_summary.json"
FROZEN_SUMMARY_SHA256 = (
    "c4de7a4c10dfe3d115c942e917075576d57ee10c8ad9a6ccd8bf8d56637bb314"
)
FREEZE_RECORD_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp011_freeze_16538_2026_11_27"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)
INVENTORY_SHA256 = (
    "837cf8511e4052516fad1b513baa85217182e9aa12676e98188398a89f98a837"
)

PREFLIGHT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp011_preflight_16538_2026_11_27"
)

RUN_DIR = PROJECT_ROOT / (
    "experiments/EXP-011-proposed-2026_11_27/"
    "weighted/seed_42"
)

COUNTS = {
    "cardboard": 2061,
    "glass": 2615,
    "metal": 2219,
    "paper": 2416,
    "plastic": 6189,
    "trash": 1038,
}

SOURCE_COUNTS = {
    "TrashNet": 2016,
    "TACO": 3652,
    "Household": 5657,
    "Garbage v2": 5213,
}

TRAIN_N = 16538
VAL_N = 492
TRAIN_STEPS = 517
VAL_STEPS = 16

MANIFEST_FROZEN = True
EXECUTION_AUTHORIZED = False
TRAINING_AUTHORIZED = False
AUTHORIZATION_REVOKED = True
CONTAMINATED_16578_REVOKED = True
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False

FORBIDDEN_PARENT_SHA256 = {
    CONTAMINATED_CHECKPOINT_SHA256: "contaminated interrupted EXP-011",
    "e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513": (
        "EXP-007 checkpoint; parent of EXP-008, not of EXP-011"
    ),
    "0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534": (
        "EXP-005 weighted; not the EXP-011 parent"
    ),
    "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2": (
        "historical 501-image EXP-004; not the freeze parent of this chain"
    ),
}

MAPPING_POLICY = "comment10_category_policy_2026_11_26"
CLASS_WEIGHT_FORMULA = "N / (6 * n_c)"
