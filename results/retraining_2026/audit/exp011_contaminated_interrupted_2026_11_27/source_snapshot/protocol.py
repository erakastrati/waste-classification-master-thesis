from src.exp005_proposed_2026_11_26.protocol import *

EXPERIMENT = "EXP-011"

PARENT_RELATIVE = (
    "experiments/EXP-008-proposed-2026_11_26/"
    "weighted/seed_42/best.keras"
)

PARENT_SHA256 = (
    "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4"
)

MANIFEST_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp011_proposed_2026_11_27"
)

MANIFEST = MANIFEST_DIR / "training_manifest.csv"

MANIFEST_SHA256 = (
    "d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce"
)

CLASS_WEIGHTS_SHA256 = (
    "6978ac7ac3fd493658534766ba85806dd6b054691058a869118e0ba4712d496d"
)

BINDING_SHA256 = (
    "b7e017af7a3026a336b8091a8f46e0bac883d499d6a2d05835f9ec2cd68ad09f"
)

FROZEN_SUMMARY_SHA256 = (
    "08e8e56d23b638052698214a9fda9b288c03f6ac1c939cdac9ab4482be549940"
)

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "leakage_audit_comment10_candidates_2026_11_26"
)

INVENTORY_SHA256 = (
    "837cf8511e4052516fad1b513baa85217182e9aa12676e98188398a89f98a837"
)

RUN_DIR = PROJECT_ROOT / (
    "experiments/EXP-011-proposed-2026_11_27/"
    "weighted/seed_42"
)

COUNTS = {
    "cardboard": 2061,
    "glass": 2646,
    "metal": 2223,
    "paper": 2421,
    "plastic": 6189,
    "trash": 1038,
}

SOURCE_COUNTS = {
    "TrashNet": 2016,
    "TACO": 3652,
    "Household": 5657,
    "Garbage v2": 5253,
}

TRAIN_N = 16578
VAL_N = 492
TRAIN_STEPS = 519
VAL_STEPS = 16

EXECUTION_AUTHORIZED = True
HELD_OUT_600_AUTHORIZED = False
DOWNSTREAM_ACTIVATED = False
