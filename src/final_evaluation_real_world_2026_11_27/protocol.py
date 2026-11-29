"""Locked Real World Dataset evaluation protocol.

Scoring requires HELD_OUT_SCORING_AUTHORIZED. Training remains forbidden.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT = "FINAL_EVALUATION_REAL_WORLD_600"
DATASET_NAME = "Real World Dataset"
N_IMAGES = 600
N_PER_CLASS = 100
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

HELD_OUT_SCORING_AUTHORIZED = False
HELD_OUT_600_AUTHORIZED = False
EXECUTE_HELD_OUT_GLOB = False
TRAINING_AUTHORIZED = False
FINE_TUNING_AUTHORIZED = False
MODEL_SELECTION_ON_HELD_OUT_AUTHORIZED = False
HISTORICAL_78_REOPEN_AUTHORIZED = False
TABLE19_EDIT_AUTHORIZED = False

HELD_OUT_ROOT = "data/real_test_dataset"
HELD_OUT_MARKERS = ("real_test_dataset",)
HISTORICAL_78_MARKERS = ("historical_78", "old_real_test_dataset")

LOCKED_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "final_evaluation_protocol_2026_11_27"
)
QUERIES_META = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "heldout_600_integrity_audit_2026_11_27/cache/queries_meta.json"
)
QUERIES_META_SHA256 = (
    "81dbd4e814bfa7c3f219364052e024751685b95ee55285c4f6f5b7fcb48f64f3"
)
LOCKED_PATH_ORDER_SHA256 = (
    "d8052fd56a245ace89aa16edb9a47b313f4edc05978b1b3dd4cb60c0abd32013"
)
LOCKED_MANIFEST = LOCKED_DIR / "locked_real_world_dataset_manifest.csv"
LOCKED_MANIFEST_SHA256 = (
    "e2a74475fa5b9fedd1e0e1ae497b693badec977122608f60be9fbe61bd7bc856"
)

OUTPUT_DIR = PROJECT_ROOT / (
    "experiments/final_evaluation_real_world_600_2026_11_27"
)
SYNTHETIC_CONTROL_DIR = LOCKED_DIR / "synthetic_control"

OFFICIAL_TRAINED_FINAL_MODEL = "EXP-011"
OFFICIAL_TRAINED_FINAL_SHA256 = (
    "cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2"
)
FINAL_MODEL_SELECTION_SET = (
    "frozen 492-image TrashNet validation; first maximum val_accuracy"
)
FINAL_MODEL_NOT_SELECTED_ON_HELD_OUT = True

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
TTA_AGGREGATION = "equal_arithmetic_mean_of_softmax"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

REMBG_MODEL = "u2net"
REMBG_U2NET_SHA256 = (
    "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
)
REMBG_BACKGROUND_RGB = (255, 255, 255)

WILSON_Z = 1.959963984540054
MCNEMAR_ALPHA = 0.05
MCNEMAR_FAMILY = (
    ("EXP-003-seed42", "EXP-004-seed42"),
    ("EXP-003-seed123", "EXP-004-seed123"),
    ("EXP-003-seed456", "EXP-004-seed456"),
    ("EXP-008", "EXP-011"),
    ("EXP-011", "EXP-011-tta"),
)

FORBIDDEN_CHECKPOINT_SHA256 = {
    "655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c": (
        "contaminated interrupted EXP-011"
    ),
    "53805cd79c3f2622e02d508214ef332374504fdd8e43b844fd728afacaff6836": (
        "EXP-005 unweighted ablation; not a 600 row"
    ),
    "112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2": (
        "historical 501-image EXP-004"
    ),
    "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90": (
        "historical EXP-008-corrected; not the official 492 parent"
    ),
}

# The 501-image SHA above uses the published historical value from prior
# audits. The live freeze parent is 1520ad90, which is allowed.

INDEPENDENCE_DISCLOSURE = (
    "Wilson intervals and exact McNemar tests assume independent evaluation "
    "observations. The qualified Real World Dataset integrity close-out left "
    "45,851 detector pairs pending and did not establish photograph-level "
    "independence. Within-test similarity clusters may therefore make the "
    "nominal coverage and p-values optimistic. Treat the intervals and tests "
    "as confirmatory only under that independence assumption; otherwise they "
    "are descriptive paired summaries."
)
