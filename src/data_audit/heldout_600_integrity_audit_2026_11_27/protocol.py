"""Authorization-gated protocol for a later 600-image integrity audit."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HELD_OUT_600_AUTHORIZED = False
EXECUTE_HELD_OUT_GLOB = False
HELD_OUT_ROOT = "data/real_test_dataset"
HELD_OUT_MARKERS = ("real_test_dataset", "historical_78", "old_real_test_dataset")
HELD_OUT_ALWAYS_REFUSE = ("historical_78", "old_real_test_dataset")
SIX_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
PROTOCOL_DOCUMENT = PROJECT_ROOT / "docs/research_integrity_protocol.md"
PROPOSED_EXP011_MEMBERSHIP = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "exp011_corrected_integrity_2026_11_27/proposed_membership.json"
)
OUTPUT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "heldout_600_integrity_audit_2026_11_27"
)
READINESS_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "heldout_600_readiness_2026_11_27"
)
AUTHORIZATION_RECORD = OUTPUT_DIR / "authorization.json"
FORBIDDEN_OUTPUTS = (
    "results/duplicate_check",
    "results/final_dataset_audit",
)
EXP007_MANIFEST = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "exp007_proposed_5603_2026_11_26/training_manifest.csv"
)
VAL_SPLIT = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
TRAIN_SPLIT = PROJECT_ROOT / (
    "results/retraining_2026/manifests/"
    "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
)

TACO_CROPS = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "taco_display_coordinates_2026_11_26/crops"
)
TACO_INCLUDED = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "taco_quality_excluded_proposal_2026_11_26/included_manifest.csv"
)
TACO_CROP_MANIFEST = PROJECT_ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "taco_display_coordinates_2026_11_26/crop_manifest.csv"
)
TACO_SOURCES_ROOT = PROJECT_ROOT / "data/taco-dataset/data"
HISTORICAL_AUDIT = PROJECT_ROOT / "results/final_dataset_audit"
HISTORICAL_INDEX = HISTORICAL_AUDIT / "cache/index.json"

HASH_T = 12
CONFIRM_HASH_T = 10
CONFIRM_ZNCC = 0.90
REVIEW_ZNCC = 0.75
SIFT_STRONG = 15
SIFT_WEAK = 8
SIFT_NFEAT = 400
SIFT_MAX_DIM = 512
LOW_KEYPOINT = 10
CROP_FRACTIONS = (0.80, 0.60)
MIN_CROP_CLAIM = 0.55
WIDE_HASH_T = 16
MEAN_DESC_TOPK = 50
WORKERS = 4
TEMPLATE_SCALES = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
NCC_MAX_SIDE = 128
NCC_PYRAMID_LARGE = 1024
NCC_PYRAMID_TEMPLATE = 48
REVIEW_TEMPLATE = 0.72
REVIEW_GLOBAL = 0.75
STRONG_TEMPLATE = 0.85
STRONG_GLOBAL = 0.90
SURROGATE_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "heldout_600_surrogate_2026_11_27"
)
INDEPENDENT_CONTROLS_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/"
    "heldout_600_independent_controls_2026_11_27"
)
STAGES = (
    "bind",
    "extract_gallery",
    "extract_queries",
    "exact",
    "perceptual",
    "geometry",
    "export",
    "report",
)

REMEDIATION_POLICY = {
    "before_opening_held_out": True,
    "confirm_only": "same photograph, geometry plus visual identity",
    "strong_sift_is_not_confirmation": True,
    "do_not_automatically_remove_test_images": True,
    "do_not_automatically_retrain": True,
    "do_not_select_checkpoints_from_held_out": True,
    "overlap_kinds": {
        "training_pixels": (
            "Confirmed same photograph as an image whose pixels entered training "
            "(frozen TrashNet train, TACO crops, Household, Garbage v2 proposal, "
            "RealWaste EXP-007 membership inherited by later checkpoints)."
        ),
        "validation_pixels": (
            "Confirmed same photograph as a frozen TrashNet validation image. "
            "This contaminates EarlyStopping, ModelCheckpoint selection and "
            "reported validation metrics for every experiment using that split. "
            "It is not a training-pixel leak unless the same photograph is also "
            "in training."
        ),
        "source_only": (
            "Confirmed same photograph as a TACO source photograph that was not "
            "itself a training tensor, while a crop from that source was trained. "
            "Requires visual region review: overlap of the trained crop with the "
            "test photograph is training-pixel overlap; a disjoint region of the "
            "same source is source-only and is not automatic exclusion."
        ),
        "inherited_training_pixels": (
            "Confirmed same photograph as a RealWaste image trained in EXP-007. "
            "The file is absent from the EXP-011 list, but its pixels are in the "
            "inherited EXP-007/EXP-008 weights used by EXP-009, EXP-010 and EXP-011."
        ),
    },
    "if_confirmed_in": {
        "TrashNet": ["EXP-001", "EXP-002", "EXP-003", "EXP-004", "EXP-005", "EXP-007", "EXP-008", "EXP-009", "EXP-010", "EXP-011"],
        "TACO": ["EXP-005", "EXP-007", "EXP-008", "EXP-009", "EXP-010", "EXP-011"],
        "RealWaste_inherited_checkpoint": ["EXP-007", "EXP-008", "EXP-009", "EXP-010", "EXP-011"],
        "Household": ["EXP-008", "EXP-009", "EXP-010", "EXP-011"],
        "Garbage_v2": ["EXP-011"],
    },
    "inference_only_also_affected": {
        "EXP-009": "TTA inference on EXP-008 weights; inherits EXP-008 training exposure",
        "EXP-010": "ensemble of EXP-005, EXP-007, EXP-008; inherits those three exposures",
    },
    "retrain_from": {
        "TACO": "new EXP-005, then EXP-007, EXP-008, EXP-011; re-evaluate EXP-009/010 after new parents",
        "Garbage_v2": "new EXP-011 only, after membership repair; EXP-009/010 unchanged unless also hit",
        "TrashNet": "new EXP-001–004 freeze review, then the chain, then EXP-009/010",
        "Household": "new EXP-008, then EXP-011; re-evaluate EXP-009/010",
        "RealWaste_inherited_checkpoint": "new EXP-007, then EXP-008, EXP-011; re-evaluate EXP-009/010",
        "source_only_TACO": "adjudicate crop-region overlap before any retraining decision",
    },
    "do_not": [
        "use the 600-image set for checkpoint selection",
        "score classifiers during the integrity audit",
        "overwrite results/duplicate_check or results/final_dataset_audit",
        "infer content identity from filenames",
        "automatically delete or replace held-out images",
        "automatically drop training files or freeze a new manifest from held-out findings",
        "treat strong SIFT as confirmation",
    ],
}

DIRECT_MEMBERSHIP = {
    "TrashNet_train": "frozen 2,016 training files",
    "TrashNet_val": "frozen 492 validation files",
    "TACO_crops": "3,652 display-oriented crops",
    "Household": "5,657 files in the current EXP-008/EXP-011 list",
    "Garbage_v2": "5,213 proposed Garbage files after confirmed exclusions",
}
INHERITED_MEMBERSHIP = {
    "RealWaste": (
        "3,587 files trained in EXP-007; weights inherited by EXP-008 and EXP-011 "
        "and by inference-only EXP-009/EXP-010. Not present as files in the EXP-011 list."
    )
}
SOURCE_ONLY_MEMBERSHIP = {
    "TACO_exif_sources": (
        "1,483 EXIF-oriented TACO source photographs that produced the 3,652 crops. "
        "Source overlap is not automatically training-pixel overlap."
    )
}


def held_out_access_permitted() -> bool:
    """True only when both source flags are on and the integrity-only record grants access."""
    if HELD_OUT_600_AUTHORIZED is not True or EXECUTE_HELD_OUT_GLOB is not True:
        return False
    if not AUTHORIZATION_RECORD.is_file():
        return False
    payload = json.loads(AUTHORIZATION_RECORD.read_text(encoding="utf-8"))
    if payload.get("authorized") is not True:
        return False
    if payload.get("integrity_only") is not True:
        return False
    if payload.get("classifier_evaluation") is True:
        return False
    if payload.get("accuracy_or_f1") is True:
        return False
    if payload.get("gate_closed") is True:
        return False
    return True
