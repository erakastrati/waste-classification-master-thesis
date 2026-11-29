"""Integrity-only 600-image audit. Refuses to run while unauthorized.

Detection is exact SHA, decoded-pixel SHA, 8-dihedral pHash/dHash, ZNCC,
and SIFT geometry. Geometry against TACO crops and EXIF-oriented sources is
exhaustive. Hash retrieval is additional, not exclusive. Low-keypoint images
are not treated as unique. This module does not score a classifier.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .coverage import bind_membership, gallery_hash_sets, taco_pixel_relations
from .execute import require_authorization
from .protocol import (
    CROP_FRACTIONS,
    FORBIDDEN_OUTPUTS,
    HASH_T,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ROOT,
    LOW_KEYPOINT,
    MIN_CROP_CLAIM,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REMEDIATION_POLICY,
    SIFT_NFEAT,
    SIFT_STRONG,
    SIFT_WEAK,
    TACO_INCLUDED,
    TACO_SOURCES_ROOT,
)


def unauthorized() -> None:
    require_authorization()


def planned_inventory() -> dict:
    """Describe the comparison universe without opening held-out images."""
    crops = 0
    with TACO_INCLUDED.open(newline="", encoding="utf-8") as handle:
        crops = sum(1 for _ in csv.DictReader(handle))
    relations = taco_pixel_relations()
    return {
        "held_out_authorized": HELD_OUT_600_AUTHORIZED,
        "output_dir": str(OUTPUT_DIR.relative_to(PROJECT_ROOT)),
        "forbidden_overwrite": list(FORBIDDEN_OUTPUTS),
        "taco_crops": crops,
        "taco_pixel_relation": relations["pixel_relation"],
        "taco_source_photographs_in_crop_manifest": relations["crop_manifest_source_photographs"],
        "taco_sources_root": str(TACO_SOURCES_ROOT.relative_to(PROJECT_ROOT)),
        "exif_policy": "ImageOps.exif_transpose on TACO sources",
        "methods": {
            "exact_file_sha256": True,
            "decoded_pixel_sha256": True,
            "phash_dhash_8_dihedral": True,
            "hash_candidate_threshold": HASH_T,
            "sift_features": SIFT_NFEAT,
            "sift_strong": SIFT_STRONG,
            "sift_weak": SIFT_WEAK,
            "exhaustive_sift_vs_taco_crops": True,
            "exhaustive_sift_vs_exif_sources": True,
            "class_stratified_sift_vs_other_galleries": False,
            "class_agnostic_candidate_sift": True,
            "hash_gated_retrieval_exclusive": False,
            "crop_fractions": list(CROP_FRACTIONS),
            "min_crop_claim": MIN_CROP_CLAIM,
            "low_keypoint_not_unique": LOW_KEYPOINT,
            "positive_control": (
                "non-held-out synthetic copies for readiness; "
                "repeat on held-out images only after authorization"
            ),
            "negative_control": 400,
            "manual_adjudication": True,
            "classifier_evaluation": False,
        },
        "identity_rule": "saved file or pixel SHA-256, never filename",
        "remediation_policy": REMEDIATION_POLICY,
        "held_out_root_name": HELD_OUT_ROOT,
    }


def historical_gallery_plan(membership_rows: list[dict] | None = None) -> dict:
    """Plan saved-hash binding. Does not open held-out images."""
    galleries = {
        name: gallery_hash_sets(name)
        for name in (
            "trashnet",
            "garbage_original",
            "household_raw",
            "realwaste_raw",
            "taco_crops",
            "taco_full",
        )
    }
    bound = None
    if membership_rows is not None:
        bound = bind_membership(membership_rows, galleries)
    return {
        "galleries": {name: {"n": item["n"]} for name, item in galleries.items()},
        "taco_crops_and_full": (
            "Require new hashing: 376 modified and 85 new crops, and EXIF-oriented "
            "sources. Unchanged crops inherit only after pixel SHA-256 identity."
        ),
        "membership_binding": bound,
    }


def run() -> None:
    unauthorized()


if __name__ == "__main__":
    run()
