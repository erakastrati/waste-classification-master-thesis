"""Saved-hash identity for historical 600-image gallery coverage.

This module never opens data/real_test_dataset. It matches current training
files to historically hashed galleries by SHA-256, not by filename.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .protocol import (
    HISTORICAL_AUDIT,
    HISTORICAL_INDEX,
    HELD_OUT_ROOT,
    TACO_CROP_MANIFEST,
    TACO_INCLUDED,
)

GALLERY_HASH_FILES = {
    "trashnet": "cache/hash_trashnet.npz",
    "garbage_original": "cache/hash_garbage_original.npz",
    "household_raw": "cache/hash_household_raw.npz",
    "realwaste_raw": "cache/hash_realwaste_raw.npz",
    "taco_crops": "cache/hash_taco_crops.npz",
    "taco_full": "cache/hash_taco_full.npz",
}

HISTORICAL_EXIF = {
    "trashnet": False,
    "garbage_original": False,
    "household_raw": False,
    "realwaste_raw": False,
    "taco_crops": False,
    "taco_full": False,
}
HISTORICAL_SIFT_METHOD = {
    "trashnet": "embedding_top5_then_sift",
    "garbage_original": "not_directly_sifted_prepared_variant_embedding_top5",
    "household_raw": "not_directly_sifted_prepared_variant_embedding_top5",
    "realwaste_raw": "not_directly_sifted_prepared_variant_embedding_top5",
    "taco_crops": "embedding_top5_then_sift",
    "taco_full": "exhaustive_sift_without_exif_transpose",
}


def _assert_not_test_set(name: str) -> None:
    if name == "test" or HELD_OUT_ROOT in name:
        raise RuntimeError("Refusing held-out gallery")


def gallery_sha_index(name: str) -> dict[str, str]:
    """Map historical gallery SHA-256 -> one historical path. Not keyed by filename."""
    _assert_not_test_set(name)
    index = json.loads(HISTORICAL_INDEX.read_text(encoding="utf-8"))
    if "test" in name:
        raise RuntimeError("Refusing test index")
    paths = index["paths"][name]
    blob = np.load(HISTORICAL_AUDIT / GALLERY_HASH_FILES[name], allow_pickle=True)
    shas = [str(value) for value in blob["sha"]]
    pix = [str(value) for value in blob["pix"]]
    by_file = {}
    by_pixel = {}
    for path, file_sha, pixel_sha in zip(paths, shas, pix):
        if HELD_OUT_ROOT in str(path):
            raise RuntimeError("Held-out path leaked into gallery index")
        if file_sha:
            by_file.setdefault(file_sha, path)
        if pixel_sha:
            by_pixel.setdefault(pixel_sha, path)
    return {"file": by_file, "pixel": by_pixel, "n": len(paths)}


def gallery_hash_sets(name: str) -> dict:
    """Load historical SHA sets from npz only. Does not read held-out paths."""
    _assert_not_test_set(name)
    blob = np.load(HISTORICAL_AUDIT / GALLERY_HASH_FILES[name], allow_pickle=True)
    file_sha = {str(value) for value in blob["sha"] if str(value)}
    pixel_sha = {str(value) for value in blob["pix"] if str(value)}
    return {
        "n": int(len(blob["sha"])),
        "file": file_sha,
        "pixel": pixel_sha,
        "historical_exif": HISTORICAL_EXIF[name],
        "historical_sift": HISTORICAL_SIFT_METHOD[name],
    }


def bind_membership(rows: list[dict], galleries: dict[str, dict]) -> dict:
    """Match current hashes to historical galleries. Filenames are ignored."""
    file_maps = {}
    pixel_maps = {}
    for name, gallery in galleries.items():
        file_table = gallery.get("file") or {}
        pixel_table = gallery.get("pixel") or {}
        file_maps[name] = file_table if isinstance(file_table, dict) else {digest: True for digest in file_table}
        pixel_maps[name] = pixel_table if isinstance(pixel_table, dict) else {digest: True for digest in pixel_table}
    bound = []
    unbound = []
    for row in rows:
        digest = row.get("sha256") or row.get("file_sha256")
        pixel = row.get("pixel_sha256")
        file_hits = [
            name for name, table in file_maps.items()
            if digest and digest in table
        ]
        pixel_hits = [
            name for name, table in pixel_maps.items()
            if pixel and pixel in table
        ]
        identity = None
        if file_hits:
            identity = "file_sha256"
        elif pixel_hits:
            identity = "decoded_pixel_sha256"
        record = {
            "path": row.get("relative_path") or row.get("path"),
            "source": row.get("source") or row.get("dataset"),
            "file_sha256": digest,
            "pixel_sha256": pixel,
            "matched_galleries_file": file_hits,
            "matched_galleries_pixel": pixel_hits,
            "identity": identity,
        }
        if identity:
            bound.append(record)
        else:
            unbound.append(record)
    return {
        "method": "file or decoded-pixel SHA-256 against historical galleries; filenames ignored",
        "bound": len(bound),
        "unbound": len(unbound),
        "unbound_rows": unbound,
    }


def bind_universe(members: list[dict]) -> dict:
    galleries = {name: gallery_hash_sets(name) for name in GALLERY_HASH_FILES}
    bound = bind_membership(members, galleries)
    by_dataset = {}
    for row in members:
        by_dataset.setdefault(row["dataset"], {"n": 0, "file_bound": 0, "unbound": 0})
        by_dataset[row["dataset"]]["n"] += 1
    lookup = {item["path"]: item for item in bound["unbound_rows"]}
    file_bound_paths = set()
    for row in members:
        digest = row.get("file_sha256")
        hits = [
            name for name, gallery in galleries.items()
            if digest and digest in gallery["file"]
        ]
        if hits:
            by_dataset[row["dataset"]]["file_bound"] += 1
            file_bound_paths.add(row["path"])
        else:
            by_dataset[row["dataset"]]["unbound"] += 1
    methodological_gap = {
        "historical_hashing_omitted_exif_transpose": True,
        "historical_taco_crops_were_data_taco_prepared_not_display_coordinate_crops": True,
        "historical_sift_vs_non_taco_full_was_embedding_top5_not_exhaustive": True,
        "historical_hash_gated_retrieval_was_exclusive_for_non_taco_full": True,
        "content_identity_does_not_equal_methodological_coverage": True,
        "include_entire_universe_in_new_geometry_audit": True,
    }
    return {
        **bound,
        "galleries": {
            name: {
                "n": gallery["n"],
                "historical_exif": gallery["historical_exif"],
                "historical_sift": gallery["historical_sift"],
            }
            for name, gallery in galleries.items()
        },
        "by_dataset": by_dataset,
        "methodological_gap": methodological_gap,
        "unbound_path_count": len(lookup),
        "file_bound_path_count": len(file_bound_paths),
    }


def taco_pixel_relations() -> dict:
    import csv
    counts = {}
    with TACO_INCLUDED.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts[row["pixel_relation"]] = counts.get(row["pixel_relation"], 0) + 1
    n = sum(counts.values())
    sources = set()
    with TACO_CROP_MANIFEST.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sources.add(row["source_path"])
    return {
        "included_crops": n,
        "pixel_relation": counts,
        "crop_manifest_source_photographs": len(sources),
        "filename_matching_forbidden": True,
    }
