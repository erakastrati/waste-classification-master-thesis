"""Comparison universe for the future 600-image audit. Does not open held-out images."""

from __future__ import annotations

import csv
from collections import Counter

from .detect import guard, sha256_file
from .protocol import (
    EXP007_MANIFEST,
    PROJECT_ROOT,
    TACO_CROP_MANIFEST,
    TACO_INCLUDED,
    TRAIN_SPLIT,
    VAL_SPLIT,
)


def read_csv(path) -> list[dict]:
    guard(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_lines(path) -> list[str]:
    guard(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        raise RuntimeError(f"Repeated path in {path}")
    return lines


def proposed_exp011_rows() -> list[dict]:
    from src.exp011_corrected_integrity_2026_11_27.membership import (
        load_contaminated_rows,
        propose_rows,
    )
    from src.exp011_corrected_integrity_2026_11_27.registers import load_registers

    proposal = propose_rows(load_contaminated_rows(), load_registers())
    if proposal["training_images"] != 16538:
        raise RuntimeError(
            f"Proposed membership is {proposal['training_images']}, expected 16538"
        )
    if proposal["source_counts"].get("Garbage v2") != 5213:
        raise RuntimeError("Garbage v2 proposed count is not 5,213")
    return proposal["rows"]


def taco_included_and_sources() -> tuple[list[dict], list[dict], dict, dict]:
    included = read_csv(TACO_INCLUDED)
    if len(included) != 3652:
        raise RuntimeError(f"TACO included crops {len(included)} != 3652")
    crop_rows = read_csv(TACO_CROP_MANIFEST)
    by_review = {row["review_id"]: row for row in crop_rows}
    crops = []
    included_sources = set()
    relations = Counter()
    for row in included:
        review_id = row["review_id"]
        meta = by_review.get(review_id)
        if meta is None:
            raise RuntimeError(f"Included crop missing from crop manifest: {review_id}")
        relations[row["pixel_relation"]] += 1
        crops.append({
            "dataset": "TACO_crops",
            "layer": "training_pixels",
            "path": row["source_path"],
            "file_sha256": row["sha256"],
            "class_name": row["proposed_class"],
            "apply_exif": False,
            "pixel_relation": row["pixel_relation"],
            "review_id": review_id,
            "parent_source": meta["source_path"],
        })
        included_sources.add(meta["source_path"])
    sources = {}
    for meta in crop_rows:
        source_path = meta["source_path"]
        sources.setdefault(source_path, {
            "dataset": "TACO_exif_sources",
            "layer": "source_only",
            "path": source_path,
            "file_sha256": None,
            "class_name": "",
            "apply_exif": True,
            "image_id": meta["image_id"],
            "produced_included_crop": source_path in included_sources,
        })
    if len(sources) != 1483:
        raise RuntimeError(f"TACO source photographs {len(sources)} != 1483")
    extra = {
        "included_crop_source_photographs": len(included_sources),
        "source_photographs_without_included_crop": len(sources) - len(included_sources),
    }
    return crops, list(sources.values()), dict(relations), extra


def realwaste_rows() -> list[dict]:
    rows = [
        {
            "dataset": "RealWaste",
            "layer": "inherited_training_pixels",
            "path": row["relative_path"],
            "file_sha256": row["sha256"],
            "class_name": row["class_name"],
            "apply_exif": False,
        }
        for row in read_csv(EXP007_MANIFEST)
        if row["source"] == "RealWaste"
    ]
    if len(rows) != 3587:
        raise RuntimeError(f"RealWaste membership {len(rows)} != 3587")
    return rows


def trashnet_val_rows() -> list[dict]:
    rows = []
    for path in read_lines(VAL_SPLIT):
        rows.append({
            "dataset": "TrashNet_val",
            "layer": "checkpoint_selection_pixels",
            "path": path,
            "file_sha256": None,
            "class_name": path.split("/")[2],
            "apply_exif": False,
        })
    if len(rows) != 492:
        raise RuntimeError(f"Validation membership {len(rows)} != 492")
    return rows


def build_universe() -> dict:
    proposed = proposed_exp011_rows()
    crops, sources, relations, taco_source_extra = taco_included_and_sources()
    realwaste = realwaste_rows()
    val = trashnet_val_rows()
    train_split = set(read_lines(TRAIN_SPLIT))
    by_source = {"TrashNet_train": [], "TACO_crops": [], "Household": [], "Garbage_v2": []}
    for row in proposed:
        source = row["source"]
        if source == "TrashNet":
            key = "TrashNet_train"
            if row["relative_path"] not in train_split:
                raise RuntimeError("TrashNet training row is not in the frozen train split")
        elif source == "TACO":
            key = "TACO_crops"
        elif source == "Household":
            key = "Household"
        elif source == "Garbage v2":
            key = "Garbage_v2"
        else:
            raise RuntimeError(f"Unexpected source {source}")
        by_source[key].append({
            "dataset": key,
            "layer": "training_pixels",
            "path": row["relative_path"],
            "file_sha256": row.get("sha256"),
            "class_name": row["class_name"],
            "apply_exif": False,
        })
    if len(by_source["TrashNet_train"]) != 2016:
        raise RuntimeError("Frozen TrashNet training is not 2,016")
    if len(by_source["TACO_crops"]) != 3652:
        raise RuntimeError("Proposed TACO crops are not 3,652")
    if len(by_source["Household"]) != 5657:
        raise RuntimeError("Household membership is not 5,657")
    if len(by_source["Garbage_v2"]) != 5213:
        raise RuntimeError("Garbage v2 membership is not 5,213")
    crop_paths = {item["path"] for item in crops}
    proposed_taco = {item["path"] for item in by_source["TACO_crops"]}
    if crop_paths != proposed_taco:
        raise RuntimeError("Proposed TACO crop paths do not match the 3,652 included crops")

    members = (
        by_source["TrashNet_train"]
        + val
        + by_source["TACO_crops"]
        + by_source["Household"]
        + by_source["Garbage_v2"]
        + realwaste
        + sources
    )
    for item in members:
        guard(PROJECT_ROOT / item["path"] if not str(item["path"]).startswith("/") else item["path"])
    return {
        "counts": {
            "TrashNet_train": 2016,
            "TrashNet_val": 492,
            "TACO_crops": 3652,
            "TACO_exif_sources": 1483,
            "TACO_sources_with_included_crop": taco_source_extra["included_crop_source_photographs"],
            "TACO_sources_without_included_crop": taco_source_extra["source_photographs_without_included_crop"],
            "Household": 5657,
            "Garbage_v2": 5213,
            "RealWaste_inherited": 3587,
            "training_pixel_files": 2016 + 3652 + 5657 + 5213 + 3587,
            "checkpoint_selection_files": 492,
            "source_only_files": 1483,
            "comparison_records": len(members),
        },
        "taco_pixel_relation": relations,
        "members": members,
        "inference_only_exposure": {
            "EXP-009": ["TrashNet", "TACO", "RealWaste", "Household"],
            "EXP-010": ["TrashNet", "TACO", "RealWaste", "Household"],
        },
    }


def fill_missing_file_hashes(members: list[dict], limit: int | None = None) -> list[dict]:
    filled = 0
    for item in members:
        if item["file_sha256"]:
            continue
        item["file_sha256"] = sha256_file(PROJECT_ROOT / item["path"])
        filled += 1
        if limit is not None and filled >= limit:
            break
    return members
