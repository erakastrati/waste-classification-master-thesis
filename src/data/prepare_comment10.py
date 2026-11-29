"""Build the Comment 10 corrected prepared datasets.

Writes only under data/comment10_corrected/ and
results/retraining_2026/audit/comment10_implementation/.

Does not modify source datasets, historical prepared folders, TrashNet
manifests, checkpoints, or training scripts.

Garbage images are copied only when all of these are true:
438 exact SHA-256 validation copies, 11 confirmed same-source
validation images, 1,776 exact SHA-256 training copies, and the
approved semantic exclusions. Any other count stops the Garbage copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "comment10_corrected"
AUDIT = ROOT / "results" / "retraining_2026" / "audit" / "comment10_implementation"
MANIFEST_DIR = ROOT / "results" / "retraining_2026" / "manifests" / "trashnet_seed42_dedup"

TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5"
EXPECTED_EXACT_VAL_DUPLICATES = 438
EXPECTED_SAME_SOURCE_VAL = 11
EXPECTED_TRAIN_DUPLICATES = 1776
EXPECTED_GARBAGE_EXCLUSIONS = {
    "approved_exclude_biological": 699,
    "approved_exclude_battery": 756,
    "approved_exclude_apparel": 3341,
    "duplicate_validation_copy": 438,
    "duplicate_validation_same_source": 11,
    "duplicate_training_copy": 1776,
}

MIN_SIZE = 48
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

CURRENT = {
    "Corrugated carton": "cardboard", "Other carton": "cardboard", "Meal carton": "cardboard",
    "Drink carton": "cardboard", "Egg carton": "cardboard", "Pizza box": "cardboard",
    "Toilet tube": "cardboard", "Paper bag": "cardboard", "Plastified paper bag": "cardboard",
    "Glass bottle": "glass", "Broken glass": "glass", "Glass cup": "glass", "Glass jar": "glass",
    "Drink can": "metal", "Food Can": "metal", "Aerosol": "metal", "Metal bottle cap": "metal",
    "Pop tab": "metal", "Metal lid": "metal", "Scrap metal": "metal", "Aluminium foil": "metal",
    "Aluminium blister pack": "metal",
    "Normal paper": "paper", "Magazine paper": "paper", "Tissues": "paper",
    "Wrapping paper": "paper", "Paper cup": "paper", "Paper straw": "paper",
    "Clear plastic bottle": "plastic", "Other plastic bottle": "plastic", "Plastic film": "plastic",
    "Plastic bottle cap": "plastic", "Plastic lid": "plastic", "Disposable plastic cup": "plastic",
    "Foam cup": "plastic", "Other plastic cup": "plastic", "Styrofoam piece": "plastic",
    "Plastic straw": "plastic", "Single-use carrier bag": "plastic", "Polypropylene bag": "plastic",
    "Garbage bag": "plastic", "Crisp packet": "plastic", "Other plastic wrapper": "plastic",
    "Plastic glooves": "plastic", "Other plastic": "plastic", "Six pack rings": "plastic",
    "Spread tub": "plastic", "Tupperware": "plastic", "Disposable food container": "plastic",
    "Foam food container": "plastic", "Other plastic container": "plastic", "Plastic utensils": "plastic",
    "Squeezable tube": "plastic", "Carded blister pack": "plastic",
    "Cigarette": "trash", "Unlabeled litter": "trash", "Rope & strings": "trash",
    "Shoe": "trash", "Food waste": "trash", "Battery": "trash",
}

CATEGORY_EXCLUDE = {
    "Food waste": "approved_exclude_food_waste",
    "Battery": "approved_exclude_battery",
    "Shoe": "approved_exclude_shoe",
    "Drink carton": "approved_exclude_drink_carton",
    "Cigarette": "exclude_cigarette",
    "Unlabeled litter": "exclude_unlabeled_litter",
    "Rope & strings": "exclude_rope",
    "Polypropylene bag": "exclude_polypropylene_sack",
    "Aluminium blister pack": "exclude_blister",
    "Carded blister pack": "exclude_blister",
    "Other plastic": "exclude_other_plastic",
}

REMAP_RULE = {
    "Plastic film": "remap_wrapper_or_film",
    "Other plastic wrapper": "remap_wrapper_or_film",
    "Crisp packet": "remap_wrapper_or_film",
    "Single-use carrier bag": "remap_bag",
    "Garbage bag": "remap_bag",
    "Paper bag": "remap_paper_bag",
    "Styrofoam piece": "remap_foam",
    "Foam food container": "remap_foam",
    "Tissues": "remap_tissue",
    "Disposable plastic cup": "remap_cup",
    "Other plastic cup": "remap_cup",
    "Paper cup": "remap_cup",
    "Squeezable tube": "remap_tube",
}

FOAM_CUP_KEEP = {
    ("batch_1/000064.JPG", 196),
    ("batch_1/000100.JPG", 197),
    ("batch_15/000032.jpg", 2055),
    ("batch_15/000073.jpg", 2166),
    ("batch_5/000118.JPG", 3028),
    ("batch_7/000066.JPG", 3814),
}
FOAM_CUP_DROP = {
    ("batch_13/000059.jpg", 1627),
    ("batch_13/000059.jpg", 1628),
    ("batch_12/000019.jpg", 960),
    ("batch_14/000098.jpg", 1877),
    ("batch_15/000000.jpg", 1880),
    ("batch_15/000000.jpg", 1881),
    ("batch_7/000044.JPG", 3733),
}
TUBE_DROP = {
    ("batch_5/000105.JPG", 2994),
    ("batch_8/000001.jpg", 4043),
}

HH_MAP = {
    "cardboard_boxes": "cardboard", "cardboard_packaging": "cardboard",
    "glass_beverage_bottles": "glass", "glass_cosmetic_containers": "glass", "glass_food_jars": "glass",
    "aerosol_cans": "metal", "aluminum_food_cans": "metal", "aluminum_soda_cans": "metal", "steel_food_cans": "metal",
    "magazines": "paper", "newspaper": "paper", "office_paper": "paper",
    "disposable_plastic_cutlery": "plastic", "plastic_cup_lids": "plastic",
    "plastic_detergent_bottles": "plastic", "plastic_food_containers": "plastic",
    "plastic_shopping_bags": "plastic", "plastic_soda_bottles": "plastic", "plastic_straws": "plastic",
    "plastic_trash_bags": "plastic", "plastic_water_bottles": "plastic",
    "styrofoam_cups": "plastic", "styrofoam_food_containers": "plastic", "paper_cups": "plastic",
    "clothing": "trash", "coffee_grounds": "trash", "eggshells": "trash",
    "food_waste": "trash", "shoes": "trash", "tea_bags": "trash",
}
HH_EXCLUDE = {
    "coffee_grounds": "approved_exclude_household_organic",
    "eggshells": "approved_exclude_household_organic",
    "food_waste": "approved_exclude_household_organic",
    "tea_bags": "approved_exclude_household_organic",
    "clothing": "approved_exclude_apparel",
    "shoes": "approved_exclude_apparel",
    "paper_cups": "exclude_catalog_paper_cups",
    "styrofoam_cups": "exclude_catalog_foam",
    "styrofoam_food_containers": "exclude_catalog_foam",
    "plastic_shopping_bags": "exclude_catalog_bags",
    "plastic_trash_bags": "exclude_catalog_bags",
}
RW_MAP = {
    "Cardboard": "cardboard", "Glass": "glass", "Metal": "metal", "Paper": "paper",
    "Plastic": "plastic", "Miscellaneous Trash": "trash", "Textile Trash": "trash",
}
GB_EXCLUDE = {
    "biological": "approved_exclude_biological",
    "battery": "approved_exclude_battery",
    "clothes": "approved_exclude_apparel",
    "shoes": "approved_exclude_apparel",
}
# Verified in validation_near_copies/. Each Garbage file is the same
# photograph as the approved validation image and is not byte-identical to it.
CONFIRMED_VALIDATION_SAME_SOURCE = {
    "data/garbage-v2/original/glass/glass_1516.jpg": "data/trashNet-dataset/glass/glass130.jpg",
    "data/garbage-v2/original/glass/glass_1658.jpg": "data/trashNet-dataset/glass/glass146.jpg",
    "data/garbage-v2/original/glass/glass_456.jpg": "data/trashNet-dataset/glass/glass172.jpg",
    "data/garbage-v2/original/glass/glass_203.jpg": "data/trashNet-dataset/glass/glass359.jpg",
    "data/garbage-v2/original/glass/glass_1657.jpg": "data/trashNet-dataset/glass/glass490.jpg",
    "data/garbage-v2/original/glass/glass_1334.jpg": "data/trashNet-dataset/glass/glass50.jpg",
    "data/garbage-v2/original/glass/glass_1180.jpg": "data/trashNet-dataset/glass/glass500.jpg",
    "data/garbage-v2/original/glass/glass_1372.jpg": "data/trashNet-dataset/glass/glass87.jpg",
    "data/garbage-v2/original/paper/paper_518.jpg": "data/trashNet-dataset/paper/paper180.jpg",
    "data/garbage-v2/original/paper/paper_706.jpg": "data/trashNet-dataset/paper/paper185.jpg",
    "data/garbage-v2/original/paper/paper_583.jpg": "data/trashNet-dataset/paper/paper214.jpg",
}
SAME_SOURCE_SIBLING = {
    "data/garbage-v2/original/paper/paper_518.jpg": "data/trashNet-dataset/paper/paper284.jpg",
    "data/garbage-v2/original/paper/paper_706.jpg": "data/trashNet-dataset/paper/paper390.jpg",
}
SAME_SOURCE_EVIDENCE = "results/retraining_2026/audit/comment10_implementation/validation_near_copies/verification_report.md"

EXPECTED = {
    "taco": {"cardboard": 198, "glass": 163, "metal": 455, "paper": 105, "plastic": 747, "trash": 1159},
    "realwaste": {"cardboard": 461, "glass": 420, "metal": 790, "paper": 500, "plastic": 921, "trash": 495},
    "household": {"cardboard": 500, "glass": 750, "metal": 1000, "paper": 750, "plastic": 1750, "trash": 0},
    "garbage_v2": {"cardboard": 1024, "glass": 1367, "metal": 532, "paper": 767, "plastic": 1146, "trash": 402},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_manifests_unchanged() -> None:
    train = MANIFEST_DIR / "train.txt"
    val = MANIFEST_DIR / "val.txt"
    if sha256_file(train) != TRAIN_SHA or sha256_file(val) != VAL_SHA:
        raise SystemExit("Approved TrashNet manifests changed. Aborting.")
    train_lines = [ln.strip() for ln in train.read_text().splitlines() if ln.strip()]
    val_lines = [ln.strip() for ln in val.read_text().splitlines() if ln.strip()]
    if len(train_lines) != 2016 or len(val_lines) != 501:
        raise SystemExit("Approved TrashNet manifest counts changed. Aborting.")
    if set(train_lines) & set(val_lines):
        raise SystemExit("Approved TrashNet manifests overlap. Aborting.")


def list_images(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS),
        key=lambda p: p.name,
    )


def taco_rows() -> list[dict]:
    ann_path = ROOT / "data" / "taco-dataset" / "data" / "annotations.json"
    img_root = ROOT / "data" / "taco-dataset" / "data"
    data = json.loads(ann_path.read_text())
    cat_name = {c["id"]: c["name"] for c in data["categories"]}
    img_info = {img["id"]: img for img in data["images"]}
    if set(cat_name.values()) != set(CURRENT):
        raise SystemExit("TACO category names do not match the mapping table.")

    pending = defaultdict(list)
    for ann in data["annotations"]:
        name = cat_name.get(ann["category_id"], "")
        if name not in CURRENT:
            continue
        info = img_info.get(ann["image_id"])
        if info is None:
            continue
        x, y, w, h = [int(v) for v in ann["bbox"]]
        if w < MIN_SIZE or h < MIN_SIZE:
            continue
        pending[info["file_name"]].append({
            "annotation_id": ann["id"],
            "image_id": ann["image_id"],
            "file_name": info["file_name"],
            "category": name,
            "bbox": [x, y, w, h],
        })

    rows = []
    seen_keep = set()
    seen_drop = set()
    seen_tube = set()
    for file_name, items in pending.items():
        path = img_root / file_name
        if not path.exists():
            raise SystemExit(f"Missing TACO image {file_name}")
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
            iw, ih = rgb.size
        for item in items:
            x, y, w, h = item["bbox"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(iw, x + w), min(ih, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            key = (file_name, item["annotation_id"])
            current = CURRENT[item["category"]]
            if item["category"] == "Foam cup":
                if key in FOAM_CUP_KEEP:
                    target, rule, reason = "trash", "REMAP", "remap_verified_foam_cup"
                    seen_keep.add(key)
                elif key in FOAM_CUP_DROP:
                    target, rule, reason = None, "EXCLUDE", "exclude_foam_cup_incorrect"
                    seen_drop.add(key)
                else:
                    raise SystemExit(f"Unlisted foam-cup crop {key}")
            elif item["category"] == "Squeezable tube" and key in TUBE_DROP:
                target, rule, reason = None, "EXCLUDE", "exclude_tube_fragment"
                seen_tube.add(key)
            elif item["category"] in CATEGORY_EXCLUDE:
                target, rule, reason = None, "EXCLUDE", CATEGORY_EXCLUDE[item["category"]]
            elif item["category"] in REMAP_RULE:
                target, rule, reason = "trash", "REMAP", REMAP_RULE[item["category"]]
            else:
                target, rule, reason = current, "KEEP", "keep_material"
            stem = Path(file_name).stem
            batch = Path(file_name).parent.name
            out_name = f"{item['annotation_id']:06d}__{batch}__{stem}.jpg"
            rows.append({
                "dataset": "taco",
                "source_path": str(path.relative_to(ROOT)),
                "source_filename": Path(file_name).name,
                "original_category": item["category"],
                "annotation_id": item["annotation_id"],
                "image_id": item["image_id"],
                "bbox": [x1, y1, x2, y2],
                "mapping_rule": rule,
                "rule_id": reason,
                "final_target": target,
                "exclusion_reason": None if target else reason,
                "duplicate_status": "none",
                "output_name": None if target is None else f"{target}/{out_name}",
            })
    if seen_keep != FOAM_CUP_KEEP or seen_drop != FOAM_CUP_DROP or seen_tube != TUBE_DROP:
        raise SystemExit(
            f"Crop keys missing keep={FOAM_CUP_KEEP-seen_keep} drop={FOAM_CUP_DROP-seen_drop} tube={TUBE_DROP-seen_tube}"
        )
    return rows


def folder_rows(dataset: str, root: Path, mapping: dict, exclude: dict) -> list[dict]:
    rows = []
    for category, current in mapping.items():
        folder = root / category
        if dataset == "household":
            folder = root / category / "real_world"
        if not folder.is_dir():
            raise SystemExit(f"Missing {dataset} folder {folder}")
        for path in list_images(folder):
            excluded = category in exclude
            target = None if excluded else current
            reason = exclude.get(category)
            rows.append({
                "dataset": dataset,
                "source_path": str(path.relative_to(ROOT)),
                "source_filename": path.name,
                "original_category": category,
                "annotation_id": None,
                "mapping_rule": "EXCLUDE" if excluded else "KEEP",
                "rule_id": reason or "keep_material",
                "final_target": target,
                "exclusion_reason": reason,
                "duplicate_status": "none",
                "output_name": None if target is None else f"{target}/{category}__{path.name}",
            })
    return rows


def garbage_rows() -> tuple[list[dict], dict]:
    original = ROOT / "data" / "garbage-v2" / "original"
    train_lines = [ln.strip() for ln in (MANIFEST_DIR / "train.txt").read_text().splitlines() if ln.strip()]
    val_lines = [ln.strip() for ln in (MANIFEST_DIR / "val.txt").read_text().splitlines() if ln.strip()]
    train_hash = {}
    val_hash = {}
    for rel in train_lines:
        train_hash.setdefault(sha256_file(ROOT / rel), []).append(rel)
    for rel in val_lines:
        val_hash.setdefault(sha256_file(ROOT / rel), []).append(rel)

    val_members = set(val_lines)
    train_members = set(train_lines)
    for garbage_rel, val_rel in CONFIRMED_VALIDATION_SAME_SOURCE.items():
        if val_rel not in val_members or val_rel in train_members:
            raise SystemExit(f"Same-source validation path is not an approved validation image: {val_rel}")
        if not (ROOT / garbage_rel).is_file():
            raise SystemExit(f"Confirmed same-source Garbage file is missing: {garbage_rel}")
    for garbage_rel, sibling in SAME_SOURCE_SIBLING.items():
        if sibling in val_members or sibling in train_members:
            raise SystemExit(f"Excluded sibling is inside the approved split: {sibling}")

    rows = []
    val_garbage = []
    train_garbage = []
    same_source = []
    both = []
    seen_same = set()
    for class_dir in sorted(p for p in original.iterdir() if p.is_dir()):
        for path in list_images(class_dir):
            rel = str(path.relative_to(ROOT))
            digest = sha256_file(path)
            val_hits = val_hash.get(digest, [])
            train_hits = train_hash.get(digest, [])
            confirmed = CONFIRMED_VALIDATION_SAME_SOURCE.get(rel)
            if val_hits and train_hits:
                status = "validation_and_training_copy"
                both.append(rel)
            elif val_hits:
                status = "validation_copy"
                val_garbage.append({
                    "garbage_path": rel,
                    "trashnet_paths": val_hits,
                    "sha256": digest,
                })
            elif train_hits:
                status = "training_copy"
                train_garbage.append({
                    "garbage_path": rel,
                    "trashnet_paths": train_hits,
                    "sha256": digest,
                })
            else:
                status = "none"
            if confirmed and status != "none":
                raise SystemExit(f"Confirmed same-source file is also an exact manifest copy: {rel}")
            semantic = GB_EXCLUDE.get(class_dir.name)
            sibling = SAME_SOURCE_SIBLING.get(rel)
            if semantic:
                target, rule, reason = None, "EXCLUDE", semantic
                matched = val_hits or train_hits
            elif status == "validation_copy":
                target, rule, reason = None, "EXCLUDE", "duplicate_validation_copy"
                matched = val_hits
            elif confirmed:
                validation_sha = sha256_file(ROOT / confirmed)
                if digest == validation_sha:
                    raise SystemExit(f"Same-source file is byte-identical to its validation image: {rel}")
                sibling_sha = sha256_file(ROOT / sibling) if sibling else None
                if sibling and sibling_sha != digest:
                    raise SystemExit(f"Same-source sibling is not byte-identical: {rel}")
                target, rule, reason = None, "EXCLUDE", "duplicate_validation_same_source"
                status = "validation_same_source"
                matched = [confirmed]
                seen_same.add(rel)
                same_source.append({
                    "garbage_path": rel,
                    "approved_validation_path": confirmed,
                    "garbage_sha256": digest,
                    "validation_sha256": validation_sha,
                    "same_sha256": False,
                    "byte_identical_excluded_sibling": sibling,
                    "sibling_sha256": sibling_sha,
                    "evidence": SAME_SOURCE_EVIDENCE,
                })
            elif status == "training_copy":
                target, rule, reason = None, "EXCLUDE", "duplicate_training_copy"
                matched = train_hits
            elif status == "validation_and_training_copy":
                target, rule, reason = None, "EXCLUDE", "duplicate_validation_and_training_copy"
                matched = val_hits + train_hits
            else:
                target, rule, reason = class_dir.name, "KEEP", "keep_folder_label"
                matched = []
            rows.append({
                "dataset": "garbage_v2",
                "source_path": rel,
                "source_filename": path.name,
                "original_category": class_dir.name,
                "annotation_id": None,
                "mapping_rule": rule,
                "rule_id": reason,
                "final_target": target,
                "exclusion_reason": None if target else reason,
                "duplicate_status": status,
                "sha256": digest,
                "matched_trashnet_paths": matched,
                "same_source_validation_path": confirmed,
                "byte_identical_excluded_sibling": sibling,
                "same_source_evidence": SAME_SOURCE_EVIDENCE if confirmed else None,
                "output_name": None if target is None else f"{target}/{class_dir.name}__{path.name}",
            })
    if seen_same != set(CONFIRMED_VALIDATION_SAME_SOURCE):
        missing = set(CONFIRMED_VALIDATION_SAME_SOURCE) - seen_same
        raise SystemExit(f"Confirmed same-source files were not applied: {sorted(missing)}")
    summary = {
        "method": "exact SHA-256 of file bytes; 11 same-source files recorded separately",
        "validation_duplicate_files": len(val_garbage),
        "validation_same_source_files": len(same_source),
        "training_duplicate_files": len(train_garbage),
        "files_matching_both_splits": len(both),
        "unique_validation_manifest_paths": len({p for item in val_garbage for p in item["trashnet_paths"]}),
        "unique_training_manifest_paths": len({p for item in train_garbage for p in item["trashnet_paths"]}),
        "expected_exact_validation_duplicates": EXPECTED_EXACT_VAL_DUPLICATES,
        "expected_same_source_validation": EXPECTED_SAME_SOURCE_VAL,
        "expected_training_duplicates": EXPECTED_TRAIN_DUPLICATES,
        "validation_matches": val_garbage,
        "training_matches": train_garbage,
        "validation_same_source": same_source,
        "both_split_paths": both,
    }
    return rows, summary


def counts_of(rows: list[dict]) -> dict:
    counts = Counter(row["final_target"] for row in rows if row["final_target"])
    return {label: counts[label] for label in CLASSES}


def assert_counts(name: str, rows: list[dict]) -> None:
    got = counts_of(rows)
    if got != EXPECTED[name] or sum(got.values()) != sum(EXPECTED[name].values()):
        raise SystemExit(f"{name} count mismatch: {got} expected {EXPECTED[name]}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            public = {k: v for k, v in row.items() if not k.startswith("_")}
            handle.write(json.dumps(public, sort_keys=True) + "\n")


def write_taco(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        if row["final_target"] is not None:
            grouped[row["source_path"]].append(row)
    for source_rel, items in grouped.items():
        with Image.open(ROOT / source_rel) as opened:
            img = opened.convert("RGB")
            for row in items:
                dest = OUT / "taco" / row["output_name"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.crop(tuple(row["bbox"])).save(dest, "JPEG", quality=90)


def write_copies(dataset: str, rows: list[dict]) -> None:
    for row in rows:
        if row["final_target"] is None:
            continue
        dest = OUT / dataset / row["output_name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / row["source_path"], dest)


def directory_counts(dataset: str) -> dict:
    found = Counter()
    root = OUT / dataset
    if root.exists():
        for label in CLASSES:
            folder = root / label
            if folder.is_dir():
                found[label] = sum(1 for path in folder.iterdir() if path.is_file())
    return {label: found[label] for label in CLASSES}


def garbage_policy_ok(summary: dict) -> bool:
    return (
        summary["validation_duplicate_files"] == EXPECTED_EXACT_VAL_DUPLICATES
        and summary["validation_same_source_files"] == EXPECTED_SAME_SOURCE_VAL
        and summary["training_duplicate_files"] == EXPECTED_TRAIN_DUPLICATES
        and summary["files_matching_both_splits"] == 0
    )


def assert_garbage_exclusions(rows: list[dict]) -> None:
    found = Counter(row["exclusion_reason"] for row in rows if row["exclusion_reason"])
    if dict(found) != EXPECTED_GARBAGE_EXCLUSIONS:
        raise SystemExit(f"Garbage exclusion mismatch: {dict(found)}")
    overlap = [
        row["source_path"] for row in rows
        if row["exclusion_reason"] and row["exclusion_reason"].startswith("approved_")
        and row["duplicate_status"] != "none"
    ]
    if overlap:
        raise SystemExit(f"Semantic exclusions overlap duplicate removals: {len(overlap)}")


def verify_written_garbage(rows: list[dict]) -> None:
    written = directory_counts("garbage_v2")
    if written != EXPECTED["garbage_v2"]:
        raise SystemExit(f"Written garbage counts {written} != {EXPECTED['garbage_v2']}")
    by_output = {row["output_name"]: row for row in rows if row["final_target"]}
    if len(by_output) != sum(written.values()):
        raise SystemExit("Kept Garbage provenance rows do not match the written file count.")
    train_hash = {}
    val_hash = {}
    for rel in (MANIFEST_DIR / "train.txt").read_text().splitlines():
        rel = rel.strip()
        if rel:
            train_hash.setdefault(sha256_file(ROOT / rel), []).append(rel)
    for rel in (MANIFEST_DIR / "val.txt").read_text().splitlines():
        rel = rel.strip()
        if rel:
            val_hash.setdefault(sha256_file(ROOT / rel), []).append(rel)
    blocked = {
        row["sha256"] for row in rows
        if row["duplicate_status"] in {"validation_copy", "training_copy", "validation_same_source"}
    }
    root = OUT / "garbage_v2"
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        row = by_output.get(rel)
        if row is None:
            raise SystemExit(f"Unexpected file in corrected Garbage set: {rel}")
        digest = sha256_file(path)
        if digest != row["sha256"]:
            raise SystemExit(f"Copied bytes differ from the source record: {rel}")
        if digest in val_hash or digest in train_hash or digest in blocked:
            raise SystemExit(f"Excluded duplicate remains in corrected Garbage set: {rel}")
    same_outputs = {
        f"{Path(src).parent.name}/{Path(src).parent.name}__{Path(src).name}"
        for src in CONFIRMED_VALIDATION_SAME_SOURCE
    }
    present = set(by_output) & same_outputs
    if present:
        raise SystemExit(f"Confirmed same-source files were written: {sorted(present)}")


def replace_garbage_provenance(garbage: list[dict]) -> None:
    path = AUDIT / "provenance.jsonl"
    kept = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if json.loads(line)["dataset"] == "garbage_v2":
            continue
        kept.append(line)
    if len(kept) != 15006:
        raise SystemExit(f"Non-Garbage provenance rows changed: {len(kept)}")
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for line in kept:
            handle.write(line + "\n")
        for row in garbage:
            public = {k: v for k, v in row.items() if not k.startswith("_")}
            handle.write(json.dumps(public, sort_keys=True) + "\n")
    os.replace(temporary, path)


def record_garbage_audit(garbage: list[dict], duplicate_summary: dict, implemented: bool) -> None:
    public = {
        k: v for k, v in duplicate_summary.items()
        if k not in {"validation_matches", "training_matches", "validation_same_source"}
    }
    public["validation_matches"] = duplicate_summary["validation_matches"]
    public["training_matches"] = duplicate_summary["training_matches"]
    (AUDIT / "garbage_sha256_duplicates.json").write_text(json.dumps(public, indent=2))
    (AUDIT / "garbage_validation_same_source.json").write_text(
        json.dumps(duplicate_summary["validation_same_source"], indent=2)
    )
    summary_path = AUDIT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({
        "output_root": str(OUT.relative_to(ROOT)),
        "garbage_v2": counts_of(garbage) if implemented else None,
        "garbage_implemented": implemented,
        "garbage_exact_validation_duplicates": duplicate_summary["validation_duplicate_files"],
        "garbage_validation_same_source": duplicate_summary["validation_same_source_files"],
        "garbage_exact_training_duplicates": duplicate_summary["training_duplicate_files"],
        "garbage_stop_reason": None if implemented else "garbage_duplicate_policy_mismatch",
        "trashnet_train_sha256": TRAIN_SHA,
        "trashnet_val_sha256": VAL_SHA,
        "trashnet_train_n": 2016,
        "trashnet_val_n": 501,
        "trashnet_overlap": 0,
    })
    exclusions = summary.get("exclusions", {})
    exclusions["garbage_v2"] = dict(Counter(row["exclusion_reason"] for row in garbage if row["exclusion_reason"]))
    summary["exclusions"] = exclusions
    written = {dataset: directory_counts(dataset) for dataset in ("taco", "realwaste", "household", "garbage_v2")}
    summary["written_counts"] = written
    summary["garbage_v2_written_counts"] = written["garbage_v2"] if implemented else None
    summary_path.write_text(json.dumps(summary, indent=2))


def prepare_garbage(update_existing_provenance: bool) -> None:
    print("Hashing Garbage v2 against the approved manifests...")
    garbage, duplicate_summary = garbage_rows()
    print(f"Exact validation duplicates: {duplicate_summary['validation_duplicate_files']}")
    print(f"Confirmed same-source validation images: {duplicate_summary['validation_same_source_files']}")
    print(f"Exact training duplicates: {duplicate_summary['training_duplicate_files']}")
    if not garbage_policy_ok(duplicate_summary):
        for row in garbage:
            row["implemented"] = False
            row["output_name"] = None
        record_garbage_audit(garbage, duplicate_summary, implemented=False)
        raise SystemExit(
            "STOP: Garbage duplicate counts differ from 438 exact validation, "
            "11 same-source validation, and 1,776 exact training. No Garbage images were written."
        )
    assert_garbage_exclusions(garbage)
    assert_counts("garbage_v2", garbage)
    if (OUT / "garbage_v2").exists():
        raise SystemExit("Corrected Garbage directory already exists. Aborting.")
    print("Writing corrected Garbage images...")
    write_copies("garbage_v2", garbage)
    try:
        verify_written_garbage(garbage)
    except SystemExit:
        shutil.rmtree(OUT / "garbage_v2")
        raise
    for row in garbage:
        row["implemented"] = True
    if update_existing_provenance:
        replace_garbage_provenance(garbage)
    record_garbage_audit(garbage, duplicate_summary, implemented=True)
    print("Corrected Garbage counts:", directory_counts("garbage_v2"))


def main() -> None:
    if "real_test_dataset" in str(OUT):
        raise SystemExit("Refusing to use the held-out dataset.")
    assert_manifests_unchanged()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if (OUT / "garbage_v2").exists():
            raise SystemExit(f"{OUT / 'garbage_v2'} already exists. Aborting so it is not overwritten.")
        for dataset in ("taco", "realwaste", "household"):
            found = directory_counts(dataset)
            if found != EXPECTED[dataset]:
                raise SystemExit(f"Existing {dataset} counts {found} != {EXPECTED[dataset]}")
        prepare_garbage(update_existing_provenance=True)
    else:
        raise SystemExit(
            f"{OUT} is missing. Refusing to rebuild TACO, RealWaste, and Household during Garbage preparation."
        )
    assert_manifests_unchanged()


if __name__ == "__main__":
    main()
