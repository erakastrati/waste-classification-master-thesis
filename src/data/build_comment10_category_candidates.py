"""Isolated Comment 10 category-policy candidates.

Reads the verified orientation-corrected TACO manifest and the original
RealWaste, Household, and Garbage v2 source folders. Writes manifests and
relative symlinks under a new results directory.

Does not import the historical prepare modules. Does not write under data/.
Does not open the held-out real-world test set. Does not remove individual
crops, calculate class weights, or freeze a training manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "comment10_category_policy_2026_11_26"
)
TACO_CANDIDATE = ROOT / (
    "results/retraining_2026/candidate_datasets/"
    "taco_display_coordinates_2026_11_26"
)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FORBIDDEN_PARTS = ("real_test_dataset", "old_real_test_dataset")

TACO_EXCLUDE = {
    "Food waste": "organic_waste",
    "Battery": "battery",
    "Shoe": "apparel",
}

REALWASTE_MAP = {
    "Cardboard": ("cardboard", "include", ""),
    "Glass": ("glass", "include", ""),
    "Metal": ("metal", "include", ""),
    "Paper": ("paper", "include", ""),
    "Plastic": ("plastic", "include", ""),
    "Miscellaneous Trash": ("trash", "include", ""),
    "Textile Trash": ("", "exclude", "apparel"),
}

HOUSEHOLD_MAP = {
    "cardboard_boxes": ("cardboard", "include", ""),
    "cardboard_packaging": ("cardboard", "include", ""),
    "glass_beverage_bottles": ("glass", "include", ""),
    "glass_cosmetic_containers": ("glass", "include", ""),
    "glass_food_jars": ("glass", "include", ""),
    "aerosol_cans": ("metal", "include", ""),
    "aluminum_food_cans": ("metal", "include", ""),
    "aluminum_soda_cans": ("metal", "include", ""),
    "steel_food_cans": ("metal", "include", ""),
    "magazines": ("paper", "include", ""),
    "newspaper": ("paper", "include", ""),
    "office_paper": ("paper", "include", ""),
    "disposable_plastic_cutlery": ("plastic", "include", ""),
    "plastic_cup_lids": ("plastic", "include", ""),
    "plastic_detergent_bottles": ("plastic", "include", ""),
    "plastic_food_containers": ("plastic", "include", ""),
    "plastic_shopping_bags": ("plastic", "include", ""),
    "plastic_soda_bottles": ("plastic", "include", ""),
    "plastic_straws": ("plastic", "include", ""),
    "plastic_trash_bags": ("plastic", "include", ""),
    "plastic_water_bottles": ("plastic", "include", ""),
    "styrofoam_cups": ("plastic", "include", ""),
    "styrofoam_food_containers": ("plastic", "include", ""),
    "paper_cups": ("paper", "include", "align_paper_cups_to_paper"),
    "clothing": ("", "exclude", "apparel"),
    "coffee_grounds": ("", "exclude", "organic_waste"),
    "eggshells": ("", "exclude", "organic_waste"),
    "food_waste": ("", "exclude", "organic_waste"),
    "shoes": ("", "exclude", "apparel"),
    "tea_bags": ("", "exclude", "organic_waste"),
}
HOUSEHOLD_HISTORICAL_TARGET = {
    **{name: target for name, (target, decision, _) in HOUSEHOLD_MAP.items() if decision == "include"},
    "paper_cups": "plastic",
    "clothing": "trash",
    "coffee_grounds": "trash",
    "eggshells": "trash",
    "food_waste": "trash",
    "shoes": "trash",
    "tea_bags": "trash",
}

GARBAGE_MAP = {
    "cardboard": ("cardboard", "include", ""),
    "glass": ("glass", "include", ""),
    "metal": ("metal", "include", ""),
    "paper": ("paper", "include", ""),
    "plastic": ("plastic", "include", ""),
    "trash": ("trash", "include", ""),
    "biological": ("", "exclude", "organic_waste"),
    "battery": ("", "exclude", "battery"),
    "clothes": ("", "exclude", "apparel"),
    "shoes": ("", "exclude", "apparel"),
}

EIGHTEEN = [
    ("taco-i0396-a001419", "correct_region_background", "Foam food container", "plastic", "grass; no food container"),
    ("taco-i0280-a000865", "correct_region_background", "Other plastic", "plastic", "asphalt; no plastic object"),
    ("taco-i0253-a000800", "correct_region_background", "Paper cup", "paper", "gravel; no paper cup"),
    ("taco-i0363-a001278", "correct_region_background", "Plastic film", "plastic", "leaf; no plastic film"),
    ("taco-i0630-a002033", "correct_region_background", "Plastic film", "plastic", "plant stem; no plastic film"),
    ("taco-i1430-a004563", "correct_region_background", "Plastic film", "plastic", "stones; no plastic film"),
    ("taco-i1268-a003934", "correct_region_background", "Styrofoam piece", "plastic", "blue residue on wood; no styrofoam piece"),
    ("taco-i1461-a004644", "correct_region_background", "Tissues", "paper", "brown leaves; no tissue"),
    ("taco-i0689-a002207", "correct_region_wrong_object", "Garbage bag", "plastic", "boxes and papers, not a garbage bag"),
    ("taco-i0112-a000380", "correct_region_wrong_object", "Glass cup", "glass", "printed plastic cups, not glass"),
    ("taco-i0112-a000381", "correct_region_wrong_object", "Glass cup", "glass", "printed plastic cups, not glass"),
    ("taco-i0853-a002639", "correct_region_wrong_object", "Other plastic", "plastic", "tennis ball, not a plastic waste object"),
    ("taco-i0623-a001976", "correct_region_wrong_object", "Other plastic wrapper", "plastic", "cardboard or paper, not a plastic wrapper"),
    ("taco-i0305-a000932", "correct_region_wrong_object", "Plastic film", "plastic", "cigarette carton, not plastic film"),
    ("taco-i0940-a002856", "correct_region_wrong_object", "Styrofoam piece", "plastic", "concrete tray, not styrofoam"),
    ("taco-i0112-a000386", "correct_region_wrong_object", "Tissues", "paper", "pink mat, not tissue"),
    ("taco-i0457-a001617", "correct_region_wrong_object", "Tissues", "paper", "pink patterned material, not tissue"),
    ("taco-i0815-a002552", "correct_region_wrong_object", "Tissues", "paper", "foam or cream with a utensil, not tissue"),
]


def guard(path: Path) -> None:
    text = path.as_posix()
    if any(part in text for part in FORBIDDEN_PARTS):
        raise SystemExit(f"Refusing held-out path: {path}")


def sha256_file(path: Path) -> tuple[str, int]:
    guard(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def file_sha256(path: Path) -> str:
    digest, _ = sha256_file(path)
    return digest


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def count_images(root: Path) -> dict[str, int]:
    guard(root)
    counts = {name: 0 for name in CLASSES}
    if not root.is_dir():
        return counts
    for name in CLASSES:
        folder = root / name
        if not folder.is_dir():
            continue
        counts[name] = sum(
            1
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )
    return counts


def list_images(folder: Path) -> list[Path]:
    guard(folder)
    images = []
    ignored = []
    for path in sorted(folder.iterdir(), key=lambda item: item.name):
        if path.name.startswith("."):
            ignored.append(path.name)
            continue
        if path.suffix.lower() not in IMAGE_EXTS:
            raise SystemExit(f"Unexpected file in {folder}: {path.name}")
        if not path.is_file():
            raise SystemExit(f"Unexpected directory entry in {folder}: {path.name}")
        images.append(path)
    return images


def link_row(dataset: str, source: Path, category: str, proposed: str, decision: str, reason: str, link_name: str) -> dict:
    digest, size = sha256_file(source)
    return {
        "dataset": dataset,
        "source_path": rel(source),
        "sha256": digest,
        "bytes": size,
        "original_category": category,
        "proposed_class": proposed,
        "decision": decision,
        "reason": reason,
        "link_name": link_name if decision == "include" else "",
    }


def materialize(dataset_dir: Path, rows: list[dict]) -> None:
    for class_name in CLASSES:
        (dataset_dir / "links" / class_name).mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row["decision"] != "include":
            continue
        link = dataset_dir / "links" / row["proposed_class"] / row["link_name"]
        target = ROOT / row["source_path"]
        if link.exists() or link.is_symlink():
            raise SystemExit(f"Duplicate link name: {link}")
        link.symlink_to(os.path.relpath(target, link.parent))
        if not link.resolve().is_file():
            raise SystemExit(f"Broken link: {link}")
        guard(link.resolve())


def class_counts(rows: list[dict], decision: str) -> dict[str, int]:
    counts = {name: 0 for name in CLASSES}
    for row in rows:
        if row["decision"] == decision and row["proposed_class"]:
            counts[row["proposed_class"]] += 1
    return counts


def historical_class_counts(rows: list[dict], target_of) -> dict[str, int]:
    counts = {name: 0 for name in CLASSES}
    for row in rows:
        target = target_of(row)
        if target:
            counts[target] += 1
    return counts


FIELDS = [
    "dataset",
    "source_path",
    "sha256",
    "bytes",
    "original_category",
    "proposed_class",
    "decision",
    "reason",
    "link_name",
]


def build_taco() -> list[dict]:
    manifest = TACO_CANDIDATE / "crop_manifest.csv"
    rows = []
    seen = set()
    with manifest.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            category = record["category"]
            review_id = record["review_id"]
            if review_id in seen:
                raise SystemExit(f"Duplicate TACO review id: {review_id}")
            seen.add(review_id)
            source = ROOT / record["output_path"]
            if not source.is_file():
                raise SystemExit(f"Missing corrected crop: {source}")
            digest, size = sha256_file(source)
            if digest != record["jpeg_sha256"]:
                raise SystemExit(f"Corrected crop hash changed: {review_id}")
            if category in TACO_EXCLUDE:
                proposed, decision, reason = "", "exclude", TACO_EXCLUDE[category]
            else:
                proposed = record["mapped_class"]
                if proposed not in CLASSES:
                    raise SystemExit(f"Unmapped TACO category: {category}")
                decision, reason = "include", ""
            rows.append({
                "dataset": "TACO",
                "source_path": record["output_path"],
                "sha256": digest,
                "bytes": size,
                "original_category": category,
                "proposed_class": proposed,
                "decision": decision,
                "reason": reason,
                "link_name": f"{review_id}.jpg" if decision == "include" else "",
                "review_id": review_id,
                "annotation_id": record["annotation_id"],
                "image_id": record["image_id"],
                "pixel_relation": record["pixel_relation"],
                "historical_mapped_class": record["mapped_class"],
            })
    if len(rows) != 3686:
        raise SystemExit(f"Expected 3686 corrected TACO crops, found {len(rows)}")
    return rows


def build_folder_dataset(dataset: str, folders: list[tuple[Path, str]], policy: dict) -> list[dict]:
    present = {category for _, category in folders}
    if present != set(policy):
        missing = sorted(set(policy) - present)
        extra = sorted(present - set(policy))
        raise SystemExit(f"{dataset} folder mismatch missing={missing} extra={extra}")
    rows = []
    for folder, category in folders:
        target, decision, reason = policy[category]
        images = list_images(folder)
        if not images:
            raise SystemExit(f"Empty category folder: {folder}")
        for index, source in enumerate(images):
            suffix = source.suffix.lower()
            link_name = f"{category}__{index:04d}{suffix}"
            row = link_row(dataset, source, category, target, decision, reason, link_name)
            rows.append(row)
    return rows


def category_table(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["original_category"], []).append(row)
    table = []
    for category in sorted(grouped):
        members = grouped[category]
        decision = members[0]["decision"]
        proposed = members[0]["proposed_class"]
        reason = members[0]["reason"]
        if any(item["decision"] != decision or item["reason"] != reason for item in members):
            raise SystemExit(f"Inconsistent policy inside {category}")
        table.append({
            "original_category": category,
            "images": len(members),
            "decision": decision,
            "proposed_class": proposed,
            "reason": reason,
        })
    return table


def trashnet_train_counts() -> dict[str, int]:
    manifest = ROOT / (
        "results/retraining_2026/manifests/"
        "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"
    )
    counts = {name: 0 for name in CLASSES}
    lines = [
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for line in lines:
        guard(Path(line))
        class_name = line.split("/")[2]
        if class_name not in counts:
            raise SystemExit(f"Unexpected TrashNet class in frozen manifest: {line}")
        counts[class_name] += 1
    if len(lines) != 2016 or sum(counts.values()) != 2016:
        raise SystemExit(f"Frozen training manifest is not 2016 images: {len(lines)}")
    return counts


def add_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return {name: left[name] + right[name] for name in CLASSES}


def protected_hashes() -> dict[str, str]:
    paths = [
        ROOT / "src/data/prepare_taco.py",
        ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt",
        ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt",
        TACO_CANDIDATE / "crop_manifest.csv",
    ]
    return {rel(path): file_sha256(path) for path in paths}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Candidate directory already exists: {OUT}")
    before = protected_hashes()
    historical = {
        "taco_prepared": count_images(ROOT / "data/taco-prepared"),
        "realwaste_prepared": count_images(ROOT / "data/realwaste-prepared"),
        "household_local_train": count_images(ROOT / "data/local_train"),
        "garbage_v2_prepared": count_images(ROOT / "data/garbage-v2-prepared"),
    }
    OUT.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()

    taco_rows = build_taco()
    realwaste_root = ROOT / "data/realwaste-dataset"
    realwaste_folders = [
        (realwaste_root / name, name)
        for name in sorted(path.name for path in realwaste_root.iterdir() if path.is_dir())
    ]
    household_root = ROOT / "data/household-waste/images"
    household_folders = []
    for path in sorted(household_root.iterdir(), key=lambda item: item.name):
        if not path.is_dir():
            continue
        real_world = path / "real_world"
        if not real_world.is_dir():
            raise SystemExit(f"Household category has no real_world folder: {path.name}")
        household_folders.append((real_world, path.name))
    garbage_root = ROOT / "data/garbage-v2/original"
    garbage_folders = [
        (garbage_root / name, name)
        for name in sorted(path.name for path in garbage_root.iterdir() if path.is_dir())
    ]
    realwaste_rows = build_folder_dataset("RealWaste", realwaste_folders, REALWASTE_MAP)
    household_rows = build_folder_dataset("Household", household_folders, HOUSEHOLD_MAP)
    garbage_rows = build_folder_dataset("Garbage v2", garbage_folders, GARBAGE_MAP)

    organic_names = [
        row["original_category"]
        for row in realwaste_rows
        if row["reason"] == "organic_waste" or "organic" in row["original_category"].lower()
        or row["original_category"].lower() in {"food", "food waste", "biological"}
    ]
    if organic_names:
        raise SystemExit(f"RealWaste organic categories found: {organic_names}")

    datasets = {
        "taco": taco_rows,
        "realwaste": realwaste_rows,
        "household": household_rows,
        "garbage_v2": garbage_rows,
    }
    for name, rows in datasets.items():
        dataset_dir = OUT / name
        dataset_dir.mkdir()
        materialize(dataset_dir, rows)
        included = [row for row in rows if row["decision"] == "include"]
        excluded = [row for row in rows if row["decision"] == "exclude"]
        write_csv(dataset_dir / "included_manifest.csv", included, FIELDS + (
            ["review_id", "annotation_id", "image_id", "pixel_relation", "historical_mapped_class"]
            if name == "taco" else []
        ))
        write_csv(dataset_dir / "excluded_manifest.csv", excluded, FIELDS + (
            ["review_id", "annotation_id", "image_id", "pixel_relation", "historical_mapped_class"]
            if name == "taco" else []
        ))
        write_csv(dataset_dir / "category_counts.csv", category_table(rows), [
            "original_category", "images", "decision", "proposed_class", "reason",
        ])

    taco_by_id = {row["review_id"]: row for row in taco_rows}
    eighteen_rows = []
    for review_id, cause, category, mapped, observation in EIGHTEEN:
        row = taco_by_id.get(review_id)
        if row is None:
            raise SystemExit(f"Missing corrected crop for {review_id}")
        if row["decision"] != "include":
            raise SystemExit(f"{review_id} was removed by the category policy")
        if row["pixel_relation"] != "unchanged":
            raise SystemExit(f"{review_id} is not an unchanged matching-frame crop")
        if row["original_category"] != category or row["proposed_class"] != mapped:
            raise SystemExit(f"{review_id} category changed")
        eighteen_rows.append({
            "review_id": review_id,
            "cause": cause,
            "original_category": category,
            "proposed_class": mapped,
            "pixel_relation": row["pixel_relation"],
            "source_path": row["source_path"],
            "sha256": row["sha256"],
            "observation": observation,
            "removed": "no",
        })
    write_csv(OUT / "taco_eighteen_pending_decision.csv", eighteen_rows, list(eighteen_rows[0]))

    def taco_historical_target(row: dict) -> str:
        return row["historical_mapped_class"]

    def folder_historical_target(policy_historical):
        def target(row: dict) -> str:
            return policy_historical[row["original_category"]]
        return target

    garbage_historical = {name: "trash" if decision == "exclude" or name == "trash" else target
                          for name, (target, decision, _) in GARBAGE_MAP.items()}
    garbage_historical["trash"] = "trash"
    realwaste_historical = {
        name: ("trash" if decision == "exclude" else target)
        for name, (target, decision, _) in REALWASTE_MAP.items()
    }

    train_counts = trashnet_train_counts()
    taco_included = class_counts(taco_rows, "include")
    household_included = class_counts(household_rows, "include")
    direct = add_counts(add_counts(train_counts, taco_included), household_included)
    direct_total = sum(direct.values())

    summary = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "status": "semantic_candidates_not_training_manifests",
        "individual_crops_removed": 0,
        "class_weights_calculated": False,
        "duplicate_filter_applied": False,
        "training_manifest_frozen": False,
        "held_out_600_opened": False,
        "historical_prepared_counts_before": historical,
        "taco": {
            "orientation_candidate_crops": len(taco_rows),
            "included": sum(1 for row in taco_rows if row["decision"] == "include"),
            "excluded": sum(1 for row in taco_rows if row["decision"] == "exclude"),
            "included_by_class": class_counts(taco_rows, "include"),
            "historical_mapping_by_class": historical_class_counts(taco_rows, taco_historical_target),
            "excluded_by_category": dict(Counter(
                row["original_category"] for row in taco_rows if row["decision"] == "exclude"
            )),
        },
        "realwaste": {
            "source_images": len(realwaste_rows),
            "included": sum(1 for row in realwaste_rows if row["decision"] == "include"),
            "excluded": sum(1 for row in realwaste_rows if row["decision"] == "exclude"),
            "included_by_class": class_counts(realwaste_rows, "include"),
            "historical_mapping_by_class": historical_class_counts(realwaste_rows, folder_historical_target(realwaste_historical)),
            "organic_categories": [],
        },
        "household": {
            "source_images": len(household_rows),
            "included": sum(1 for row in household_rows if row["decision"] == "include"),
            "excluded": sum(1 for row in household_rows if row["decision"] == "exclude"),
            "included_by_class": class_counts(household_rows, "include"),
            "historical_mapping_by_class": historical_class_counts(
                household_rows, folder_historical_target(HOUSEHOLD_HISTORICAL_TARGET)
            ),
            "paper_cups_included_as": "paper",
        },
        "garbage_v2": {
            "source_images": len(garbage_rows),
            "source_root": "data/garbage-v2/original",
            "included": sum(1 for row in garbage_rows if row["decision"] == "include"),
            "excluded": sum(1 for row in garbage_rows if row["decision"] == "exclude"),
            "included_by_class": class_counts(garbage_rows, "include"),
            "historical_mapping_by_class": historical_class_counts(
                garbage_rows, folder_historical_target(garbage_historical)
            ),
        },
        "exp008_direct_semantic_composition": {
            "datasets": ["frozen TrashNet train", "mapped TACO", "mapped Household"],
            "realwaste_loaded_directly": False,
            "trashnet_train": train_counts,
            "taco": taco_included,
            "household": household_included,
            "total_by_class": direct,
            "total": direct_total,
            "class_share": {name: direct[name] / direct_total for name in CLASSES},
            "these_are_not_class_weights": True,
            "these_are_not_leakage_filtered_training_counts": True,
        },
        "protected_hashes_before": before,
    }
    after_counts = {
        "taco_prepared": count_images(ROOT / "data/taco-prepared"),
        "realwaste_prepared": count_images(ROOT / "data/realwaste-prepared"),
        "household_local_train": count_images(ROOT / "data/local_train"),
        "garbage_v2_prepared": count_images(ROOT / "data/garbage-v2-prepared"),
    }
    after = protected_hashes()
    if after != before or after_counts != historical:
        raise SystemExit("Protected historical files changed during candidate generation")
    summary["historical_prepared_counts_after"] = after_counts
    summary["protected_hashes_after"] = after
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "taco_included": summary["taco"]["included"],
        "taco_excluded": summary["taco"]["excluded"],
        "taco_by_class": summary["taco"]["included_by_class"],
        "taco_excluded_by_category": summary["taco"]["excluded_by_category"],
        "realwaste_included": summary["realwaste"]["included"],
        "household_included": summary["household"]["included"],
        "household_by_class": summary["household"]["included_by_class"],
        "garbage_included": summary["garbage_v2"]["included"],
        "garbage_by_class": summary["garbage_v2"]["included_by_class"],
        "exp008_total": direct_total,
        "exp008_by_class": direct,
    }, indent=2))


if __name__ == "__main__":
    main()
