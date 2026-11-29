"""Load historical confirmed-duplicate registers. Does not open held-out images."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .protocol import (
    COMMENT10,
    CONTAMINATED_MANIFEST,
    FREEZE_DECISIONS,
    GARBAGE_CANDIDATE,
    HELD_OUT_MARKERS,
    HOUSEHOLD_CONFLICTS,
    LEAKAGE_AUDIT,
    PROJECT_ROOT,
    TRAIN_SPLIT,
    TRAIN_SPLIT_SHA256,
    VAL501_SHA256,
    VAL501_SPLIT,
    VAL_SPLIT,
    VAL_SPLIT_SHA256,
    VISUAL_TRAIN_SIDE_REGISTER,
)


def sha256_file(path: Path) -> str:
    guard_path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def guard_path(path: Path) -> None:
    text = str(path).lower()
    for marker in HELD_OUT_MARKERS:
        if marker in text:
            raise RuntimeError(f"Refusing held-out path: {path}")


def read_lines(path: Path) -> list[str]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) != len(set(lines)):
        raise RuntimeError(f"Repeated path in {path}")
    return lines


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def record(path: Path, kind: str, extra: dict | None = None) -> dict:
    payload = {
        "kind": kind,
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if extra:
        payload.update(extra)
    return payload


def load_splits() -> dict:
    train = read_lines(TRAIN_SPLIT)
    val = read_lines(VAL_SPLIT)
    val501 = read_lines(VAL501_SPLIT)
    if sha256_file(TRAIN_SPLIT) != TRAIN_SPLIT_SHA256:
        raise RuntimeError("Frozen training split hash changed")
    if sha256_file(VAL_SPLIT) != VAL_SPLIT_SHA256:
        raise RuntimeError("Frozen validation split hash changed")
    if sha256_file(VAL501_SPLIT) != VAL501_SHA256:
        raise RuntimeError("501-image validation hash changed")
    omitted = sorted(set(val501) - set(val))
    return {
        "train": train,
        "val": val,
        "val501": val501,
        "omitted_from_501": omitted,
        "sources": [
            record(TRAIN_SPLIT, "frozen_train", {"rows": len(train)}),
            record(VAL_SPLIT, "frozen_val", {"rows": len(val)}),
            record(VAL501_SPLIT, "historical_val_501", {"rows": len(val501)}),
        ],
    }


def freeze_confirmed_pairs() -> tuple[list[dict], list[dict]]:
    data = json.loads(FREEZE_DECISIONS.read_text(encoding="utf-8"))
    confirmed = []
    unresolved = []
    for key in (
        "prior_confirmed_recovered",
        "newly_confirmed_same_photograph",
        "glass_cluster_eight_pairs",
        "same_object_different_photograph",
        "newly_rejected_after_visual_review",
    ):
        for row in data.get(key, []):
            decision = row.get("decision", "")
            item = {
                "training_image": row.get("training_image"),
                "validation_image": row.get("validation_image"),
                "decision": decision,
                "register": key,
            }
            if decision == "CONFIRMED_SAME_PHOTOGRAPH":
                confirmed.append(item)
            elif decision in {
                "UNRESOLVED",
                "SAME_OBJECT_DIFFERENT_PHOTOGRAPH",
                "REJECTED_DIFFERENT_PHOTOGRAPH",
                "DIFFERENT_OBJECTS",
            }:
                unresolved.append(item)
    return confirmed, unresolved


def load_registers() -> dict:
    splits = load_splits()
    same_source = json.loads(
        (COMMENT10 / "garbage_validation_same_source.json").read_text()
    )
    sha_dups = json.loads(
        (COMMENT10 / "garbage_sha256_duplicates.json").read_text()
    )
    val_exclusions = read_csv(GARBAGE_CANDIDATE / "excluded_validation_copies.csv")
    train_exclusions = read_csv(GARBAGE_CANDIDATE / "excluded_training_copies.csv")
    household = read_csv(HOUSEHOLD_CONFLICTS)
    exact_groups = read_csv(LEAKAGE_AUDIT / "exact_duplicate_groups.csv")
    inventory = read_csv(LEAKAGE_AUDIT / "inventory.csv")
    pixel_lines = (LEAKAGE_AUDIT / "pixel_sha256.txt").read_text().splitlines()
    if len(pixel_lines) != len(inventory):
        raise RuntimeError("Pixel hash file does not match inventory rows")
    for row, digest in zip(inventory, pixel_lines):
        row["pixel_sha256"] = digest

    freeze_confirmed, freeze_other = freeze_confirmed_pairs()
    omitted = set(splits["omitted_from_501"])
    train_set = set(splits["train"])
    val_set = set(splits["val"])

    omitted_val_to_train = {}
    for pair in freeze_confirmed:
        if pair["validation_image"] in omitted and pair["training_image"] in train_set:
            omitted_val_to_train[pair["validation_image"]] = pair["training_image"]

    train_side_from_omitted = []
    for rec in sha_dups["validation_matches"]:
        partners = rec["trashnet_paths"]
        hit = [path for path in partners if path in omitted]
        if not hit:
            continue
        omitted_val = hit[0]
        train_partner = omitted_val_to_train.get(omitted_val)
        if train_partner is None:
            continue
        train_side_from_omitted.append({
            "garbage_path": rec["garbage_path"],
            "omitted_validation_path": omitted_val,
            "frozen_training_path": train_partner,
            "garbage_sha256": rec["sha256"],
            "basis": (
                "Garbage file SHA-256 equals an omitted 501-validation file "
                "that the freeze confirmed as the same photograph as a retained "
                "training image."
            ),
            "verdict": "CONFIRMED_SAME_PHOTOGRAPH",
        })

    visual_register = json.loads(VISUAL_TRAIN_SIDE_REGISTER.read_text(encoding="utf-8"))
    visual_confirmed = load_visual_train_side_pairs(visual_register, train_set)

    sources = splits["sources"] + [
        record(COMMENT10 / "garbage_validation_same_source.json", "same_source_11", {"rows": len(same_source)}),
        record(COMMENT10 / "garbage_sha256_duplicates.json", "sha_duplicates"),
        record(COMMENT10 / "validation_near_copies/verification_report.md", "visual_11"),
        record(GARBAGE_CANDIDATE / "excluded_validation_copies.csv", "incomplete_434", {"rows": len(val_exclusions)}),
        record(GARBAGE_CANDIDATE / "excluded_training_copies.csv", "exact_train_1776", {"rows": len(train_exclusions)}),
        record(HOUSEHOLD_CONFLICTS, "household_conflicts", {"rows": len(household)}),
        record(FREEZE_DECISIONS, "freeze_decisions", {"confirmed_pairs": len(freeze_confirmed)}),
        record(LEAKAGE_AUDIT / "exact_duplicate_groups.csv", "exact_groups", {"rows": len(exact_groups)}),
        record(LEAKAGE_AUDIT / "sift_results.csv", "sift_results"),
        record(LEAKAGE_AUDIT / "inventory.csv", "inventory", {"rows": len(inventory)}),
        record(LEAKAGE_AUDIT / "pixel_sha256.txt", "pixel_sha256", {"rows": len(pixel_lines)}),
        record(CONTAMINATED_MANIFEST, "contaminated_manifest"),
        record(
            VISUAL_TRAIN_SIDE_REGISTER,
            "author_visual_train_side_25",
            {"rows": len(visual_confirmed)},
        ),
    ]

    conflicts = [
        {
            "topic": "Garbage validation exclusions",
            "incomplete_list": "432 exact + 2 named paper near-copies = 434",
            "confirmed_register": "11 visually confirmed same-source pairs vs frozen val",
            "resolution": (
                "The 11-pair visual register plus the 432 exact SHA matches "
                "against the current 492-image validation list are authoritative. "
                "The 434-row CSV is incomplete."
            ),
        },
        {
            "topic": "Strong SIFT",
            "incomplete_list": "geometry=strong is not a confirmation",
            "confirmed_register": "visual same-photograph decisions and SHA identity",
            "resolution": (
                "Strong SIFT candidates remain unresolved until a visual "
                "same-photograph decision exists. The 25 training-side candidates "
                "reviewed on 2026-11-27 are confirmed by author visual review, "
                "not by SIFT inliers."
            ),
        },
        {
            "topic": "Training-side redundancy versus training-validation leakage",
            "incomplete_list": (
                "Confirmed Garbage copies of frozen TrashNet training photographs "
                "are not validation leaks"
            ),
            "confirmed_register": (
                "25 author-visual same-photograph pairs versus frozen TrashNet train, "
                "plus 6 SHA-identical Garbage copies of omitted-val photographs that "
                "the freeze confirmed as the same photograph as retained train images"
            ),
            "resolution": (
                "Exclude the Garbage v2 copy. Retain the TrashNet training photograph. "
                "Do not delete source files. This prevents duplicate photographs inside "
                "training. It does not replace train/validation disjointness checks."
            ),
        },
        {
            "topic": "Candidate-based visual review is not exhaustive uniqueness",
            "incomplete_list": (
                "SIFT candidate list from leakage_audit_comment10_candidates_2026_11_26"
            ),
            "confirmed_register": "Author verdicts on the 25 reviewed training-side candidates",
            "resolution": (
                "Unreviewed photograph pairs can still exist. This review does not prove "
                "exhaustive photograph-level uniqueness of the remaining membership."
            ),
        },
    ]

    return {
        "splits": splits,
        "same_source_11": same_source,
        "sha_duplicates": sha_dups,
        "val_exclusion_csv": val_exclusions,
        "train_exclusion_csv": train_exclusions,
        "household_conflicts": household,
        "exact_groups": exact_groups,
        "inventory_by_path": {row["path"]: row for row in inventory},
        "freeze_confirmed": freeze_confirmed,
        "freeze_other": freeze_other,
        "train_side_from_omitted_val": train_side_from_omitted,
        "train_side_visual_confirmed": visual_confirmed,
        "visual_train_side_register": visual_register,
        "omitted_val_to_train": omitted_val_to_train,
        "sources": sources,
        "conflicts": conflicts,
        "train_set": train_set,
        "val_set": val_set,
    }


def load_visual_train_side_pairs(register: dict, train_set: set[str]) -> list[dict]:
    pairs = register.get("pairs") or []
    if len(pairs) != 25:
        raise RuntimeError(f"Visual train-side register must contain 25 pairs, got {len(pairs)}")
    garbage = [row["garbage_path"] for row in pairs]
    trashnet = [row["trashnet_path"] for row in pairs]
    if len(set(garbage)) != 25:
        raise RuntimeError("Visual train-side register Garbage paths are not unique")
    if len(set(trashnet)) != 25:
        raise RuntimeError("Visual train-side register TrashNet paths are not unique")
    required = {
        "data/garbage-v2/original/metal/metal_872.jpg",
        "data/garbage-v2/original/paper/paper_1279.jpg",
    }
    missing_required = required - set(garbage)
    if missing_required:
        raise RuntimeError(f"Visual register missing required pairs: {sorted(missing_required)}")
    if register.get("verdict") != "CONFIRMED_SAME_PHOTOGRAPH":
        raise RuntimeError("Visual train-side register is not author-confirmed")
    if register.get("confirmation_basis") != "author_visual_review":
        raise RuntimeError("Visual train-side register is not visual-review based")
    confirmed = []
    for row in pairs:
        if row.get("verdict") != "CONFIRMED_SAME_PHOTOGRAPH":
            raise RuntimeError(f"Unconfirmed visual pair {row.get('pair_id')}")
        partner = row["trashnet_path"]
        if partner not in train_set:
            raise RuntimeError(f"Visual pair partner is not frozen train: {partner}")
        confirmed.append({
            "pair_id": row["pair_id"],
            "garbage_path": row["garbage_path"],
            "trashnet_path": partner,
            "verdict": "CONFIRMED_SAME_PHOTOGRAPH",
            "confirmation_basis": "author_visual_review",
            "exclude_from_training": row["garbage_path"],
            "retain_in_training": partner,
        })
    return confirmed


def exact_garbage_copies_of_paths(groups: list[dict], targets: set[str]) -> set[str]:
    found = set()
    for group in groups:
        if group.get("kind") != "file_sha256":
            continue
        members = group["members"].split()
        garbage = [path for path in members if path.startswith("data/garbage-v2/")]
        hits = [path for path in members if path in targets]
        if garbage and hits:
            found.update(garbage)
    return found


def strong_garbage_train_candidates(train_paths: set[str]) -> list[dict]:
    rows = []
    with (LEAKAGE_AUDIT / "sift_results.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("geometry") != "strong":
                continue
            datasets = {row["left_dataset"], row["right_dataset"]}
            if datasets != {"garbage_v2", "trashnet_train"}:
                continue
            if row["left_dataset"] == "garbage_v2":
                garbage, partner = row["left_path"], row["right_path"]
            else:
                garbage, partner = row["right_path"], row["left_path"]
            if garbage not in train_paths:
                continue
            rows.append({
                "garbage_path": garbage,
                "training_path": partner,
                "sift_inliers": int(row["sift_inliers"]),
                "zncc": float(row["zncc"]),
                "min_hash": int(row["min_hash"]),
                "band": row["band"],
                "verdict": "UNRESOLVED_CANDIDATE",
            })
    return rows
