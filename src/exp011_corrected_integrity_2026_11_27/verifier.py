"""Register-driven integrity verifier for a future corrected EXP-011."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .membership import derive_exclusions, load_contaminated_rows
from .protocol import (
    AUTHORIZATION_DIR,
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    CONTAMINATED_AUTHORIZATION_SHA256,
    CONTAMINATED_CHECKPOINT_RELATIVE,
    CONTAMINATED_CHECKPOINT_SHA256,
    CONTAMINATED_MANIFEST_SHA256,
    EXECUTION_AUTHORIZED,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_MARKERS,
    MANIFEST_FROZEN,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
    WEBP_PATHS,
)
from .registers import load_registers, sha256_file, strong_garbage_train_candidates


def _fail(failures: list[str], message: str) -> None:
    failures.append(message)


def _guard_rows(rows: list[dict]) -> None:
    for row in rows:
        text = row["relative_path"].lower()
        for marker in HELD_OUT_MARKERS:
            if marker in text:
                raise RuntimeError(f"Held-out path in membership: {row['relative_path']}")


def remaining_confirmed_train_side_copies(
    train_paths: set[str], registers: dict
) -> list[dict]:
    leftover = []
    for rec in registers["train_side_from_omitted_val"]:
        if rec["garbage_path"] in train_paths and rec["frozen_training_path"] in train_paths:
            leftover.append({
                "garbage_path": rec["garbage_path"],
                "training_path": rec["frozen_training_path"],
                "basis": "sha_identical_to_omitted_val_confirmed_as_train_photograph",
            })
    for rec in registers["train_side_visual_confirmed"]:
        if rec["verdict"] != "CONFIRMED_SAME_PHOTOGRAPH":
            continue
        if rec["garbage_path"] in train_paths and rec["trashnet_path"] in train_paths:
            leftover.append({
                "garbage_path": rec["garbage_path"],
                "training_path": rec["trashnet_path"],
                "basis": "author_visual_same_photograph",
                "pair_id": rec.get("pair_id"),
            })
    return leftover


def crossing_confirmed_pairs(train_paths: set[str], registers: dict) -> list[dict]:
    leaks = []
    val_set = registers["val_set"]
    exact = {
        row["candidate_path"]: row["validation_path"]
        for row in registers["val_exclusion_csv"]
        if row["reason"] == "byte_identical_to_frozen_validation"
        and row["validation_path"] in val_set
    }
    for garbage, validation in exact.items():
        if garbage in train_paths and validation in val_set:
            leaks.append({
                "garbage_path": garbage,
                "validation_path": validation,
                "basis": "byte_identical_to_frozen_validation",
            })
    for rec in registers["same_source_11"]:
        garbage = rec["garbage_path"]
        validation = rec["approved_validation_path"]
        if garbage in train_paths and validation in val_set:
            leaks.append({
                "garbage_path": garbage,
                "validation_path": validation,
                "basis": "confirmed_same_source_visual_register",
            })
    return leaks


def artifact_failures(
    manifest_sha256: str | None,
    parent_sha256: str | None,
    authorization_path: Path | None,
) -> list[str]:
    failures = []
    if EXECUTION_AUTHORIZED is True:
        _fail(failures, "Corrected EXP-011 execution is not authorized")
    if HELD_OUT_600_AUTHORIZED is True:
        _fail(failures, "Held-out 600 access is not authorized")
    if MANIFEST_FROZEN is True:
        _fail(failures, "Corrected manifest must not be frozen yet")
    if manifest_sha256 == CONTAMINATED_MANIFEST_SHA256:
        _fail(failures, "Contaminated 16,578-image manifest is prohibited")
    if parent_sha256 == CONTAMINATED_CHECKPOINT_SHA256:
        _fail(failures, "Contaminated EXP-011 checkpoint is prohibited as a parent")
    contaminated_ckpt = PROJECT_ROOT / CONTAMINATED_CHECKPOINT_RELATIVE
    if contaminated_ckpt.is_file():
        digest = sha256_file(contaminated_ckpt)
        if digest != CONTAMINATED_CHECKPOINT_SHA256:
            _fail(failures, "Archived contaminated checkpoint hash changed")
        if parent_sha256 == digest:
            _fail(failures, "Parent hash matches the contaminated checkpoint")
    live_auth = authorization_path or (AUTHORIZATION_DIR / "authorization.json")
    preserved = AUTHORIZATION_DIR / "authorization_contaminated_16578_preserved.json"
    revocation = AUTHORIZATION_DIR / "revocation.json"
    if preserved.is_file():
        if sha256_file(preserved) != CONTAMINATED_AUTHORIZATION_SHA256:
            _fail(failures, "Preserved contaminated authorization hash changed")
    if live_auth.is_file():
        payload = json.loads(live_auth.read_text(encoding="utf-8"))
        if payload.get("authorized") is True:
            _fail(failures, "Live EXP-011 authorization is still granted")
        if payload.get("revoked") is not True:
            _fail(failures, "Live EXP-011 authorization is not marked revoked")
        if sha256_file(live_auth) == CONTAMINATED_AUTHORIZATION_SHA256:
            _fail(failures, "Live authorization file is the contaminated original")
    if revocation.is_file():
        payload = json.loads(revocation.read_text(encoding="utf-8"))
        if payload.get("revoked") is not True:
            _fail(failures, "Revocation record is not active")
    parent = PROJECT_ROOT / PARENT_RELATIVE
    if sha256_file(parent) != PARENT_SHA256:
        _fail(failures, "EXP-008 parent checkpoint hash mismatch")
    if parent_sha256 not in (None, PARENT_SHA256):
        _fail(failures, f"Unexpected parent checkpoint hash {parent_sha256}")
    return failures


def verify(
    rows: list[dict] | None = None,
    *,
    manifest_sha256: str | None = None,
    parent_sha256: str | None = PARENT_SHA256,
    authorization_path: Path | None = None,
    compute_file_hashes: bool = False,
) -> dict:
    from .protocol import CONTAMINATED_MANIFEST

    registers = load_registers()
    if rows is None:
        rows = load_contaminated_rows()
        manifest_sha256 = sha256_file(CONTAMINATED_MANIFEST)

    _guard_rows(rows)
    train_paths = [row["relative_path"] for row in rows]
    train_set = set(train_paths)
    if len(train_paths) != len(train_set):
        raise RuntimeError("Training paths are not unique")

    failures = artifact_failures(manifest_sha256, parent_sha256, authorization_path)
    leaks = crossing_confirmed_pairs(train_set, registers)
    leak_paths = sorted({item["garbage_path"] for item in leaks})
    if leaks:
        _fail(
            failures,
            "Confirmed same-photograph pair crosses training and validation: "
            + ", ".join(path.split("/")[-1] for path in leak_paths),
        )

    train_side_copies = remaining_confirmed_train_side_copies(train_set, registers)
    train_side_paths = sorted({item["garbage_path"] for item in train_side_copies})
    if train_side_copies:
        _fail(
            failures,
            "Confirmed training-side same-photograph Garbage copy remains in training: "
            + ", ".join(path.split("/")[-1] for path in train_side_paths),
        )

    if len(rows) >= 16000:
        missing_partners = [
            rec["trashnet_path"]
            for rec in registers["train_side_visual_confirmed"]
            if rec["trashnet_path"] not in train_set
        ]
        if missing_partners:
            _fail(
                failures,
                "TrashNet original of a confirmed visual pair is missing from training: "
                + ", ".join(path.split("/")[-1] for path in missing_partners),
            )
        missing_sha_partners = [
            rec["frozen_training_path"]
            for rec in registers["train_side_from_omitted_val"]
            if rec["frozen_training_path"] not in train_set
        ]
        if missing_sha_partners:
            _fail(
                failures,
                "TrashNet original of a confirmed SHA train-side pair is missing: "
                + ", ".join(path.split("/")[-1] for path in missing_sha_partners),
            )

    household = {row["source_path"] for row in registers["household_conflicts"]}
    if household & train_set:
        _fail(failures, "Household label-conflict files remain in training")

    inventory = registers["inventory_by_path"]
    val_file = {}
    val_pixel = {}
    for relative in registers["splits"]["val"]:
        item = inventory.get(relative)
        if item is None:
            _fail(failures, f"Validation path missing from inventory: {relative}")
            continue
        val_file[relative] = item["file_sha256"]
        val_pixel[relative] = item["pixel_sha256"]
        if compute_file_hashes:
            digest = sha256_file(PROJECT_ROOT / relative)
            if digest != item["file_sha256"]:
                _fail(failures, f"Validation file hash mismatch: {relative}")

    train_file = {}
    train_pixel = {}
    for row in rows:
        relative = row["relative_path"]
        item = inventory.get(relative)
        if item is None:
            _fail(failures, f"Training path missing from inventory: {relative}")
            continue
        listed = row.get("sha256")
        if listed and listed != item["file_sha256"]:
            _fail(failures, f"Manifest SHA-256 disagrees with inventory: {relative}")
        train_file[relative] = item["file_sha256"]
        train_pixel[relative] = item["pixel_sha256"]

    file_overlap = set(train_file.values()) & set(val_file.values())
    pixel_overlap = set(train_pixel.values()) & set(val_pixel.values())
    if file_overlap:
        _fail(failures, f"File SHA-256 train/validation overlap: {len(file_overlap)}")
    if pixel_overlap:
        _fail(failures, f"Decoded-pixel SHA-256 train/validation overlap: {len(pixel_overlap)}")

    if set(train_paths) & registers["val_set"]:
        _fail(failures, "Training and validation paths overlap")

    trashnet = {
        row["relative_path"] for row in rows if row["source"] == "TrashNet"
    }
    if trashnet != registers["train_set"]:
        _fail(failures, "TrashNet training membership is not the frozen 2,016")

    for row in rows:
        name = row["class_name"]
        if name not in CLASS_TO_INDEX:
            _fail(failures, f"Unknown class {name}")
            continue
        if int(row["label"]) != CLASS_TO_INDEX[name]:
            _fail(failures, f"Label mismatch: {row['relative_path']}")

    counts = Counter(row["class_name"] for row in rows)
    n = len(rows)
    weights = {
        name: n / (6 * counts[name])
        for name in CLASS_NAMES
        if counts[name]
    }
    steps = (n + BATCH_SIZE - 1) // BATCH_SIZE
    val_steps = (len(registers["val_set"]) + BATCH_SIZE - 1) // BATCH_SIZE

    unresolved = strong_garbage_train_candidates(train_set)
    resize_pattern = [
        row for row in unresolved
        if row["min_hash"] == 0 and row["zncc"] >= 0.999
    ]

    exclusions = derive_exclusions(registers)
    webp_missing = [path for path in WEBP_PATHS if path not in train_set]
    if n >= 16000:
        for path in webp_missing:
            _fail(failures, f"Pinned WebP path missing: {path}")

    if failures:
        status = "FAIL"
    elif resize_pattern or unresolved:
        status = "NEEDS_VERIFICATION"
    else:
        status = "PASS"

    return {
        "status": status,
        "failures": failures,
        "train_val_photograph_leaks": leaks,
        "leak_garbage_paths": leak_paths,
        "remaining_confirmed_train_side_copies": train_side_copies,
        "remaining_train_side_garbage_paths": train_side_paths,
        "training_images": n,
        "validation_images": len(registers["val_set"]),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "class_counts": {name: counts[name] for name in CLASS_NAMES},
        "class_weights": weights,
        "class_weight_formula": "N / (6 * n_c)",
        "training_steps": steps,
        "validation_steps": val_steps,
        "file_sha_overlap": len(file_overlap),
        "pixel_sha_overlap": len(pixel_overlap),
        "register_sources": registers["sources"],
        "register_conflicts": registers["conflicts"],
        "derived_exclusions": {
            key: (len(value) if isinstance(value, list) else value)
            for key, value in exclusions.items()
        },
        "unresolved_strong_garbage_train_candidates": len(unresolved),
        "unresolved_resize_pattern_candidates": len(resize_pattern),
        "unresolved_resize_pattern_paths": [
            item["garbage_path"] for item in resize_pattern
        ],
        "webp_missing": webp_missing,
        "parent_sha256": PARENT_SHA256,
        "held_out_600_authorized": HELD_OUT_600_AUTHORIZED,
        "manifest_frozen": MANIFEST_FROZEN,
        "training_authorized": EXECUTION_AUTHORIZED,
        "training_side_redundancy_not_train_validation_leakage": True,
        "candidate_based_not_exhaustive_uniqueness": True,
    }


def verify_contaminated_manifest() -> dict:
    from .protocol import CONTAMINATED_MANIFEST
    rows = load_contaminated_rows()
    return verify(
        rows,
        manifest_sha256=sha256_file(CONTAMINATED_MANIFEST),
        parent_sha256=PARENT_SHA256,
    )
