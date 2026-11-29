"""Non-training EXP-011 contamination and authorization safeguards."""

from __future__ import annotations

import json
from pathlib import Path

import hashlib

from .protocol import (
    CLASS_NAMES,
    CONTAMINATED_16578_REVOKED,
    CONTAMINATED_CHECKPOINT_RELATIVE,
    CONTAMINATED_CHECKPOINT_SHA256,
    CONTAMINATED_MANIFEST,
    CONTAMINATED_MANIFEST_SHA256,
    COUNTS,
    FROZEN_SUMMARY,
    FROZEN_SUMMARY_SHA256,
    EXECUTION_AUTHORIZED,
    FORBIDDEN_PARENT_SHA256,
    HELD_OUT_600_AUTHORIZED,
    MANIFEST,
    MANIFEST_FROZEN,
    MANIFEST_SHA256,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PROJECT_ROOT,
    SOURCE_COUNTS,
    TRAIN_N,
    TRAIN_STEPS,
    TRAINING_AUTHORIZED,
    VAL_MANIFEST,
    VAL_N,
    VAL_SHA256,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def live_state() -> dict:
    return {
        "train_n": TRAIN_N,
        "val_n": VAL_N,
        "train_steps": TRAIN_STEPS,
        "counts": dict(COUNTS),
        "source_counts": dict(SOURCE_COUNTS),
        "manifest_path": str(MANIFEST),
        "manifest_sha256": MANIFEST_SHA256,
        "parent_sha256": PARENT_SHA256,
        "parent_relative": PARENT_RELATIVE,
        "manifest_frozen": MANIFEST_FROZEN,
        "execution_authorized": EXECUTION_AUTHORIZED,
        "training_authorized": TRAINING_AUTHORIZED,
        "held_out_600_authorized": HELD_OUT_600_AUTHORIZED,
        "contaminated_16578_revoked": CONTAMINATED_16578_REVOKED,
        "contaminated_manifest_sha256": CONTAMINATED_MANIFEST_SHA256,
        "contaminated_checkpoint_sha256": CONTAMINATED_CHECKPOINT_SHA256,
    }


def protocol_violations(state: dict | None = None) -> list[str]:
    state = state or live_state()
    failures = []
    if state["train_n"] != 16538:
        failures.append(f"TRAIN_N is {state['train_n']}, not 16538")
    if state["val_n"] != 492:
        failures.append(f"VAL_N is {state['val_n']}, not 492")
    if state["train_steps"] != 517:
        failures.append(f"TRAIN_STEPS is {state['train_steps']}, not 517")
    expected_counts = {
        "cardboard": 2061,
        "glass": 2615,
        "metal": 2219,
        "paper": 2416,
        "plastic": 6189,
        "trash": 1038,
    }
    if state["counts"] != expected_counts:
        failures.append(f"class counts {state['counts']}")
    expected_sources = {
        "TrashNet": 2016,
        "TACO": 3652,
        "Household": 5657,
        "Garbage v2": 5213,
    }
    if state["source_counts"] != expected_sources:
        failures.append(f"source counts {state['source_counts']}")
    if state["manifest_sha256"] == CONTAMINATED_MANIFEST_SHA256:
        failures.append("manifest SHA-256 is the invalid 16,578 membership")
    if state["manifest_sha256"] != MANIFEST_SHA256:
        failures.append("manifest SHA-256 is not the approved 16,538 CSV")
    if state["train_n"] == 16578:
        failures.append("membership is the invalid 16,578 list")
    if state["source_counts"].get("Garbage v2") == 5253:
        failures.append("Garbage v2 count is the contaminated 5,253")
    if state["counts"].get("glass") == 2646:
        failures.append("glass count is the contaminated 2,646")
    if "exp011_proposed_2026_11_27/training_manifest.csv" in state["manifest_path"].replace(
        "\\", "/"
    ) and "16538" not in state["manifest_path"]:
        failures.append("manifest path is the contaminated 16,578 CSV")
    parent = state["parent_sha256"]
    if parent != PARENT_SHA256:
        failures.append(f"parent SHA-256 is {parent}, not {PARENT_SHA256}")
    if parent in FORBIDDEN_PARENT_SHA256:
        failures.append(
            f"forbidden parent {parent}: {FORBIDDEN_PARENT_SHA256[parent]}"
        )
    if parent == CONTAMINATED_CHECKPOINT_SHA256:
        failures.append("parent is the contaminated checkpoint 655af589")
    if state["held_out_600_authorized"] is True:
        failures.append("held-out 600-image access is authorized")
    if state["manifest_frozen"] is not True:
        failures.append("manifest is not frozen")
    if state["execution_authorized"] is not True:
        failures.append("training execution is not authorized")
    if state["training_authorized"] is not True:
        failures.append("training is not authorized")
    if state["contaminated_16578_revoked"] is not True:
        failures.append("16,578 revocation flag was cleared")
    return failures


def artifact_violations() -> list[str]:
    failures = []
    if sha256_file(CONTAMINATED_MANIFEST) != CONTAMINATED_MANIFEST_SHA256:
        failures.append("contaminated 16,578 CSV hash changed or is missing")
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        failures.append("live 16,538 CSV hash does not match protocol")
    if not FROZEN_SUMMARY.is_file():
        failures.append("frozen_summary.json is missing")
    elif sha256_file(FROZEN_SUMMARY) != FROZEN_SUMMARY_SHA256:
        failures.append("frozen_summary.json hash does not match protocol")
    else:
        freeze = json.loads(FROZEN_SUMMARY.read_text())
        if freeze.get("frozen") is not True:
            failures.append("frozen_summary.json frozen is not true")
        if freeze.get("training_authorized") is True:
            failures.append("frozen_summary.json authorizes training")
        if freeze.get("execution_authorized") is True:
            failures.append("frozen_summary.json authorizes execution")
        if freeze.get("held_out_600_authorized") is True:
            failures.append("frozen_summary.json authorizes the 600-image set")
        if freeze.get("training_manifest_sha256") != MANIFEST_SHA256:
            failures.append("frozen_summary.json manifest SHA-256 mismatch")
        if freeze.get("parent_sha256") != PARENT_SHA256:
            failures.append("frozen_summary.json parent SHA-256 mismatch")
    if MANIFEST.resolve() == CONTAMINATED_MANIFEST.resolve():
        failures.append("16,538 path aliases the 16,578 CSV")
    parent = PROJECT_ROOT / PARENT_RELATIVE
    live_parent = sha256_file(parent)
    if live_parent != PARENT_SHA256:
        failures.append(f"live parent hash {live_parent} != {PARENT_SHA256}")
    if live_parent in FORBIDDEN_PARENT_SHA256:
        failures.append(
            f"live parent is forbidden: {FORBIDDEN_PARENT_SHA256[live_parent]}"
        )
    contaminated_ckpt = PROJECT_ROOT / CONTAMINATED_CHECKPOINT_RELATIVE
    if contaminated_ckpt.is_file():
        live_contaminated = sha256_file(contaminated_ckpt)
        if live_contaminated != CONTAMINATED_CHECKPOINT_SHA256:
            failures.append("contaminated checkpoint bytes no longer match 655af589")
        if live_contaminated == PARENT_SHA256:
            failures.append("parent SHA-256 equals the contaminated checkpoint")
    if sha256_file(VAL_MANIFEST) != VAL_SHA256:
        failures.append("frozen validation split hash mismatch")
    try:
        from src.data_audit.heldout_600_integrity_audit_2026_11_27.protocol import (
            EXECUTE_HELD_OUT_GLOB,
            HELD_OUT_600_AUTHORIZED as HELD_OUT_FLAG,
            held_out_access_permitted,
        )
        if HELD_OUT_FLAG or EXECUTE_HELD_OUT_GLOB or held_out_access_permitted():
            failures.append("held-out 600 access gate is open")
    except Exception as exc:
        failures.append(f"held-out gate check failed: {exc}")
    weights_path = Path(MANIFEST).parent / "class_weights.json"
    if not weights_path.is_file():
        failures.append("class_weights.json missing")
    return failures


def training_blockers(state: dict | None = None) -> list[str]:
    return protocol_violations(state) + artifact_violations()


def assert_training_permitted() -> None:
    blockers = training_blockers()
    if blockers:
        raise RuntimeError(
            "EXP-011 training refused:\n- " + "\n- ".join(blockers)
        )


def assert_class_order() -> None:
    if CLASS_NAMES != ("cardboard", "glass", "metal", "paper", "plastic", "trash"):
        raise RuntimeError("class order changed")
