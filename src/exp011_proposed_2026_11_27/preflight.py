"""F9 freeze preflight for the 16,538 membership. Does not freeze or train."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .protocol import (
    CLASS_NAMES,
    CLASS_WEIGHTS_PATH,
    CLASS_WEIGHTS_SHA256,
    CONTAMINATED_CHECKPOINT_SHA256,
    CONTAMINATED_MANIFEST,
    CONTAMINATED_MANIFEST_SHA256,
    COUNTS,
    EXECUTION_AUTHORIZED,
    MANIFEST,
    MANIFEST_FROZEN,
    MANIFEST_SHA256,
    PARENT_RELATIVE,
    PARENT_SHA256,
    PREFLIGHT_DIR,
    PROJECT_ROOT,
    SOURCE_COUNTS,
    TRAIN_N,
    TRAIN_STEPS,
    UNFROZEN_SUMMARY_SHA256,
    VAL_N,
)
from .safeguards import artifact_violations, protocol_violations, sha256_file
from src.exp011_corrected_integrity_2026_11_27.membership import (
    load_contaminated_rows,
    propose_rows,
)
from src.exp011_corrected_integrity_2026_11_27.registers import load_registers
from src.exp011_corrected_integrity_2026_11_27.verifier import verify

TRAIN_PY = Path(__file__).with_name("train.py")
REQUIRED_TRAINER_TOKENS = (
    "run_config.json",
    "history.json",
    "class_weight.json",
    "selection.json",
    "val_predictions.csv",
    "evaluation.json",
    "status.json",
    "val_accuracy",
    "EarlyStopping",
    "ModelCheckpoint",
    "tensorflow",
    "keras",
    "python",
    "platform",
    "independent_test_set",
    "held_out_600_accessed",
)


def _rows_from_csv() -> list[dict]:
    return list(csv.DictReader(MANIFEST.open(encoding="utf-8")))


def run_preflight() -> dict:
    failures = []
    protocol_fails = protocol_violations()
    freeze_auth_fails = [
        item
        for item in protocol_fails
        if "not frozen" in item or "not authorized" in item
    ]
    unexpected_protocol = [item for item in protocol_fails if item not in freeze_auth_fails]
    if unexpected_protocol:
        failures.extend(unexpected_protocol)

    art = artifact_violations()
    failures.extend(art)

    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        failures.append("16,538 CSV hash mismatch")
    if sha256_file(CLASS_WEIGHTS_PATH) != CLASS_WEIGHTS_SHA256:
        failures.append("class_weights.json hash mismatch")
    if sha256_file(MANIFEST.parent / "summary.json") != UNFROZEN_SUMMARY_SHA256:
        failures.append("unfrozen summary hash mismatch")
    if sha256_file(CONTAMINATED_MANIFEST) != CONTAMINATED_MANIFEST_SHA256:
        failures.append("16,578 CSV was modified")
    if PARENT_SHA256 != (
        "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4"
    ):
        failures.append("parent SHA-256 is not 93d33179")
    if PARENT_SHA256 == CONTAMINATED_CHECKPOINT_SHA256:
        failures.append("parent is contaminated 655af589")

    rows = _rows_from_csv()
    if len(rows) != TRAIN_N:
        failures.append(f"CSV n={len(rows)} != {TRAIN_N}")

    missing = []
    for row in rows:
        path = PROJECT_ROOT / row["relative_path"]
        if not path.is_file():
            missing.append(row["relative_path"])
        if "real_test_dataset" in row["relative_path"] or "biological" in row["relative_path"]:
            failures.append(f"forbidden path {row['relative_path']}")
    if missing:
        failures.append(f"missing files: {len(missing)}")

    excluded = list(
        csv.DictReader(
            (MANIFEST.parent / "excluded_from_contaminated_16578.csv").open(
                encoding="utf-8"
            )
        )
    )
    excluded_paths = {row["relative_path"] for row in excluded}
    if len(excluded_paths) != 40:
        failures.append(f"exclusion file n={len(excluded_paths)}")
    present = {row["relative_path"] for row in rows}
    if present & excluded_paths:
        failures.append("excluded path remains in 16,538 CSV")

    registers = load_registers()
    proposal = propose_rows(load_contaminated_rows(), registers)
    if {row["relative_path"] for row in proposal["rows"]} != present:
        failures.append("CSV membership disagrees with approved propose_rows")

    verify_result = verify(
        rows,
        manifest_sha256=MANIFEST_SHA256,
        parent_sha256=PARENT_SHA256,
        compute_file_hashes=False,
    )
    if verify_result["train_val_photograph_leaks"]:
        failures.append(
            f"train/val leaks remain: {len(verify_result['train_val_photograph_leaks'])}"
        )
    if verify_result["remaining_confirmed_train_side_copies"]:
        failures.append(
            "confirmed train-side copies remain: "
            + str(len(verify_result["remaining_confirmed_train_side_copies"]))
        )
    if verify_result["source_counts"] != SOURCE_COUNTS:
        failures.append(f"verifier sources {verify_result['source_counts']}")
    if verify_result["class_counts"] != COUNTS:
        failures.append(f"verifier classes {verify_result['class_counts']}")
    if verify_result["training_steps"] != TRAIN_STEPS:
        failures.append(f"verifier steps {verify_result['training_steps']}")
    if verify_result["validation_images"] != VAL_N:
        failures.append("validation n mismatch")

    trainer = TRAIN_PY.read_text(encoding="utf-8")
    missing_tokens = [token for token in REQUIRED_TRAINER_TOKENS if token not in trainer]
    if missing_tokens:
        failures.append(f"trainer missing evidence tokens: {missing_tokens}")

    if MANIFEST_FROZEN is True:
        failures.append("F9 wrote frozen=true without F10 grant")
    if EXECUTION_AUTHORIZED is True:
        failures.append("training execution was authorized during F9")

    status = "FAIL" if failures else "PASS_PREFLIGHT_NOT_FROZEN"
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "held_out_600_accessed": False,
        "mapping_policy": "comment10_category_policy_2026_11_26",
        "manifest": str(MANIFEST.relative_to(PROJECT_ROOT)),
        "manifest_sha256": MANIFEST_SHA256,
        "contaminated_manifest_sha256": CONTAMINATED_MANIFEST_SHA256,
        "parent_relative": PARENT_RELATIVE,
        "parent_sha256": PARENT_SHA256,
        "train_n": TRAIN_N,
        "val_n": VAL_N,
        "train_steps": TRAIN_STEPS,
        "source_counts": SOURCE_COUNTS,
        "class_counts": COUNTS,
        "class_weights": {
            name: TRAIN_N / (6 * COUNTS[name]) for name in CLASS_NAMES
        },
        "missing_files": len(missing),
        "exclusions_40": len(excluded_paths),
        "verifier_status": verify_result["status"],
        "verifier_failures": verify_result["failures"],
        "unresolved_strong_garbage_train_candidates": verify_result[
            "unresolved_strong_garbage_train_candidates"
        ],
        "candidate_based_not_exhaustive_uniqueness": True,
        "protocol_freeze_auth_blockers": freeze_auth_fails,
        "artifact_violations": art,
        "failures": failures,
        "comment_checks": {
            "comment_10": "trained material mapping; appendix already recorded",
            "comment_13": "trainer writes run_config.json with optimizer, loss, LR, epochs, BN, EarlyStopping metric, val set",
            "comment_14": "EXP-005 comparison already exists; trainer writes class_weight.json from training labels",
            "comment_29": "trainer writes history.json for learning curves",
        },
        "reused_audits": [
            "committee_readiness_audit_2026_11_27",
            "exp011_corrected_integrity_2026_11_27",
            "leakage_audit_comment10_candidates_2026_11_26",
            "heldout_600_integrity_audit_2026_11_27 qualified close-out",
        ],
        "f10_freeze_authorized": False,
        "training_initiated": False,
        "table19_edited": False,
    }
    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
    (PREFLIGHT_DIR / "preflight.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    payload = run_preflight()
    print(json.dumps({k: payload[k] for k in (
        "status",
        "frozen",
        "training_authorized",
        "manifest_sha256",
        "train_n",
        "source_counts",
        "class_counts",
        "verifier_status",
        "failures",
        "protocol_freeze_auth_blockers",
        "missing_files",
        "exclusions_40",
        "unresolved_strong_garbage_train_candidates",
    )}, indent=2))
    if payload["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
