"""Live integrity preflight immediately before the one authorized EXP-008 run.

This command hashes every pinned manifest, review file, and the parent
checkpoint. It does not set the execution flag, call model.fit, or open the
600-image set. It refuses to overwrite an existing report.
"""

import json

from src.exp008.data import assert_validation_file_hashes_disjoint, load_approved_lists
from src.exp008.evidence import fit_class_weight, require_sha256
from src.exp008.identity import sha256_file
from src.exp008.model import verify_parent_file
from src.exp008.near_duplicates import training_guard
from src.exp008.protocol import (
    COMBINED_TRAIN_N,
    DECISIONS_PATH,
    DECISIONS_SHA256,
    HOUSEHOLD_KEEP_N,
    KEEP_JSONL,
    KEEP_JSONL_SHA256,
    MEASUREMENTS_PATH,
    MEASUREMENTS_SHA256,
    PARENT_SHA256,
    POLICY_JSON,
    POLICY_JSON_SHA256,
    PROJECT_ROOT,
    PROVENANCE_JSONL,
    PROVENANCE_SHA256,
    RUN_RELATIVE,
    TRAIN_JSONL,
    TRAIN_JSONL_SHA256,
    TRAIN_TXT_SHA256,
    TRAINING_EXECUTION_AUTHORIZED,
    VAL_TXT_SHA256,
    EXCLUDE_JSONL,
    EXCLUDE_JSONL_SHA256,
)
from src.retraining.protocol import TRAIN_MANIFEST, VAL_MANIFEST

REPORT = PROJECT_ROOT / "results/retraining_2026/audit/EXP-008_execution_preflight.json"

PINNED = (
    (TRAIN_MANIFEST, TRAIN_TXT_SHA256, "TrashNet train manifest"),
    (VAL_MANIFEST, VAL_TXT_SHA256, "TrashNet validation manifest"),
    (KEEP_JSONL, KEEP_JSONL_SHA256, "Household keep manifest"),
    (EXCLUDE_JSONL, EXCLUDE_JSONL_SHA256, "Household exclude manifest"),
    (POLICY_JSON, POLICY_JSON_SHA256, "Household policy"),
    (TRAIN_JSONL, TRAIN_JSONL_SHA256, "Design A training manifest"),
    (DECISIONS_PATH, DECISIONS_SHA256, "Household review decisions"),
    (MEASUREMENTS_PATH, MEASUREMENTS_SHA256, "Household review measurements"),
    (PROVENANCE_JSONL, PROVENANCE_SHA256, "Comment 10 provenance"),
)


def main():
    if REPORT.exists():
        raise FileExistsError("Refusing to overwrite the execution preflight")
    if TRAINING_EXECUTION_AUTHORIZED:
        raise RuntimeError("The source execution flag is already enabled")
    if (PROJECT_ROOT / RUN_RELATIVE).exists():
        raise RuntimeError("The EXP-008 run directory already exists")
    hashes = {}
    for path, expected, label in PINNED:
        digest = sha256_file(path)
        require_sha256(digest, expected, label)
        hashes[label] = digest
    lists = load_approved_lists()
    _weights, audit = fit_class_weight(lists["train"])
    _path, parent_digest, parent_relative = verify_parent_file()
    require_sha256(parent_digest, PARENT_SHA256, "parent checkpoint")
    n_validation = assert_validation_file_hashes_disjoint(
        lists["train"], lists["validation_paths"]
    )
    guard = training_guard(lists["keep_paths"], lists["validation_paths"])
    require_sha256(guard["decisions_sha256"], DECISIONS_SHA256, "guard decisions")
    require_sha256(guard["measurements_sha256"], MEASUREMENTS_SHA256, "guard measurements")
    passed = (
        len(lists["train"]) == COMBINED_TRAIN_N
        and len(lists["keep"]) == HOUSEHOLD_KEEP_N
        and n_validation == 501
        and audit["trash_weight"]["weight_repr"] == "9.81060606060606"
        and audit["capped"] is False
        and guard["status"] == "PASS"
        and guard["failures"] == []
        and guard["n_cleared"] == 4
        and parent_digest == PARENT_SHA256
    )
    payload = {
        "decision": "GO" if passed else "NO-GO",
        "training_started": False,
        "fit_called": False,
        "held_out_600_opened": False,
        "source_execution_flag": False,
        "run_directory_exists": False,
        "parent_relative": parent_relative,
        "parent_sha256": parent_digest,
        "pinned_sha256": hashes,
        "n_train": len(lists["train"]),
        "n_household_keep": len(lists["keep"]),
        "n_validation_hashed": n_validation,
        "train_counts": lists["train_counts"],
        "trash_weight_repr": audit["trash_weight"]["weight_repr"],
        "class_weight_capped": audit["capped"],
        "guard_status": guard["status"],
        "guard_failures": guard["failures"],
        "guard_cleared": guard["n_cleared"],
        "guard_screen": guard["screen"],
    }
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    if not passed:
        raise RuntimeError("EXP-008 execution preflight failed")
    print(payload["decision"])


if __name__ == "__main__":
    main()
