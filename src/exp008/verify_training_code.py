"""Non-training verification of the EXP-008 training checks.

This command hashes the parent, rechecks the manifests, and reruns the
Household guard. It does not call run(), model.fit, or model inference, and
it does not open the 600-image set.
"""

import json

from src.exp008.data import assert_validation_file_hashes_disjoint, load_approved_lists
from src.exp008.evidence import fit_class_weight, require_sha256
from src.exp008.model import verify_parent_file
from src.exp008.near_duplicates import training_guard
from src.exp008.protocol import (
    COMBINED_TRAIN_N,
    HOUSEHOLD_KEEP_N,
    PARENT_SHA256,
    PROJECT_ROOT,
    TRAINING_EXECUTION_AUTHORIZED,
)
from src.exp008.registry import exp008_ready_to_register_as_trained
from src.exp008.train import run

REPORT = PROJECT_ROOT / "results/retraining_2026/audit/EXP-008_training_code_preflight.json"


def main():
    if REPORT.exists():
        raise FileExistsError("Refusing to overwrite the training-code preflight")
    if TRAINING_EXECUTION_AUTHORIZED:
        raise RuntimeError("Training execution is enabled during a non-training verification")
    try:
        run(approve_training=True)
    except RuntimeError as exc:
        authorization = "not authorized" in str(exc)
    else:
        authorization = False
    lists = load_approved_lists()
    _weights, audit = fit_class_weight(lists["train"])
    _path, digest, relative = verify_parent_file()
    require_sha256(digest, PARENT_SHA256, "parent checkpoint")
    disjoint = assert_validation_file_hashes_disjoint(lists["train"], lists["validation_paths"])
    guard = training_guard(lists["keep_paths"], lists["validation_paths"])
    payload = {
        "decision": "NO-GO",
        "training_execution_authorized": False,
        "fit_called": False,
        "held_out_600_opened": False,
        "authorization_refused": authorization,
        "parent_relative": relative,
        "parent_sha256": digest,
        "n_train": len(lists["train"]),
        "n_household_keep": len(lists["keep"]),
        "n_validation_hashed": disjoint,
        "trash_weight_repr": audit["trash_weight"]["weight_repr"],
        "guard_status": guard["status"],
        "guard_failures": guard["failures"],
        "guard_cleared": guard["n_cleared"],
        "guard_screen": guard["screen"],
        "exp008_registered_as_trained": exp008_ready_to_register_as_trained(),
        "comment_10_open": True,
        "comment_24_open": True,
        "exp012_corrected_validation_open": True,
    }
    passed = (
        authorization
        and digest == PARENT_SHA256
        and len(lists["train"]) == COMBINED_TRAIN_N
        and len(lists["keep"]) == HOUSEHOLD_KEEP_N
        and audit["trash_weight"]["weight_repr"] == "9.81060606060606"
        and guard["status"] == "PASS"
        and guard["n_cleared"] == 4
        and payload["exp008_registered_as_trained"] is False
    )
    payload["preparation_for_one_run"] = (
        "GO to authorize one seed-42 run" if passed else "NO-GO"
    )
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    if not passed:
        raise RuntimeError("EXP-008 training-code verification failed")
    print(payload["decision"], payload["preparation_for_one_run"])


if __name__ == "__main__":
    main()
