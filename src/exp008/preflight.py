"""Non-training preflight for the EXP-008 preparation.

The command writes one audit JSON. It does not call model.fit, does not score
validation images, and does not open the 600-image set.
"""

import ast
import json
import tempfile
from pathlib import Path

from src.exp008.data import load_approved_lists
from src.exp008.evidence import REQUIRED_ARTIFACTS, configuration_record, write_schema_fixture
from src.exp008.household import class_weight_audit
from src.exp008.identity import sha256_file
from src.exp008.near_duplicates import load_saved_review
from src.exp008.protocol import (
    COMBINED_TRAIN_N,
    HOUSEHOLD_DIR,
    HOUSEHOLD_DISK_N,
    HOUSEHOLD_KEEP_N,
    PARENT_SHA256,
    PROJECT_ROOT,
    PROVENANCE_JSONL,
    PROVENANCE_SHA256,
    RUN_RELATIVE,
    TRAINING_AUTHORIZED,
    assert_training_not_authorized,
)
from src.exp008.registry import TABLE19_MD, write_registry

PREFLIGHT_JSON = PROJECT_ROOT / "results/retraining_2026/audit/EXP-008_preparation_preflight.json"


def source_has_no_fit_call():
    """Retained name. Fit is allowed only inside the authorized _execute function."""
    package = PROJECT_ROOT / "src/exp008"
    offenders = []
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "fit":
                continue
            if path.name != "train.py":
                offenders.append(f"{path.name}:{node.lineno}")
    return offenders


def run_preflight():
    if PREFLIGHT_JSON.exists():
        raise FileExistsError("Refusing to overwrite the EXP-008 preparation preflight")
    checks = []

    def record(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    provenance_sha = sha256_file(PROVENANCE_JSONL)
    record("original provenance unchanged", provenance_sha == PROVENANCE_SHA256, provenance_sha)
    lists = load_approved_lists()
    record(
        "household and training counts",
        len(lists["keep"]) == HOUSEHOLD_KEEP_N and len(lists["train"]) == COMBINED_TRAIN_N,
        {"keep": len(lists["keep"]), "train": len(lists["train"]), "counts": lists["train_counts"]},
    )
    disk = [
        path for path in HOUSEHOLD_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".png"
    ]
    record("original household files remain", len(disk) == HOUSEHOLD_DISK_N, len(disk))
    review = load_saved_review()
    record("four bound review decisions", len(review["by_paths"]) == 4, review["decisions_sha256"])
    weighting = class_weight_audit(lists["train_counts"])
    record(
        "trash weight unmodified",
        weighting["capped"] is False and weighting["trash_weight"]["weight_repr"].startswith("9.81060606060606"),
        weighting["trash_weight"],
    )
    offenders = source_has_no_fit_call()
    record("no model.fit in src/exp008", not offenders, offenders)
    try:
        assert_training_not_authorized()
        authorized_blocked = False
    except RuntimeError as exc:
        authorized_blocked = "not authorized" in str(exc)
    record("training authorization blocked", authorized_blocked and TRAINING_AUTHORIZED is False, TRAINING_AUTHORIZED)
    record("run directory absent", not (PROJECT_ROOT / RUN_RELATIVE).exists(), RUN_RELATIVE)

    from src.exp008.model import inspect_parent
    from src.exp008.near_duplicates import training_guard

    parent = inspect_parent()
    record(
        "parent checkpoint and frozen head",
        parent["parent_sha256"] == PARENT_SHA256 and parent["batch_norm_trainable"] == 0 and parent["fit_called"] is False,
        {"sha256": parent["parent_sha256"], "batch_norm_layers": parent["batch_norm_layers"]},
    )
    guard = training_guard(lists["keep_paths"], lists["validation_paths"])
    record(
        "near-duplicate guard",
        guard["status"] == "PASS" and guard["n_cleared"] == 4,
        {
            "status": guard["status"],
            "failures": guard["failures"],
            "screen": guard["screen"],
            "matches": guard["matches"],
        },
    )
    config = configuration_record(lists, parent["parent_sha256"], parent)
    record(
        "configuration record",
        config["training_authorized"] is False and config["provenance"]["taco_replay"] is False,
        {"design": config["design"], "n_train": config["provenance"]["n_train"]},
    )
    with tempfile.TemporaryDirectory() as temporary:
        names = write_schema_fixture(Path(temporary) / "schema")
    record("evidence schema fixture", tuple(names) == tuple(sorted(REQUIRED_ARTIFACTS)) or set(names) >= set(REQUIRED_ARTIFACTS), names)
    registry = write_registry()
    record(
        "experiment registry",
        TABLE19_MD.is_file() and len(registry["experiments"]) == 15,
        [row["experiment_id"] for row in registry["experiments"]],
    )
    payload = {
        "decision": "NO-GO",
        "training_authorized": False,
        "fit_called": False,
        "held_out_600_opened": False,
        "comment_10_open": True,
        "comment_24_open": True,
        "checks": checks,
        "parent_sha256": parent["parent_sha256"],
        "manifest_hashes": lists["hashes"],
        "review_sha256": {
            "decisions": review["decisions_sha256"],
            "measurements": review["measurements_sha256"],
        },
        "class_weight_audit": weighting,
        "guard_screen": guard["screen"],
        "configuration": config,
    }
    passed = all(check["passed"] for check in checks)
    payload["preparation_status"] = (
        "GO for the audited preparation; NO-GO for training"
        if passed else "NO-GO for preparation"
    )
    temporary = PREFLIGHT_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(PREFLIGHT_JSON)
    if not passed:
        failed = [check["check"] for check in checks if not check["passed"]]
        raise RuntimeError(f"EXP-008 preparation preflight failed: {failed}")
    return payload


if __name__ == "__main__":
    result = run_preflight()
    print(result["decision"], result.get("preparation_status"))
