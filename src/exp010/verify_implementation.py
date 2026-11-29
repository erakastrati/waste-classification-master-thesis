"""Non-computation verification of the EXP-010 gates.

This command hashes the three frozen checkpoints, their prediction tables,
the TrashNet manifests, and the corrected lineage records. It checks that
the saved tables describe the same 501 images. It does not average those
probabilities, call run(), or open the 600-image set.
"""

import json

from src.exp009.integrity import assert_lineage_records, assert_trashnet_split
from src.exp010.integrity import assert_member_files, assert_output_available
from src.exp010.protocol import (
    COMPUTATION_EXECUTION_AUTHORIZED,
    MEMBERS,
    OUTPUT_RELATIVE,
    PROJECT_ROOT,
)
from src.exp010.readiness import exp010_ready_to_register

REPORT = PROJECT_ROOT / "results/retraining_2026/audit/EXP-010_implementation_preflight.json"


def main():
    if REPORT.exists():
        raise FileExistsError("Refusing to overwrite the EXP-010 implementation preflight")
    if COMPUTATION_EXECUTION_AUTHORIZED:
        raise RuntimeError("Computation execution is enabled during a non-computation verification")
    if (PROJECT_ROOT / OUTPUT_RELATIVE).exists():
        raise RuntimeError("The EXP-010 output directory already exists")
    val_paths = assert_trashnet_split()
    lineage = assert_lineage_records()
    checked = assert_member_files(val_paths)
    stack = checked.pop("probability_stack")
    if tuple(stack.shape) != (3, 501, 6) or checked["ensemble_averaged"] is not False:
        raise RuntimeError("EXP-010 verification did not stop before averaging")
    del stack
    output = assert_output_available()
    payload = {
        "decision": "GO",
        "implementation_status": "GO for one future authorized 501-image ensemble computation",
        "computation_executed": False,
        "ensemble_averaged": False,
        "fit_called": False,
        "checkpoint_written": False,
        "tta_applied": False,
        "weights_optimized": False,
        "held_out_600_opened": False,
        "historical_78_used": False,
        "source_execution_flag": False,
        "output_directory": str(output.relative_to(PROJECT_ROOT)),
        "output_directory_exists": False,
        "n_validation": len(val_paths),
        "members": checked["members"],
        "lineage_sha256": lineage,
        "exp010_registered_as_completed": exp010_ready_to_register(),
        "comment_10_open": True,
        "comment_24_open": True,
        "table19_600_image_cell": "empty",
        "methodological_deviation": (
            "Original-view equal-weight average of the three corrected "
            "role-mapped checkpoints. Not historical three-model TTA."
        ),
        "requirements": {
            "comment_10": "open; thesis text is not updated",
            "comment_24": "open; EXP-006 and EXP-010 have no corrected 600-image evaluation",
            "fixed_membership": [member["role"] for member in MEMBERS],
            "equal_weights": "1/3",
            "paired_test": "exact two-sided McNemar against saved EXP-008 predictions, not yet computed",
            "per_image_evidence": "writer ready; ensemble_predictions.csv not created",
            "class_weights": "training provenance recorded; null at inference",
            "held_out_independence": "600-image paths rejected and not opened",
            "table19": "EXP-010 remains not started; 600-image cell empty",
            "exp011_exp012": "not started by this implementation",
        },
    }
    passed = (
        payload["exp010_registered_as_completed"] is False
        and len(val_paths) == 501
        and [member["checkpoint_sha256"] for member in checked["members"]] == [
            member["checkpoint_sha256"] for member in MEMBERS
        ]
        and checked["members"][2]["class_weights"]["trash"] == 9.81060606060606
    )
    if not passed:
        payload["decision"] = "NO-GO"
        payload["implementation_status"] = "NO-GO"
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    if not passed:
        raise RuntimeError("EXP-010 implementation verification failed")
    print(payload["decision"], payload["implementation_status"])


if __name__ == "__main__":
    main()
