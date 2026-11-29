"""Non-inference verification of the EXP-009 gates.

This command hashes the frozen parent, the baseline predictions, the TrashNet
manifests, and the corrected dataset inventories. It does not call run(),
load the checkpoint, or open the 600-image set.
"""

import json

from src.exp009.integrity import (
    assert_lineage_records,
    assert_output_available,
    assert_parent_and_baseline,
    assert_trashnet_split,
)
from src.exp009.protocol import (
    INFERENCE_EXECUTION_AUTHORIZED,
    OUTPUT_RELATIVE,
    PROJECT_ROOT,
)
from src.exp009.readiness import exp009_ready_to_register

REPORT = PROJECT_ROOT / "results/retraining_2026/audit/EXP-009_implementation_preflight.json"


def main():
    if REPORT.exists():
        raise FileExistsError("Refusing to overwrite the EXP-009 implementation preflight")
    if INFERENCE_EXECUTION_AUTHORIZED:
        raise RuntimeError("Inference execution is enabled during a non-inference verification")
    if (PROJECT_ROOT / OUTPUT_RELATIVE).exists():
        raise RuntimeError("The EXP-009 output directory already exists")
    val_paths = assert_trashnet_split()
    lineage = assert_lineage_records()
    parent = assert_parent_and_baseline()
    output = assert_output_available()
    payload = {
        "decision": "NO-GO",
        "implementation_status": "GO for one future authorized 501-image inference run",
        "inference_executed": False,
        "fit_called": False,
        "held_out_600_opened": False,
        "historical_78_used": False,
        "source_execution_flag": False,
        "output_directory": str(output.relative_to(PROJECT_ROOT)),
        "output_directory_exists": False,
        "n_validation": len(val_paths),
        "checkpoint_sha256": parent["checkpoint_sha256"],
        "baseline_predictions_sha256": parent["baseline_predictions_sha256"],
        "class_weights": parent["class_weights"],
        "inference_class_weight": None,
        "lineage_sha256": lineage,
        "exp009_registered_as_completed": exp009_ready_to_register(),
        "comment_10_open": True,
        "comment_24_open": True,
        "screen_limit": (
            "Identity-only perceptual screen. Exact path disjointness was "
            "rechecked. Rotated, cropped, and semantic duplicates remain unresolved."
        ),
    }
    passed = (
        payload["checkpoint_sha256"] == "45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90"
        and len(val_paths) == 501
        and parent["class_weights"]["trash"] == 9.81060606060606
        and payload["exp009_registered_as_completed"] is False
    )
    if not passed:
        payload["implementation_status"] = "NO-GO"
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    if not passed:
        raise RuntimeError("EXP-009 implementation verification failed")
    print(payload["decision"], payload["implementation_status"])


if __name__ == "__main__":
    main()
