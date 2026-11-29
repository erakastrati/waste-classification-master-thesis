"""Write an unfrozen proposed-membership audit record. Does not freeze or train."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from .membership import audit_payload, load_contaminated_rows, propose_rows
from .protocol import PROJECT_ROOT, VISUAL_TRAIN_SIDE_REGISTER
from .registers import load_registers, sha256_file
from .verifier import verify, verify_contaminated_manifest

AUDIT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/audit/exp011_corrected_integrity_2026_11_27"
)
PROPOSAL_JSON = AUDIT_DIR / "proposed_membership.json"
RECONCILIATION_JSON = AUDIT_DIR / "training_side_reconciliation.json"


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if PROPOSAL_JSON.exists():
        prior = json.loads(PROPOSAL_JSON.read_text(encoding="utf-8"))
        prior_n = prior.get("proposed_training_images")
        if prior_n and prior_n != 16538:
            backup = AUDIT_DIR / f"proposed_membership_{prior_n}_before_visual_25.json"
            if not backup.exists():
                shutil.copy2(PROPOSAL_JSON, backup)
    if RECONCILIATION_JSON.exists():
        prior_rec = json.loads(RECONCILIATION_JSON.read_text(encoding="utf-8"))
        if prior_rec.get("n_confirmed_train_side") == 6:
            backup = AUDIT_DIR / "training_side_reconciliation_before_visual_25.json"
            if not backup.exists():
                shutil.copy2(RECONCILIATION_JSON, backup)

    registers = load_registers()
    contaminated = load_contaminated_rows()
    proposal = propose_rows(contaminated, registers)
    contaminated_result = verify_contaminated_manifest()
    proposed_result = verify(
        proposal["rows"],
        manifest_sha256="proposed-not-frozen",
    )
    payload = audit_payload(proposal, proposed_result)
    payload["created_at"] = datetime.now(timezone.utc).isoformat()
    payload["contaminated_verifier_status"] = contaminated_result["status"]
    payload["contaminated_leak_n"] = len(contaminated_result["leak_garbage_paths"])
    payload["contaminated_remaining_train_side_n"] = len(
        contaminated_result["remaining_confirmed_train_side_copies"]
    )
    PROPOSAL_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    visual = registers["train_side_visual_confirmed"]
    excluded = proposal["exclusions"]["excluded_from_contaminated_manifest"]
    reconciliation = {
        "contaminated_training_images": len(contaminated),
        "proposed_training_images": proposal["training_images"],
        "proposed_validation_images": proposal["validation_images"],
        "source_counts": proposal["source_counts"],
        "class_counts": proposal["class_counts"],
        "class_weights": proposal["class_weights"],
        "val_leaks_in_contaminated_n": len(
            proposal["exclusions"]["val_leaks_in_contaminated"]
        ),
        "sha_train_side_in_contaminated_n": len(
            proposal["exclusions"]["sha_train_side_in_contaminated"]
        ),
        "visual_train_side_in_contaminated_n": len(
            proposal["exclusions"]["visual_train_side_in_contaminated"]
        ),
        "excluded_from_contaminated_n": len(excluded),
        "excluded_from_contaminated_unique": len(set(excluded)),
        "confirmed_train_side_sha_copies": registers["train_side_from_omitted_val"],
        "n_confirmed_train_side_sha": len(registers["train_side_from_omitted_val"]),
        "confirmed_train_side_visual_copies": visual,
        "n_confirmed_train_side_visual": len(visual),
        "training_side_redundancy_not_train_validation_leakage": True,
        "candidate_based_not_exhaustive_uniqueness": True,
        "conflicts_reconciled": registers["conflicts"],
        "proposed_verifier_status": proposed_result["status"],
        "proposed_failures": proposed_result["failures"],
        "manifest_frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "proposed_membership_sha256": sha256_file(PROPOSAL_JSON),
        "visual_register_sha256": sha256_file(VISUAL_TRAIN_SIDE_REGISTER),
    }
    RECONCILIATION_JSON.write_text(
        json.dumps(reconciliation, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "proposed_training_images": proposal["training_images"],
                "source_counts": proposal["source_counts"],
                "class_counts": proposal["class_counts"],
                "excluded_from_contaminated": len(excluded),
                "unique_excluded": len(set(excluded)),
                "val_leaks": len(proposal["exclusions"]["val_leaks_in_contaminated"]),
                "sha_train_side": len(
                    proposal["exclusions"]["sha_train_side_in_contaminated"]
                ),
                "visual_train_side": len(
                    proposal["exclusions"]["visual_train_side_in_contaminated"]
                ),
                "unresolved": len(proposal["unresolved_strong_garbage_train_candidates"]),
                "proposed_verifier_status": proposed_result["status"],
                "proposed_failures": proposed_result["failures"],
                "contaminated_verifier_status": contaminated_result["status"],
                "frozen": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
