"""Authorized held-out integrity audit entry.

This module does not score a classifier and does not freeze EXP-011.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .protocol import (
    AUTHORIZATION_RECORD,
    EXECUTE_HELD_OUT_GLOB,
    EXP007_MANIFEST,
    HELD_OUT_600_AUTHORIZED,
    HELD_OUT_ROOT,
    HASH_T,
    LOW_KEYPOINT,
    MEAN_DESC_TOPK,
    OUTPUT_DIR,
    PROJECT_ROOT,
    PROTOCOL_DOCUMENT,
    PROPOSED_EXP011_MEMBERSHIP,
    REMEDIATION_POLICY,
    REVIEW_TEMPLATE,
    REVIEW_ZNCC,
    SIFT_STRONG,
    SIFT_WEAK,
    SIX_CLASSES,
    STRONG_TEMPLATE,
    TACO_CROP_MANIFEST,
    TACO_INCLUDED,
    TRAIN_SPLIT,
    VAL_SPLIT,
    WIDE_HASH_T,
    WORKERS,
)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_authorization() -> dict:
    if HELD_OUT_600_AUTHORIZED is not True:
        raise RuntimeError(
            "Held-out 600-image audit is not authorized. "
            f"Do not open {HELD_OUT_ROOT}."
        )
    if not AUTHORIZATION_RECORD.is_file():
        raise RuntimeError(
            "Authorization flag is True but no authorization record exists at "
            f"{AUTHORIZATION_RECORD.relative_to(PROJECT_ROOT)}"
        )
    payload = json.loads(AUTHORIZATION_RECORD.read_text(encoding="utf-8"))
    if payload.get("authorized") is not True:
        raise RuntimeError("Authorization record does not grant the held-out audit")
    if payload.get("integrity_only") is not True:
        raise RuntimeError("Authorization is not integrity-only")
    if payload.get("classifier_evaluation") is True:
        raise RuntimeError("Classifier evaluation is forbidden during the integrity audit")
    if payload.get("accuracy_or_f1") is True:
        raise RuntimeError("Accuracy/F1 reporting is forbidden during the integrity audit")
    if payload.get("gate_closed") is True:
        raise RuntimeError("Authorization gate is closed")
    return payload


def verify_environment() -> dict:
    if "tensorflow" in sys.modules or "keras" in sys.modules:
        raise RuntimeError("Classifier libraries are loaded; aborting integrity audit")
    import cv2
    import numpy
    import PIL
    import scipy

    return {
        "executable": sys.executable,
        "version": sys.version.split()[0],
        "numpy": numpy.__version__,
        "cv2": cv2.__version__,
        "PIL": PIL.__version__,
        "scipy": scipy.__version__,
        "tensorflow_loaded": False,
        "keras_loaded": False,
        "workers": WORKERS,
    }


def write_authorization_record() -> dict:
    package = Path(__file__).resolve().parent
    detector_files = [
        package / "protocol.py",
        package / "detect.py",
        package / "retrieve.py",
        package / "pipeline.py",
        package / "features.py",
        package / "execute.py",
        package / "universe.py",
    ]
    manifests = {
        "proposed_exp011_membership": PROPOSED_EXP011_MEMBERSHIP,
        "exp007_training_manifest": EXP007_MANIFEST,
        "frozen_train_split": TRAIN_SPLIT,
        "frozen_val_split": VAL_SPLIT,
        "taco_included_crops": TACO_INCLUDED,
        "taco_crop_manifest": TACO_CROP_MANIFEST,
        "research_integrity_protocol": PROTOCOL_DOCUMENT,
    }
    payload = {
        "authorized": True,
        "integrity_only": True,
        "classifier_evaluation": False,
        "accuracy_or_f1": False,
        "training": False,
        "exp011_freeze": False,
        "checkpoint_selection": False,
        "dataset_modification": False,
        "delete_or_replace_held_out_images": False,
        "author": "thesis author",
        "authorized_at": datetime.now(timezone.utc).isoformat(),
        "permitted_scope": (
            "Integrity-only duplicate audit of the 600 Real World Dataset photographs "
            "versus the 22,100-record comparison universe, including the unfrozen "
            "16,538-image EXP-011 proposal and inherited EXP-007 RealWaste exposures."
        ),
        "held_out_root": HELD_OUT_ROOT,
        "protocol_version": {
            "path": PROTOCOL_DOCUMENT.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256_path(PROTOCOL_DOCUMENT),
        },
        "detector_configuration": {
            "files": {
                path.name: _sha256_path(path) for path in detector_files
            },
            "constants": {
                "HASH_T": HASH_T,
                "WIDE_HASH_T": WIDE_HASH_T,
                "REVIEW_ZNCC": REVIEW_ZNCC,
                "SIFT_STRONG": SIFT_STRONG,
                "SIFT_WEAK": SIFT_WEAK,
                "LOW_KEYPOINT": LOW_KEYPOINT,
                "MEAN_DESC_TOPK": MEAN_DESC_TOPK,
                "REVIEW_TEMPLATE": REVIEW_TEMPLATE,
                "STRONG_TEMPLATE": STRONG_TEMPLATE,
                "WORKERS": WORKERS,
                "classes": list(SIX_CLASSES),
            },
        },
        "universe_manifests": {
            name: {
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": _sha256_path(path),
            }
            for name, path in manifests.items()
        },
        "gate_closed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = AUTHORIZATION_RECORD.with_name(AUTHORIZATION_RECORD.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(AUTHORIZATION_RECORD)
    return payload


def execute() -> dict:
    auth = require_authorization()
    if EXECUTE_HELD_OUT_GLOB is not True:
        raise RuntimeError(
            f"Held-out globbing remains disabled. Do not open {HELD_OUT_ROOT}."
        )
    environment = verify_environment()
    from .pipeline import load_held_out_queries, run_pipeline
    from .universe import build_universe

    universe = build_universe()
    gallery = universe["members"]
    if universe["counts"]["comparison_records"] != 22100:
        raise RuntimeError(
            f"Comparison universe is {universe['counts']['comparison_records']}, expected 22100"
        )
    if any(HELD_OUT_ROOT in str(row.get("path") or "") for row in gallery):
        raise RuntimeError("Gallery leaked a held-out path")
    queries = load_held_out_queries()
    if len(queries) != 600:
        raise RuntimeError(f"Query count is {len(queries)}, expected 600")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    start_record = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "authorization_sha256": _sha256_path(AUTHORIZATION_RECORD),
        "query_n": len(queries),
        "gallery_n": len(gallery),
        "universe_counts": universe["counts"],
        "classifier_evaluation": False,
        "manifest_frozen": False,
        "training": False,
    }
    (OUTPUT_DIR / "execution_start.json").write_text(
        json.dumps(start_record, indent=2) + "\n", encoding="utf-8"
    )
    report = run_pipeline(
        queries,
        gallery,
        OUTPUT_DIR,
        allow_held_out=True,
        resume=True,
    )
    elapsed = time.time() - started
    complete = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "elapsed_hours": round(elapsed / 3600, 3),
        "query_n": len(queries),
        "gallery_n": len(gallery),
        "findings": report.get("findings"),
        "classifier_evaluation": False,
        "accuracy_f1_confidence_rankings": False,
        "manifest_frozen": False,
        "training": False,
        "held_out_images_modified": False,
        "remediation_policy": {
            "do_not_automatically_remove_test_images": REMEDIATION_POLICY["do_not_automatically_remove_test_images"],
            "do_not_automatically_retrain": REMEDIATION_POLICY["do_not_automatically_retrain"],
            "do_not_select_checkpoints_from_held_out": REMEDIATION_POLICY["do_not_select_checkpoints_from_held_out"],
            "if_confirmed_in": REMEDIATION_POLICY["if_confirmed_in"],
            "inference_only_also_affected": REMEDIATION_POLICY["inference_only_also_affected"],
            "overlap_kinds": list(REMEDIATION_POLICY["overlap_kinds"].keys()),
        },
        "authorization_author": auth.get("author"),
        "authorization_scope": auth.get("permitted_scope"),
    }
    (OUTPUT_DIR / "execution_complete.json").write_text(
        json.dumps(complete, indent=2) + "\n", encoding="utf-8"
    )
    return complete


def future_execution_command() -> str:
    return (
        "After explicit integrity-only authorization, set "
        "HELD_OUT_600_AUTHORIZED=True and EXECUTE_HELD_OUT_GLOB=True in "
        "src/data_audit/heldout_600_integrity_audit_2026_11_27/protocol.py, "
        "write results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/"
        "authorization.json with authorized=true, integrity_only=true, "
        "classifier_evaluation=false, accuracy_or_f1=false, then run:\n"
        "python -m src.data_audit.heldout_600_integrity_audit_2026_11_27.execute"
    )


def main() -> None:
    if "--write-authorization" in sys.argv:
        payload = write_authorization_record()
        print(json.dumps({"wrote": AUTHORIZATION_RECORD.as_posix(), "authorized": payload["authorized"]}, indent=2))
        return
    result = execute()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
