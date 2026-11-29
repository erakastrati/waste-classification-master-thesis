"""Readiness review: coverage binding and non-held-out controls. Does not open the 600."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from .audit import planned_inventory
from .coverage import bind_universe
from .controls import run_all_controls
from .execute import require_authorization
from .protocol import (
    FORBIDDEN_OUTPUTS,
    HELD_OUT_600_AUTHORIZED,
    OUTPUT_DIR,
    PROJECT_ROOT,
    READINESS_DIR,
    REMEDIATION_POLICY,
)
from .universe import build_universe, fill_missing_file_hashes


def estimate_runtime(control_pairs: int, control_seconds: float) -> dict:
    naive_seconds_per_pair = control_seconds / max(control_pairs, 1)
    n_images = 600 + 22100
    taco_pairs = 600 * (3652 + 1483)
    class_pairs = 600 * ((2016 + 492 + 3652 + 5657 + 5213 + 3587) / 6)
    extract_hours = (n_images * 0.08) / 3600
    match_hours = ((taco_pairs + class_pairs) * 0.002) / 3600
    hash_hours = 0.6
    workers = 8
    return {
        "control_full_pipeline_seconds_per_pair": naive_seconds_per_pair,
        "estimated_taco_exhaustive_sift_pairs": taco_pairs,
        "estimated_class_stratified_sift_pairs": int(class_pairs),
        "estimated_hours_extract_once_then_match_single_process": round(
            hash_hours + extract_hours + match_hours, 1
        ),
        "estimated_hours_extract_once_then_match_8_workers": round(
            hash_hours + (extract_hours + match_hours) / 5, 1
        ),
        "naive_full_compare_hours_is_not_the_plan": round(
            (taco_pairs + class_pairs) * naive_seconds_per_pair / 3600, 1
        ),
        "note": (
            "Authorized execution should extract SIFT once per image, then match. "
            "Naive per-pair full compare (hash+ZNCC+SIFT+crop on every pair) is not the plan. "
            f"Eight-worker estimate assumes ~{workers} workers with imperfect scaling."
        ),
    }


def run_readiness() -> dict:
    try:
        require_authorization()
        raise RuntimeError("Readiness must not run while held-out authorization is granted")
    except RuntimeError as exc:
        if "not authorized" not in str(exc) and "authorization record" not in str(exc).lower():
            raise
    started = time.time()
    universe = build_universe()
    fill_missing_file_hashes(universe["members"])
    coverage = bind_universe(universe["members"])
    control_started = time.time()
    controls = run_all_controls()
    control_seconds = time.time() - control_started
    control_pairs = (
        controls["positive"]["n_positive_pairs"]
        + controls["crop_source"]["n"] * 13
        + controls["negative"]["n_pairs"]
    )
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "held_out_600_authorized": HELD_OUT_600_AUTHORIZED,
        "held_out_600_accessed": False,
        "classifier_loaded": False,
        "accuracy_f1_confidence_rankings": False,
        "manifest_frozen": False,
        "training_started": False,
        "output_dir": READINESS_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "future_authorized_output_dir": OUTPUT_DIR.relative_to(PROJECT_ROOT).as_posix(),
        "forbidden_overwrite": list(FORBIDDEN_OUTPUTS),
        "planned_inventory": planned_inventory(),
        "universe": universe["counts"],
        "taco_pixel_relation": universe["taco_pixel_relation"],
        "inference_only_exposure": universe["inference_only_exposure"],
        "coverage": {
            "method": coverage["method"],
            "file_or_pixel_bound": coverage["bound"],
            "unbound": coverage["unbound"],
            "by_dataset": coverage["by_dataset"],
            "galleries": coverage["galleries"],
            "methodological_gap": coverage["methodological_gap"],
        },
        "controls": {
            "positive": {
                key: value for key, value in controls["positive"].items()
                if key != "details"
            },
            "crop_source": {
                key: value for key, value in controls["crop_source"].items()
                if key != "rows"
            },
            "negative": controls["negative"],
            "hash_gated_retrieval_exclusive": False,
        },
        "control_details_positive": controls["positive"]["details"],
        "control_details_crop_source": controls["crop_source"]["rows"],
        "remediation_policy": REMEDIATION_POLICY,
        "future_authorized_command": (
            "./venv/bin/python -m "
            "src.data_audit.heldout_600_integrity_audit_2026_11_27.execute"
        ),
        "runtime_estimate": estimate_runtime(control_pairs, control_seconds),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    READINESS_DIR.mkdir(parents=True, exist_ok=True)
    (READINESS_DIR / "readiness.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        key: payload[key]
        for key in (
            "held_out_600_accessed",
            "universe",
            "taco_pixel_relation",
            "coverage",
            "controls",
            "runtime_estimate",
            "future_authorized_command",
            "elapsed_seconds",
        )
    }
    (READINESS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run_readiness()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
