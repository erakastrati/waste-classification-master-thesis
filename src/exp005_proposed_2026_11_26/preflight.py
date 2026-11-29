"""Non-training preflight for the isolated EXP-005 configuration."""

import json

from src.exp005_proposed_2026_11_26.comparison import class_weight_values, comparison_record
from src.exp005_proposed_2026_11_26.data import (
    assert_confirmed_leaks_absent,
    load_training_inventory,
    verify_prepared_manifest,
    sha256_file,
)
from src.exp005_proposed_2026_11_26.model import describe_parent
from src.exp005_proposed_2026_11_26.protocol import (
    BATCH_SIZE,
    COMBINED_N,
    HISTORICAL_PACKAGE,
    HISTORICAL_PARENT_SHA256,
    HISTORICAL_TACO_N,
    HISTORICAL_VAL_SHA256,
    PROJECT_ROOT,
    RUN_ROOT,
)


def steps(n_images):
    return (n_images + BATCH_SIZE - 1) // BATCH_SIZE


def main():
    checks = []

    def record(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS" if ok else "FAIL"), name, detail, flush=True)

    paths, labels, val_paths, val_labels = load_training_inventory()
    record("combined training count", len(paths) == COMBINED_N, len(paths))
    record("validation count", len(val_paths) == 492, len(val_paths))
    record("label alignment", len(paths) == len(labels) and len(val_paths) == len(val_labels), "aligned")
    record(
        "batch steps",
        steps(len(paths)) == 178 and steps(len(val_paths)) == 16,
        f"train {steps(len(paths))} validation {steps(len(val_paths))}",
    )
    readable = sum((PROJECT_ROOT / path).is_file() for path in paths + val_paths)
    record("files present", readable == len(paths) + len(val_paths), readable)
    leaks = assert_confirmed_leaks_absent()
    record("confirmed leak exclusions", leaks["validation_bytes_remaining"] == 0, leaks)
    parent = describe_parent()
    contrast = tuple(parent["augmentation"]["random_contrast_factor"])
    record(
        "parent compatibility",
        parent["trainable_parameters"] == 164742 and contrast == (0, 0.2),
        parent,
    )
    historical = HISTORICAL_PACKAGE.read_text(encoding="utf-8")
    record(
        "historical package preserved",
        str(HISTORICAL_TACO_N) in historical
        and HISTORICAL_VAL_SHA256 in historical
        and HISTORICAL_PARENT_SHA256 in historical,
        "src/exp005/protocol.py still names the old TACO set, validation hash, and parent",
    )
    preserved = {
        "seed_42": sha256_file(PROJECT_ROOT / "experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras"),
        "seed_123": sha256_file(PROJECT_ROOT / "experiments/EXP-004/runs/seed_123_freeze_2026_11_21/published.keras"),
        "seed_456": sha256_file(PROJECT_ROOT / "experiments/EXP-004/runs/seed_456_freeze_2026_11_21/published.keras"),
    }
    record("three seed checkpoints preserved", len(set(preserved.values())) == 3, preserved)
    record("proposed run directory absent", not RUN_ROOT.exists(), str(RUN_ROOT))
    from src.exp005_proposed_2026_11_26.protocol import (
        PREPARED_MANIFEST_DIR,
        MANIFESTS_FROZEN,
        CLASS_WEIGHTS_CALCULATED,
        EXECUTION_AUTHORIZED,
        DOWNSTREAM_ACTIVATED,
        PARENT_RELATIVE,
        PARENT_SHA256,
    )

    summary = verify_prepared_manifest()

    record(
        "frozen manifest and file integrity",
        MANIFESTS_FROZEN and summary["frozen"],
        summary["manifest_sha256"],
    )

    record(
        "parent checkpoint hash",
        sha256_file(PROJECT_ROOT / PARENT_RELATIVE) == PARENT_SHA256,
        PARENT_SHA256,
    )

    weights_path = PREPARED_MANIFEST_DIR / "class_weights.json"
    saved = json.loads(weights_path.read_text())
    computed = class_weight_values()

    keys = ("index", "class", "count", "numerator", "denominator", "weight")

    weights_ok = (
        CLASS_WEIGHTS_CALCULATED
        and sha256_file(weights_path) == summary["class_weights_sha256"]
        and saved["manifest_sha256"] == computed["manifest_sha256"]
        and len(saved["weights"]) == len(computed["weights"]) == 6
        and all(
            all(a[k] == b[k] for k in keys)
            for a, b in zip(saved["weights"], computed["weights"])
        )
    )

    record("class weights verified", weights_ok, saved["weights"])

    record(
        "execution and downstream blocked",
        not EXECUTION_AUTHORIZED and not DOWNSTREAM_ACTIVATED,
        "No training or downstream activation authorized",
    )
    payload = {"ok": all(item["ok"] for item in checks), "checks": checks}
    out = PROJECT_ROOT / "results/retraining_2026/audit/exp005_frozen_preflight_2026_11_26"
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("PREFLIGHT", "PASS" if payload["ok"] else "FAIL", len(checks))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
