"""Write the unfrozen 16,538-image EXP-011 training CSV.

Does not freeze membership, authorize training, or overwrite the 16,578 CSV.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .membership import load_contaminated_rows, propose_rows
from .protocol import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    CONTAMINATED_MANIFEST,
    CONTAMINATED_MANIFEST_SHA256,
    HELD_OUT_MARKERS,
    PROJECT_ROOT,
    VAL_SPLIT,
    VAL_SPLIT_SHA256,
)
from .registers import load_registers, sha256_file

OUT_DIR = PROJECT_ROOT / (
    "results/retraining_2026/manifests/exp011_proposed_16538_2026_11_27"
)
EXCLUSIONS_40 = PROJECT_ROOT / (
    "results/retraining_2026/audit/comment10_mapping_decision_2026_11_27/"
    "exclusions_40.csv"
)
EXPECTED_COUNTS = {
    "cardboard": 2061,
    "glass": 2615,
    "metal": 2219,
    "paper": 2416,
    "plastic": 6189,
    "trash": 1038,
}
EXPECTED_SOURCES = {
    "TrashNet": 2016,
    "TACO": 3652,
    "Household": 5657,
    "Garbage v2": 5213,
}


def _guard(text: str) -> None:
    lower = text.lower()
    for marker in HELD_OUT_MARKERS:
        if marker in lower:
            raise RuntimeError(f"Held-out marker in path: {text}")


def main() -> None:
    if sha256_file(CONTAMINATED_MANIFEST) != CONTAMINATED_MANIFEST_SHA256:
        raise RuntimeError("Contaminated 16,578 CSV hash changed; refusing to write")
    if OUT_DIR.exists() and (OUT_DIR / "training_manifest.csv").exists():
        raise RuntimeError(f"Refusing to overwrite {OUT_DIR}")

    registers = load_registers()
    contaminated = load_contaminated_rows()
    proposal = propose_rows(contaminated, registers)
    drop = set(proposal["exclusions"]["excluded_from_contaminated_manifest"])
    documented = list(csv.DictReader(EXCLUSIONS_40.open(encoding="utf-8")))
    documented_paths = [row["relative_path"] for row in documented]
    if set(documented_paths) != drop:
        raise RuntimeError("Documented 40 exclusions do not match derived drop set")
    if len(documented_paths) != 40 or len(drop) != 40:
        raise RuntimeError("Exclusion count is not 40")

    kept = [row for row in contaminated if row["relative_path"] not in drop]
    if len(kept) != 16538:
        raise RuntimeError(f"Kept rows {len(kept)} != 16538")
    if kept != proposal["rows"]:
        # Order must follow the contaminated CSV minus dropped paths.
        if {row["relative_path"] for row in kept} != {
            row["relative_path"] for row in proposal["rows"]
        }:
            raise RuntimeError("Kept membership disagrees with propose_rows")

    sources = Counter(row["source"] for row in kept)
    counts = Counter(row["class_name"] for row in kept)
    if dict(sources) != EXPECTED_SOURCES:
        raise RuntimeError(f"Source counts {dict(sources)}")
    if {name: counts[name] for name in CLASS_NAMES} != EXPECTED_COUNTS:
        raise RuntimeError(f"Class counts {dict(counts)}")

    val_paths = [
        line.strip()
        for line in VAL_SPLIT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if sha256_file(VAL_SPLIT) != VAL_SPLIT_SHA256:
        raise RuntimeError("Validation split hash mismatch")
    if len(val_paths) != 492:
        raise RuntimeError("Validation n != 492")
    train_paths = {row["relative_path"] for row in kept}
    if train_paths & set(val_paths):
        raise RuntimeError("Train/validation path overlap")

    missing = []
    biological = []
    for row in kept:
        relative = row["relative_path"]
        _guard(relative)
        path = PROJECT_ROOT / relative
        if not path.is_file():
            missing.append(relative)
        if "/biological/" in relative.replace("\\", "/"):
            biological.append(relative)
        if int(row["label"]) != CLASS_TO_INDEX[row["class_name"]]:
            raise RuntimeError(f"Label mismatch {relative}")
    if missing:
        raise RuntimeError(f"Missing files: {len(missing)} e.g. {missing[0]}")
    if biological:
        raise RuntimeError(f"Biological paths present: {biological}")
    if any(path in train_paths for path in documented_paths):
        raise RuntimeError("An excluded path remains in the 16,538 list")

    n = len(kept)
    weights = {name: n / (6 * EXPECTED_COUNTS[name]) for name in CLASS_NAMES}
    steps = (n + 31) // 32

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = OUT_DIR / "training_manifest.csv"
    fieldnames = list(contaminated[0].keys())
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    excluded_out = OUT_DIR / "excluded_from_contaminated_16578.csv"
    with excluded_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["relative_path", "reason_group", "class_folder"]
        )
        writer.writeheader()
        writer.writerows(documented)

    manifest_sha = sha256_file(manifest)
    weights_payload = {
        "formula": "N / (6 * n_c)",
        "training_images": n,
        "frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "training_manifest_sha256": manifest_sha,
        "class_counts": EXPECTED_COUNTS,
        "class_weights": weights,
        "validation_weighted": False,
        "computed_from": str(manifest.relative_to(PROJECT_ROOT)),
    }
    weights_path = OUT_DIR / "class_weights.json"
    weights_path.write_text(json.dumps(weights_payload, indent=2) + "\n")

    summary = {
        "experiment": "EXP-011",
        "status": "unfrozen_16538_pre_freeze",
        "frozen": False,
        "training_authorized": False,
        "held_out_600_authorized": False,
        "held_out_600_accessed": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mapping": "comment10_category_policy_2026_11_26",
        "parent_experiment": "EXP-008-proposed-2026_11_26",
        "parent_sha256": (
            "93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4"
        ),
        "contaminated_manifest": str(
            CONTAMINATED_MANIFEST.relative_to(PROJECT_ROOT)
        ),
        "contaminated_manifest_sha256": CONTAMINATED_MANIFEST_SHA256,
        "contaminated_training_images": 16578,
        "training_images": n,
        "validation_images": 492,
        "validation_manifest_sha256": VAL_SPLIT_SHA256,
        "training_manifest_sha256": manifest_sha,
        "exclusions_from_contaminated": 40,
        "source_counts": EXPECTED_SOURCES,
        "class_counts": EXPECTED_COUNTS,
        "class_weights": weights,
        "class_weight_formula": "N / (6 * n_c)",
        "steps_per_epoch": steps,
        "validation_steps": 16,
        "oversampling": False,
        "undersampling": False,
        "note": (
            "Not a freeze. F10 freeze authorization is required before "
            "frozen=true. The 16,578 CSV is preserved as invalid."
        ),
    }
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    readme = OUT_DIR / "NOT_FROZEN.md"
    readme.write_text(
        "This directory is the versioned 16,538-image EXP-011 training list. "
        "It is not frozen. Do not train from it until F10 freeze and a separate "
        "training grant. The 16,578-image CSV remains invalid historical evidence.\n"
    )

    payload = {
        "out_dir": str(OUT_DIR.relative_to(PROJECT_ROOT)),
        "training_images": n,
        "manifest_sha256": manifest_sha,
        "class_weights_sha256": sha256_file(weights_path),
        "summary_sha256": sha256_file(summary_path),
        "excluded_sha256": sha256_file(excluded_out),
        "contaminated_sha256_unchanged": sha256_file(CONTAMINATED_MANIFEST),
        "source_counts": EXPECTED_SOURCES,
        "class_counts": EXPECTED_COUNTS,
        "class_weights": weights,
        "steps_per_epoch": steps,
        "frozen": False,
        "training_authorized": False,
    }
    (OUT_DIR / "write_report.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
