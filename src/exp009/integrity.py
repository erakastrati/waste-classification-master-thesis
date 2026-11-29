"""Pinned-file gates for EXP-009.

The checks hash manifests, review records, and path lists. They do not decode
the held-out 600-image set and do not load a model.
"""

import hashlib
from pathlib import Path

from src.exp008.identity import sha256_file
from src.exp008.protocol import (
    DECISIONS_PATH,
    DECISIONS_SHA256,
    EXCLUDE_JSONL,
    EXCLUDE_JSONL_SHA256,
    KEEP_JSONL,
    KEEP_JSONL_SHA256,
    MEASUREMENTS_PATH,
    MEASUREMENTS_SHA256,
    POLICY_JSON,
    POLICY_JSON_SHA256,
    TRAIN_JSONL,
    TRAIN_JSONL_SHA256,
)
from src.exp009.protocol import (
    BASELINE_CORRECT,
    BASELINE_PREDICTIONS_SHA256,
    CHECKPOINT_RELATIVE,
    CHECKPOINT_SHA256,
    CLASS_NAMES,
    EXPECTED_TRAIN_N,
    EXPECTED_VAL_COUNTS,
    EXPECTED_VAL_N,
    HELD_OUT_MARKERS,
    OUTPUT_RELATIVE,
    PARENT_CLASS_WEIGHTS,
    PROJECT_ROOT,
    TRAIN_MANIFEST_SHA256,
    VAL_MANIFEST_SHA256,
    baseline_predictions_path,
    checkpoint_path,
)
from src.exp005.protocol import (
    FORBIDDEN_DATASET_PREFIXES,
    TACO_DIR,
    TACO_EXPECTED_COUNTS,
    TACO_EXPECTED_N,
    TACO_PATH_LIST_SHA256,
)
from src.exp007.protocol import (
    REALWASTE_DIR,
    REALWASTE_EXPECTED_COUNTS,
    REALWASTE_EXPECTED_N,
    REALWASTE_PATH_LIST_SHA256,
)
from src.retraining.protocol import TRAIN_MANIFEST, VAL_MANIFEST


def refuse_held_out_paths(paths):
    for relative in paths:
        text = str(relative)
        if any(marker in text for marker in HELD_OUT_MARKERS):
            raise ValueError(f"Refusing a held-out path: {text}")


def require_sha256(path, expected, label):
    digest = sha256_file(path)
    if digest != expected or len(digest) != 64:
        raise ValueError(f"{label} SHA-256 mismatch")
    return digest


def assert_output_available():
    path = (PROJECT_ROOT / OUTPUT_RELATIVE).resolve()
    relative = path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != OUTPUT_RELATIVE:
        raise RuntimeError(f"Refusing to write outside the EXP-009 inference directory: {relative}")
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite an existing EXP-009 directory: {relative}")
    if "EXP-008" in relative or relative.endswith("best.keras"):
        raise RuntimeError(f"Refusing to write a checkpoint or an EXP-008 artifact: {relative}")
    return path


def assert_not_completed_artifact(path):
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        relative = ""
    if relative.startswith("experiments/EXP-008") or relative.startswith("experiments/EXP-009"):
        raise RuntimeError(f"Refusing to write into a completed or reserved experiment path: {relative}")
    if resolved.name == "best.keras" or (resolved / "best.keras").exists():
        raise RuntimeError("Refusing to create or accompany a checkpoint")


def _path_list(root, suffixes, expected_n, expected_counts):
    if not root.is_dir():
        raise FileNotFoundError(f"Corrected dataset is missing: {root}")
    refuse_held_out_paths([str(root)])
    paths = []
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        if directory.name not in CLASS_NAMES:
            raise ValueError(f"Unexpected class directory: {directory.name}")
        for file_path in directory.iterdir():
            if file_path.is_file():
                if file_path.suffix.lower() not in suffixes:
                    raise ValueError(f"Unexpected image suffix: {file_path}")
                paths.append(file_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
    paths = sorted(paths)
    refuse_held_out_paths(paths)
    if any(path.startswith(prefix) for path in paths for prefix in FORBIDDEN_DATASET_PREFIXES):
        raise ValueError("A historical dataset path entered a corrected inventory")
    counts = {}
    for name in CLASS_NAMES:
        counts[name] = sum(1 for path in paths if Path(path).parent.name == name)
    if len(paths) != expected_n or counts != expected_counts:
        raise ValueError(f"Inventory is {len(paths)} {counts}")
    digest = hashlib.sha256(("\n".join(paths) + "\n").encode("utf-8")).hexdigest()
    return digest, counts


def _manifest_paths(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def assert_trashnet_split():
    require_sha256(TRAIN_MANIFEST, TRAIN_MANIFEST_SHA256, "TrashNet train manifest")
    require_sha256(VAL_MANIFEST, VAL_MANIFEST_SHA256, "TrashNet validation manifest")
    train_paths = _manifest_paths(TRAIN_MANIFEST)
    val_paths = _manifest_paths(VAL_MANIFEST)
    refuse_held_out_paths(train_paths + val_paths)
    if len(train_paths) != EXPECTED_TRAIN_N or len(val_paths) != EXPECTED_VAL_N:
        raise ValueError("TrashNet manifest sizes changed")
    if set(train_paths) & set(val_paths):
        raise ValueError("TrashNet train and validation paths overlap")
    counts = {name: sum(1 for path in val_paths if Path(path).parent.name == name) for name in CLASS_NAMES}
    if counts != dict(EXPECTED_VAL_COUNTS):
        raise ValueError(f"Validation class counts are {counts}")
    return val_paths


def assert_lineage_records():
    """Confirm the saved lineage files. This does not repeat the image screen."""
    pins = {
        "household_keep": (KEEP_JSONL, KEEP_JSONL_SHA256),
        "household_exclude": (EXCLUDE_JSONL, EXCLUDE_JSONL_SHA256),
        "household_policy": (POLICY_JSON, POLICY_JSON_SHA256),
        "design_a_train": (TRAIN_JSONL, TRAIN_JSONL_SHA256),
        "household_decisions": (DECISIONS_PATH, DECISIONS_SHA256),
        "household_measurements": (MEASUREMENTS_PATH, MEASUREMENTS_SHA256),
    }
    digests = {name: require_sha256(path, expected, name) for name, (path, expected) in pins.items()}
    import json
    decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    rows = decisions["decisions"]
    if len(rows) != 4:
        raise ValueError("The Household review does not contain the four stored decisions")
    if any(row.get("decision") != "REJECTED_DIFFERENT_IMAGE" or row.get("images_removed") for row in rows):
        raise ValueError("A stored Household review decision changed")
    taco_digest, _taco_counts = _path_list(
        TACO_DIR, {".jpg", ".jpeg", ".png", ".webp", ".bmp"}, TACO_EXPECTED_N, TACO_EXPECTED_COUNTS
    )
    if taco_digest != TACO_PATH_LIST_SHA256:
        raise ValueError("Corrected TACO path list changed")
    realwaste_digest, _realwaste_counts = _path_list(
        REALWASTE_DIR, {".jpg"}, REALWASTE_EXPECTED_N, REALWASTE_EXPECTED_COUNTS
    )
    if realwaste_digest != REALWASTE_PATH_LIST_SHA256:
        raise ValueError("Corrected RealWaste path list changed")
    digests["taco_path_list"] = taco_digest
    digests["realwaste_path_list"] = realwaste_digest
    return digests


def assert_parent_and_baseline():
    path = checkpoint_path()
    relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != CHECKPOINT_RELATIVE:
        raise ValueError(f"EXP-009 parent path is {relative}")
    digest = require_sha256(path, CHECKPOINT_SHA256, "EXP-008 checkpoint")
    predictions = require_sha256(
        baseline_predictions_path(), BASELINE_PREDICTIONS_SHA256, "EXP-008 validation predictions"
    )
    import json
    config = json.loads(
        (PROJECT_ROOT / "experiments/EXP-008-corrected/runs/seed_42/config.json").read_text(encoding="utf-8")
    )
    saved = {row["class"]: row["weight"] for row in config["class_weighting"]["weights"]}
    if saved != PARENT_CLASS_WEIGHTS or config["class_weighting"]["capped"] or config["class_weighting"]["unweighted_arm"]:
        raise ValueError("EXP-008 class-weight provenance does not match the accepted values")
    if config["parent"]["sha256"] != "cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087":
        raise ValueError("EXP-008 no longer records the accepted EXP-007 parent")
    return {
        "checkpoint_sha256": digest,
        "baseline_predictions_sha256": predictions,
        "baseline_correct": BASELINE_CORRECT,
        "class_weights": saved,
        "inference_class_weight": None,
    }
