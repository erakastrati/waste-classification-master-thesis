"""Identity gates for the three frozen EXP-010 members.

The checks hash checkpoints, prediction tables, and the accepted lineage
records. They do not average the tables, load a model, or open the held-out
600-image set.
"""

import json
from pathlib import Path

from src.corrected_baselines.evidence import read_predictions
from src.exp008.identity import sha256_file
from src.exp009.integrity import assert_lineage_records, assert_trashnet_split
from src.exp010.average import assert_aligned_tables
from src.exp010.protocol import (
    CLASS_NAMES,
    EXCLUDED_MEMBER_PREFIXES,
    HELD_OUT_MARKERS,
    MEMBERS,
    OUTPUT_RELATIVE,
    PROJECT_ROOT,
    REFERENCE_ROLE,
)


def refuse_held_out_paths(paths):
    for relative in paths:
        text = str(relative)
        if any(marker in text for marker in HELD_OUT_MARKERS):
            raise ValueError(f"Refusing a held-out path: {text}")
        if any(text.startswith(prefix) for prefix in EXCLUDED_MEMBER_PREFIXES):
            raise ValueError(f"Refusing a contaminated historical member: {text}")


def require_sha256(path, expected, label):
    digest = sha256_file(path)
    if digest != expected or len(digest) != 64:
        raise ValueError(f"{label} SHA-256 mismatch")
    return digest


def assert_output_available():
    path = (PROJECT_ROOT / OUTPUT_RELATIVE).resolve()
    relative = path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    if relative != OUTPUT_RELATIVE:
        raise RuntimeError(f"Refusing to write outside the EXP-010 directory: {relative}")
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite an existing EXP-010 directory: {relative}")
    if relative.endswith("best.keras"):
        raise RuntimeError(f"Refusing to write a checkpoint: {relative}")
    return path


def assert_not_completed_artifact(path):
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        relative = ""
    protected = (
        "experiments/EXP-005",
        "experiments/EXP-007",
        "experiments/EXP-008",
        "experiments/EXP-009",
        "experiments/EXP-010",
        "experiments/EXP-011",
        "experiments/EXP-012",
    )
    if relative.startswith(protected):
        raise RuntimeError(f"Refusing to write into a completed or reserved experiment path: {relative}")
    if resolved.name == "best.keras" or (resolved / "best.keras").exists():
        raise RuntimeError("Refusing to create or accompany a checkpoint")


def _saved_class_weights(config, member):
    if member["role"] == "household":
        saved = config["class_weighting"]["weights_by_class"]
        if config["class_weighting"].get("capped") or config["class_weighting"].get("unweighted_arm"):
            raise ValueError("EXP-008 class weights are no longer the accepted uncapped values")
        return saved
    return config["class_weight"]


def assert_member_files(manifest_paths):
    """Hash and align the three saved tables. The returned stack is not averaged."""
    if manifest_paths is None or [member["role"] for member in MEMBERS] != ["taco", "realwaste", "household"]:
        raise ValueError("EXP-010 membership is not the three historical roles")
    if sum(1 for member in MEMBERS if member["reference"]) != 1 or MEMBERS[-1]["role"] != REFERENCE_ROLE:
        raise ValueError("The EXP-008 household checkpoint is not the sole reference")
    refuse_held_out_paths(manifest_paths)
    tables = []
    identities = []
    for member in MEMBERS:
        checkpoint = PROJECT_ROOT / member["checkpoint"]
        predictions = PROJECT_ROOT / member["predictions"]
        relative_checkpoint = checkpoint.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        relative_predictions = predictions.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        if relative_checkpoint != member["checkpoint"] or relative_predictions != member["predictions"]:
            raise ValueError(f"{member['role']} paths left the pinned members")
        refuse_held_out_paths([relative_checkpoint, relative_predictions])
        checkpoint_sha = require_sha256(checkpoint, member["checkpoint_sha256"], member["role"] + " checkpoint")
        predictions_sha = require_sha256(predictions, member["predictions_sha256"], member["role"] + " predictions")
        evaluation = json.loads((PROJECT_ROOT / member["evaluation"]).read_text(encoding="utf-8"))
        config = json.loads((PROJECT_ROOT / member["config"]).read_text(encoding="utf-8"))
        if evaluation.get("selection", {}).get("sha256") != checkpoint_sha:
            raise ValueError(f"{member['role']} predictions are not tied to the pinned checkpoint")
        if evaluation.get("evaluated_file") != "best.keras" or evaluation.get("n_validation") != 501:
            raise ValueError(f"{member['role']} evaluation is not the corrected 501-image run")
        if evaluation.get("held_out_600_used") or evaluation.get("historical_78_used"):
            raise ValueError(f"{member['role']} evaluation used excluded data")
        saved_weights = _saved_class_weights(config, member)
        if saved_weights != member["class_weights"]:
            raise ValueError(f"{member['role']} class-weight provenance changed")
        if int(config["training_seed"]) != 42:
            raise ValueError(f"{member['role']} is not seed 42")
        rows = read_predictions(predictions)
        tables.append(rows)
        identities.append({
            "role": member["role"],
            "experiment": member["experiment"],
            "seed": 42,
            "checkpoint": member["checkpoint"],
            "checkpoint_sha256": checkpoint_sha,
            "predictions": member["predictions"],
            "predictions_sha256": predictions_sha,
            "class_weight_enabled": True,
            "class_weights": member["class_weights"],
            "inference_class_weight": None,
            "reference": member["reference"],
            "rows": len(rows),
        })
    household_config = json.loads((PROJECT_ROOT / MEMBERS[-1]["config"]).read_text(encoding="utf-8"))
    if household_config["parent"]["sha256"] != MEMBERS[1]["checkpoint_sha256"]:
        raise ValueError("EXP-008 no longer records the accepted EXP-007 parent")
    realwaste_config = json.loads((PROJECT_ROOT / MEMBERS[1]["config"]).read_text(encoding="utf-8"))
    if realwaste_config["parent"]["sha256"] != MEMBERS[0]["checkpoint_sha256"]:
        raise ValueError("EXP-007 no longer records the accepted EXP-005-weighted parent")
    stack = assert_aligned_tables(tables, manifest_paths, full_validation=True)
    labels = [CLASS_NAMES.index(row["true_class"]) for row in tables[-1]]
    return {
        "members": identities,
        "labels": labels,
        "reference_rows": tables[-1],
        "probability_stack": stack,
        "ensemble_averaged": False,
    }
