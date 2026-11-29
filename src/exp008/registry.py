"""Versioned registry of EXP-001 through EXP-012.

Every metric below is read from a saved artifact. A directory without an
evaluation file is recorded as incomplete. Historical notes are not copied
into the corrected columns. The 600-image set is not opened.
"""

import json
from pathlib import Path

from src.exp008.identity import sha256_file
from src.exp008.protocol import PARENT_SHA256, PROJECT_ROOT

REGISTRY_DIR = PROJECT_ROOT / "results/retraining_2026/audit/experiment_registry"
REGISTRY_JSON = REGISTRY_DIR / "registry.json"
TABLE19_MD = REGISTRY_DIR / "table19_readiness.md"

CORRECTED_TRAINING = (
    ("EXP-001", "CNN baseline trained from scratch", "experiments/EXP-001/runs", (42, 123, 456), "model.keras"),
    ("EXP-002", "MobileNetV2 transfer learning", "experiments/EXP-002/runs", (42, 123, 456), "best.keras"),
    ("EXP-003", "EfficientNetB0 transfer learning", "experiments/EXP-003/runs", (42, 123, 456), "published.keras"),
    ("EXP-004", "EfficientNetB0 with augmentation", "experiments/EXP-004/runs", (42, 123, 456), "published.keras"),
    ("EXP-005-control", "TrashNet-only control for the corrected TACO comparison", "experiments/EXP-005-control/runs", (42,), "best.keras"),
    ("EXP-005-corrected", "Corrected unweighted TACO fine-tune", "experiments/EXP-005-corrected/runs", (42,), "best.keras"),
    ("EXP-005-weighted", "Corrected weighted TACO fine-tune and EXP-007 parent", "experiments/EXP-005-weighted/runs", (42,), "best.keras"),
    ("EXP-007-corrected", "Corrected RealWaste fine-tune", "experiments/EXP-007-corrected/runs", (42,), "best.keras"),
)


def _read_json(path):
    file_path = PROJECT_ROOT / path
    if not file_path.is_file():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def _prediction_rows(path):
    file_path = PROJECT_ROOT / path
    if not file_path.is_file():
        return None
    lines = file_path.read_text(encoding="utf-8").splitlines()
    return max(len(lines) - 1, 0)


def _checkpoint_record(relative):
    path = PROJECT_ROOT / relative
    if not path.is_file():
        return {"path": relative, "present": False, "sha256": None}
    return {"path": relative, "present": True, "sha256": sha256_file(path)}


def _corrected_training(experiment_id, objective, run_root, seeds, checkpoint_name):
    runs = []
    for seed in seeds:
        base = f"{run_root}/seed_{seed}"
        evaluation = _read_json(f"{base}/evaluation.json")
        selection = _read_json(f"{base}/selection.json")
        config = _read_json(f"{base}/config.json")
        checkpoint = _checkpoint_record(f"{base}/{checkpoint_name}")
        predictions = _prediction_rows(f"{base}/val_predictions.csv")
        runs.append({
            "seed": seed,
            "evaluation_present": evaluation is not None,
            "selection_present": selection is not None,
            "config_present": config is not None,
            "validation_accuracy": None if evaluation is None else evaluation.get("accuracy"),
            "validation_macro_f1": None if evaluation is None else evaluation.get("macro_f1"),
            "metric_set": None if evaluation is None else evaluation.get("metric_set"),
            "independent_test_set": None if evaluation is None else evaluation.get("independent_test_set"),
            "class_weight_enabled": None if config is None else config.get("class_weight") not in (None, {}),
            "checkpoint": checkpoint,
            "selection_file": None if selection is None else selection.get("file"),
            "val_prediction_rows": predictions,
        })
    complete = all(run["evaluation_present"] and run["checkpoint"]["present"] for run in runs)
    return {
        "experiment_id": experiment_id,
        "scientific_objective": objective,
        "activity": "training",
        "lineage_status": "corrected" if complete else "corrected_incomplete",
        "runs": runs,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "corrected_validation_available": complete,
    }


def _inference(experiment_id, objective, studies):
    recorded = []
    for study in studies:
        evaluation = _read_json(study["evaluation"])
        recorded.append({
            "name": study["name"],
            "evaluation_present": evaluation is not None,
            "validation_accuracy": None if evaluation is None else evaluation.get("accuracy"),
            "validation_macro_f1": None if evaluation is None else evaluation.get("macro_f1"),
            "metric_set": None if evaluation is None else evaluation.get("metric_set"),
            "predictions": _prediction_rows(study["predictions"]) if study.get("predictions") else None,
            "frozen_parent": study.get("parent"),
            "preprocessing": study.get("preprocessing"),
            "tta": study.get("tta"),
        })
    return {
        "experiment_id": experiment_id,
        "scientific_objective": objective,
        "activity": "inference_only",
        "separate_checkpoint_created": False,
        "lineage_status": "corrected_validation_only",
        "studies": recorded,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "corrected_validation_available": all(row["evaluation_present"] for row in recorded),
    }


def build_registry():
    if any("real_test_dataset" in str(path) for path in (REGISTRY_JSON, TABLE19_MD)):
        raise ValueError("Registry path points at the held-out set")
    experiments = [
        _corrected_training(*item)
        for item in CORRECTED_TRAINING
    ]
    experiments.append({
        "experiment_id": "EXP-005-historical",
        "scientific_objective": "Historical TACO fine-tune on the old crop folder and overlapping split",
        "activity": "training",
        "lineage_status": "historical_contaminated",
        "corrected_result": None,
        "checkpoint": _checkpoint_record("experiments/EXP-005/runs/seed_42/best.keras"),
        "use_as_corrected_parent": False,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "corrected_validation_available": False,
    })
    experiments.append(_inference(
        "EXP-006",
        "Background-removal comparison on the 501 validation images",
        (
            {
                "name": "validation_exp004_seed42",
                "evaluation": "experiments/EXP-006/validation_exp004_seed42/original_evaluation.json",
                "predictions": "experiments/EXP-006/validation_exp004_seed42/original_predictions.csv",
                "parent": _checkpoint_record("experiments/EXP-004/runs/seed_42/published.keras"),
                "preprocessing": "original image and rembg white composite",
                "tta": None,
            },
            {
                "name": "validation_exp005_weighted_seed42",
                "evaluation": "experiments/EXP-006/validation_exp005_weighted_seed42/original_evaluation.json",
                "predictions": "experiments/EXP-006/validation_exp005_weighted_seed42/original_predictions.csv",
                "parent": _checkpoint_record("experiments/EXP-005-weighted/runs/seed_42/best.keras"),
                "preprocessing": "original image and rembg white composite",
                "tta": None,
            },
        ),
    ))
    experiments.append(_exp008_record())
    experiments.append(_exp009_record())
    experiments.append(_exp010_record())
    experiments.append({
        "experiment_id": "EXP-011",
        "scientific_objective": "Garbage Classification v2 fine-tune after EXP-008",
        "activity": "training",
        "lineage_status": "not_started_leakage_audit_open",
        "corrected_dataset_present": (PROJECT_ROOT / "data/comment10_corrected/garbage_v2").is_dir(),
        "required_parent": _exp008_parent_for_later_inference(),
        "leakage_audit_complete": False,
        "corrected_validation_available": False,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "historical_checkpoint_not_a_corrected_parent": _checkpoint_record(
            "results/efficientnet_garbage/efficientnet_garbage.keras"
        ),
    })
    experiments.append({
        "experiment_id": "EXP-012",
        "scientific_objective": "Six-configuration learning-rate and batch-size study, not one selected model",
        "activity": "hyperparameter_study",
        "lineage_status": "completed_on_historical_505_split",
        "configurations": _exp012_configurations(),
        "selected_single_checkpoint": None,
        "corrected_validation_available": False,
        "validation_note": (
            "Each saved COMPLETE.json reports validation_total 505. "
            "That is the historical split, not the corrected 501-image manifest. "
            "No configuration has evaluation.json or val_predictions.csv."
        ),
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
    })
    return {
        "registry_version": "exp001-exp012-v1",
        "held_out_600_opened": False,
        "historical_notes_copied_as_corrected_results": False,
        "historical_78_image_results": "excluded from the final thesis",
        "comment_10_open": True,
        "comment_24_open": True,
        "experiments": experiments,
    }


def _exp012_configurations():
    specs = (
        ("lr1e-3_bs16", 1e-3, 16),
        ("lr1e-3_bs32", 1e-3, 32),
        ("lr1e-3_bs64", 1e-3, 64),
        ("lr1e-4_bs32", 1e-4, 32),
        ("lr1e-5_bs32", 1e-5, 32),
        ("lr1e-6_bs32", 1e-6, 32),
    )
    rows = []
    root = PROJECT_ROOT / "results/exp012_comment15/full_runs"
    for config_id, learning_rate, batch_size in specs:
        directory = root / config_id
        complete_path = directory / "COMPLETE.json"
        complete = json.loads(complete_path.read_text(encoding="utf-8")) if complete_path.is_file() else None
        if complete is not None and complete.get("validation_total") != 505:
            raise ValueError(f"{config_id} validation total is not the expected historical 505")
        rows.append({
            "id": config_id,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "complete_status": None if complete is None else complete.get("status"),
            "validation_correct": None if complete is None else complete.get("validation_correct"),
            "validation_total": None if complete is None else complete.get("validation_total"),
            "best_epoch": None if complete is None else complete.get("best_epoch"),
            "checkpoint": _checkpoint_record(
                f"results/exp012_comment15/full_runs/{config_id}/best.keras"
            ),
            "evaluation_json": (directory / "evaluation.json").is_file(),
            "val_predictions": (directory / "val_predictions.csv").is_file(),
            "corrected_501_manifest": False,
        })
    return rows


def _table_row(experiment_id, validation_cell, missing):
    return (
        f"| {experiment_id} | {validation_cell} | incomplete; the 600-image set was not opened | "
        f"{missing} |"
    )


def table19_markdown(registry):
    by_id = {row["experiment_id"]: row for row in registry["experiments"]}
    lines = [
        "# Table 19 readiness",
        "",
        "Corrected validation cells use saved evaluation files on the 501-image manifest.",
        "The 600-image column is incomplete for every row.",
        "Historical 78-image results are excluded from the final thesis.",
        "Historical 600-image percentages in `docs/notes.md` are not corrected results and are not copied here.",
        "",
        "| Experiment | Corrected validation evidence | Real-world 600-image cell | Missing |",
        "|---|---|---|---|",
    ]
    for experiment_id in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
        row = by_id[experiment_id]
        accuracies = [
            run["validation_accuracy"]
            for run in row["runs"]
            if run["validation_accuracy"] is not None
        ]
        cell = f"{len(accuracies)} seed evaluations present" if len(accuracies) == 3 else "incomplete"
        lines.append(_table_row(experiment_id, cell, "600-image evaluation; thesis text"))
    lines.append(_table_row(
        "EXP-005",
        "three corrected seed-42 arms have evaluation files: control, unweighted, weighted",
        "one historical table row cannot represent the three arms; 600-image evaluation",
    ))
    lines.append(_table_row(
        "EXP-006",
        "two corrected 501-image paired studies; Comment 24 remains open",
        "600-image rembg evaluation required by Comment 24",
    ))
    exp007 = by_id["EXP-007-corrected"]
    accuracy = exp007["runs"][0]["validation_accuracy"]
    lines.append(_table_row(
        "EXP-007",
        f"seed 42 validation accuracy {accuracy}",
        "600-image evaluation",
    ))
    exp008 = by_id["EXP-008-corrected"]
    if exp008["corrected_validation_available"]:
        exp008_cell = (
            f"seed 42 validation accuracy {exp008['validation_accuracy']}; "
            f"macro-F1 {exp008['validation_macro_f1']}"
        )
        exp008_missing = "600-image evaluation; this validation cell is not real-world generalization"
    else:
        exp008_cell = "prepared, not trained"
        exp008_missing = "the training run and every result cell"
    lines.append(_table_row("EXP-008", exp008_cell, exp008_missing))
    exp009 = by_id["EXP-009"]
    if exp009["corrected_validation_available"]:
        exp009_cell = (
            f"seed 42 five-view TTA validation accuracy {exp009['validation_accuracy']}; "
            f"macro-F1 {exp009['validation_macro_f1']}; "
            f"paired with EXP-008, exact McNemar p {exp009['mcnemar_exact_p']}"
        )
        exp009_missing = "600-image evaluation; this validation cell is not real-world generalization"
    else:
        exp009_cell = "no corrected inference"
        exp009_missing = "frozen corrected parent, approved TTA protocol, 600-image evaluation"
    lines.append(_table_row("EXP-009", exp009_cell, exp009_missing))
    exp010 = by_id["EXP-010"]
    if exp010["corrected_validation_available"]:
        exp010_cell = (
            f"seed 42 equal-weight original-view ensemble accuracy {exp010['validation_accuracy']}; "
            f"macro-F1 {exp010['validation_macro_f1']}; "
            f"paired with EXP-008, exact McNemar p {exp010['mcnemar_exact_p']}"
        )
        exp010_missing = "600-image evaluation; this validation cell is not real-world generalization"
    else:
        exp010_cell = "no corrected inference"
        exp010_missing = "frozen corrected parents, ensemble protocol, 600-image evaluation"
    lines.append(_table_row("EXP-010", exp010_cell, exp010_missing))
    lines.append(_table_row("EXP-011", "not started", "leakage audit of the training list, training, 600-image evaluation"))
    lines.append(_table_row(
        "EXP-012",
        "six completed configuration runs record a 505-image historical validation total; no 501-image evaluation or per-image predictions",
        "corrected 501-image rerun if required; this row remains a six-configuration study, not one model",
    ))
    lines.append("")
    lines.append("Comment 10 remains open. Comment 24 remains open.")
    lines.append("")
    return "\n".join(lines)


def exp008_ready_to_register_as_trained():
    """A corrected EXP-008 registry row requires a completed run that does not exist yet."""
    run_dir = PROJECT_ROOT / "experiments/EXP-008-corrected/runs/seed_42"
    status_path = run_dir / "status.json"
    checkpoint = run_dir / "best.keras"
    evaluation = run_dir / "evaluation.json"
    predictions = run_dir / "val_predictions.csv"
    if not all(path.is_file() for path in (status_path, checkpoint, evaluation, predictions)):
        return False
    status = json.loads(status_path.read_text(encoding="utf-8"))
    saved = json.loads(evaluation.read_text(encoding="utf-8"))
    return (
        status.get("state") == "completed"
        and saved.get("training_executed") is True
        and saved.get("schema_fixture") is not True
        and saved.get("n_validation") == 501
    )


def _exp008_parent_for_later_inference():
    if not exp008_ready_to_register_as_trained():
        return "accepted corrected EXP-008 checkpoint, which does not exist yet"
    checkpoint = _checkpoint_record("experiments/EXP-008-corrected/runs/seed_42/best.keras")
    return {
        "path": checkpoint["path"],
        "sha256": checkpoint["sha256"],
        "inference_started": False,
        "note": "Checkpoint exists. EXP-009, EXP-010, and EXP-011 were not started.",
    }


def _exp008_record():
    parent = {
        "path": "experiments/EXP-007-corrected/runs/seed_42/best.keras",
        "sha256": PARENT_SHA256,
        "verified_by": "src/exp008/protocol.py",
    }
    base = {
        "experiment_id": "EXP-008-corrected",
        "scientific_objective": "Design A Household fine-tune from the accepted EXP-007 checkpoint",
        "activity": "training",
        "parent": parent,
        "class_weights": "enabled, computed from the 6475-image Design A manifest, not capped",
        "taco_replay": False,
        "realwaste_replay": False,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "validation_scope": "corrected 501-image TrashNet manifest; not real-world generalization",
    }
    if not exp008_ready_to_register_as_trained():
        base.update({
            "lineage_status": "prepared_not_trained",
            "run_directory_exists": (PROJECT_ROOT / "experiments/EXP-008-corrected/runs/seed_42").exists(),
            "checkpoint": None,
            "corrected_validation_available": False,
            "missing": ["training run", "validation predictions", "selected checkpoint"],
        })
        return base
    evaluation = _read_json("experiments/EXP-008-corrected/runs/seed_42/evaluation.json")
    selection = _read_json("experiments/EXP-008-corrected/runs/seed_42/selection.json")
    checkpoint = _checkpoint_record("experiments/EXP-008-corrected/runs/seed_42/best.keras")
    if checkpoint["sha256"] != selection.get("sha256"):
        raise ValueError("EXP-008 registry checkpoint hash does not match selection.json")
    if evaluation.get("n_validation") != 501 or evaluation.get("training_executed") is not True:
        raise ValueError("EXP-008 evaluation is not a completed 501-image validation")
    base.update({
        "lineage_status": "corrected",
        "run_directory_exists": True,
        "training_seed": 42,
        "checkpoint": checkpoint,
        "selected_epoch": selection.get("epoch"),
        "validation_accuracy": evaluation.get("accuracy"),
        "validation_macro_f1": evaluation.get("macro_f1"),
        "val_prediction_rows": _prediction_rows(
            "experiments/EXP-008-corrected/runs/seed_42/val_predictions.csv"
        ),
        "corrected_validation_available": True,
        "paired_validation_comparison": (
            "results/retraining_2026/audit/EXP-008_vs_EXP-007_validation_mcnemar.json"
        ),
        "missing": ["600-image evaluation"],
    })
    return base


def _exp009_record():
    from src.exp009.readiness import exp009_ready_to_register

    base = {
        "experiment_id": "EXP-009",
        "scientific_objective": "Inference-only five-view TTA on the frozen EXP-008 checkpoint",
        "activity": "inference_only",
        "separate_checkpoint_created": False,
        "required_frozen_parent": _exp008_parent_for_later_inference(),
        "tta_views": [
            "original",
            "horizontal_flip",
            "center_crop_0.85",
            "center_crop_0.70",
            "horizontal_flip_of_center_crop_0.85",
        ],
        "aggregation": "equal_arithmetic_mean_of_softmax",
        "inference_class_weight": None,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "validation_scope": "corrected 501-image TrashNet manifest; not real-world generalization",
    }
    if not exp009_ready_to_register():
        base.update({
            "lineage_status": "not_started_for_corrected_lineage",
            "corrected_tta_approved": False,
            "corrected_validation_available": False,
        })
        return base
    directory = "experiments/EXP-009-corrected/validation_exp008_seed42"
    evaluation = _read_json(f"{directory}/evaluation.json")
    paired = _read_json(f"{directory}/paired_comparison.json")
    agreement = _read_json(f"{directory}/original_view_agreement.json")
    if evaluation.get("n_validation") != 501 or evaluation.get("schema_fixture") is True:
        raise ValueError("EXP-009 evaluation is not a completed 501-image inference")
    if agreement.get("correct") != 448 or agreement.get("class_mismatches") != 0:
        raise ValueError("EXP-009 baseline agreement is not the accepted EXP-008 result")
    if (PROJECT_ROOT / directory / "best.keras").exists():
        raise ValueError("EXP-009 registry found a checkpoint")
    correct = int(paired["both_correct"]) + int(paired["tta_only_correct"])
    baseline_correct = int(paired["both_correct"]) + int(paired["baseline_only_correct"])
    if correct != 443 or baseline_correct != 448:
        raise ValueError(f"EXP-009 paired counts are TTA {correct}, baseline {baseline_correct}")
    base.update({
        "lineage_status": "corrected_validation_only",
        "corrected_tta_approved": True,
        "protocol_changed_after_result": False,
        "corrected_validation_available": True,
        "validation_accuracy": evaluation.get("accuracy"),
        "validation_macro_f1": evaluation.get("macro_f1"),
        "validation_correct": correct,
        "baseline_correct": baseline_correct,
        "mcnemar_exact_p": paired.get("mcnemar_exact_p"),
        "baseline_only_correct": paired.get("baseline_only_correct"),
        "tta_only_correct": paired.get("tta_only_correct"),
        "both_correct": paired.get("both_correct"),
        "both_wrong": paired.get("both_wrong"),
        "original_view_max_abs_difference": agreement.get("max_abs_probability_difference"),
        "val_prediction_rows": _prediction_rows(f"{directory}/tta_predictions.csv"),
        "checkpoint_written": False,
        "result_direction": "validation accuracy decreased",
        "missing": ["600-image evaluation"],
    })
    return base


def _exp010_record():
    from src.exp010.readiness import exp010_ready_to_register

    base = {
        "experiment_id": "EXP-010",
        "scientific_objective": "Equal-weight original-view ensemble of the three corrected role-mapped checkpoints",
        "activity": "inference_only",
        "separate_checkpoint_created": False,
        "required_frozen_parents": [
            "experiments/EXP-005-weighted/runs/seed_42/best.keras",
            "experiments/EXP-007-corrected/runs/seed_42/best.keras",
            "experiments/EXP-008-corrected/runs/seed_42/best.keras",
        ],
        "aggregation": "equal_arithmetic_mean_of_three_original_view_softmax_vectors",
        "weight_rational": "1/3",
        "weights_optimized": False,
        "tta_applied": False,
        "inference_class_weight": None,
        "final_600_ready": False,
        "historical_78_excluded_from_thesis": True,
        "validation_scope": "corrected 501-image TrashNet manifest; not real-world generalization",
        "methodological_deviation": (
            "Original-view equal-weight average. Not the historical three-model TTA ensemble."
        ),
    }
    if not exp010_ready_to_register():
        base.update({
            "lineage_status": "not_started_for_corrected_lineage",
            "corrected_validation_available": False,
        })
        return base
    directory = "experiments/EXP-010-corrected/validation_equal_weight_seed42"
    evaluation = _read_json(f"{directory}/evaluation.json")
    paired = _read_json(f"{directory}/paired_comparison.json")
    if evaluation.get("n_validation") != 501 or evaluation.get("schema_fixture") is True:
        raise ValueError("EXP-010 evaluation is not a completed 501-image computation")
    if evaluation.get("tta_applied") or evaluation.get("checkpoint_written") or evaluation.get("weights_optimized"):
        raise ValueError("EXP-010 evaluation left the frozen original-view protocol")
    if (PROJECT_ROOT / directory / "best.keras").exists():
        raise ValueError("EXP-010 registry found a checkpoint")
    correct = int(paired["both_correct"]) + int(paired["ensemble_only_correct"])
    baseline_correct = int(paired["both_correct"]) + int(paired["reference_only_correct"])
    if correct != 450 or baseline_correct != 448 or paired.get("n") != 501:
        raise ValueError(f"EXP-010 paired counts are ensemble {correct}, baseline {baseline_correct}")
    base.update({
        "lineage_status": "corrected_validation_only",
        "corrected_validation_available": True,
        "protocol_changed_after_result": False,
        "validation_accuracy": evaluation.get("accuracy"),
        "validation_macro_f1": evaluation.get("macro_f1"),
        "validation_correct": correct,
        "baseline_correct": baseline_correct,
        "mcnemar_exact_p": paired.get("mcnemar_exact_p"),
        "reference_only_correct": paired.get("reference_only_correct"),
        "ensemble_only_correct": paired.get("ensemble_only_correct"),
        "both_correct": paired.get("both_correct"),
        "both_wrong": paired.get("both_wrong"),
        "val_prediction_rows": _prediction_rows(f"{directory}/ensemble_predictions.csv"),
        "checkpoint_written": False,
        "result_direction": "validation accuracy increased",
        "missing": ["600-image evaluation"],
    })
    return base


def write_registry(replace=False):
    if (REGISTRY_JSON.exists() or TABLE19_MD.exists()) and not replace:
        raise FileExistsError("Refusing to overwrite the experiment registry")
    if replace and not exp008_ready_to_register_as_trained():
        raise RuntimeError("Refusing to replace the registry before EXP-008 is a verified completed run")
    registry = build_registry()
    ids = [row["experiment_id"] for row in registry["experiments"]]
    required = {
        "EXP-001", "EXP-002", "EXP-003", "EXP-004", "EXP-005-control",
        "EXP-005-corrected", "EXP-005-weighted", "EXP-005-historical",
        "EXP-006", "EXP-007-corrected", "EXP-008-corrected", "EXP-009",
        "EXP-010", "EXP-011", "EXP-012",
    }
    if set(ids) != required:
        raise ValueError(f"Registry ids are {ids}")
    if registry["held_out_600_opened"] or registry["historical_notes_copied_as_corrected_results"]:
        raise ValueError("Registry flags are inconsistent")
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    temporary = REGISTRY_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REGISTRY_JSON)
    TABLE19_MD.write_text(table19_markdown(registry), encoding="utf-8")
    return registry
