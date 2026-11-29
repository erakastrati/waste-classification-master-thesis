"""Post-run consistency check and the EXP-008 versus EXP-007 validation comparison.

This command reads saved prediction files. It does not train, does not call
model inference, and does not open the 600-image set.
"""

import json

from src.corrected_baselines.evidence import paired_contingency, read_predictions
from src.corrected_baselines.metrics import validation_metrics
from src.exp008.identity import sha256_file
from src.exp008.protocol import (
    CLASS_NAMES,
    DECISIONS_SHA256,
    EXPECTED_VAL_COUNTS,
    KEEP_JSONL_SHA256,
    MEASUREMENTS_SHA256,
    PARENT_SHA256,
    POLICY_JSON_SHA256,
    PROJECT_ROOT,
    TRAIN_JSONL_SHA256,
    TRAIN_TXT_SHA256,
    VAL_TXT_SHA256,
    EXCLUDE_JSONL_SHA256,
)
from src.retraining.protocol import VAL_MANIFEST

RUN = PROJECT_ROOT / "experiments/EXP-008-corrected/runs/seed_42"
PARENT = PROJECT_ROOT / "experiments/EXP-007-corrected/runs/seed_42"
AUDIT = PROJECT_ROOT / "results/retraining_2026/audit/EXP-008_completion_audit.json"
COMPARISON = PROJECT_ROOT / "results/retraining_2026/audit/EXP-008_vs_EXP-007_validation_mcnemar.json"


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    if AUDIT.exists() or COMPARISON.exists():
        raise FileExistsError("Refusing to overwrite the EXP-008 completion audit")
    if "real_test_dataset" in str(RUN) or "real_test_dataset" in str(COMPARISON):
        raise RuntimeError("Audit path points at the held-out set")
    status = json.loads((RUN / "status.json").read_text(encoding="utf-8"))
    evaluation = json.loads((RUN / "evaluation.json").read_text(encoding="utf-8"))
    selection = json.loads((RUN / "selection.json").read_text(encoding="utf-8"))
    history = json.loads((RUN / "history.json").read_text(encoding="utf-8"))
    integrity = json.loads((RUN / "integrity_audit.json").read_text(encoding="utf-8"))
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    checkpoint_sha = sha256_file(RUN / "best.keras")
    parent_sha = sha256_file(PARENT / "best.keras")
    rows = read_predictions(RUN / "val_predictions.csv")
    manifest = [
        line.strip()
        for line in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [int(row["true_index"]) for row in rows]
    predicted = [int(row["predicted_index"]) for row in rows]
    recomputed = validation_metrics(labels, predicted)
    best_accuracy = max(row["val_accuracy"] for row in history["epochs"])
    earliest = min(
        (row for row in history["epochs"] if row["val_accuracy"] == best_accuracy),
        key=lambda row: row["epoch_in_phase"],
    )
    _require(status.get("state") == "completed", "status is not completed")
    _require(evaluation.get("training_executed") is True, "evaluation was not produced by training")
    _require(evaluation.get("schema_fixture") is not True, "evaluation is a schema fixture")
    _require(len(rows) == 501 and evaluation["n_validation"] == 501, "prediction count is not 501")
    _require([row["path"] for row in rows] == manifest, "predictions left val.txt order")
    _require(not any("real_test_dataset" in row["path"] for row in rows), "a held-out path is in the predictions")
    _require(checkpoint_sha == selection["sha256"] == integrity["checkpoint_sha256"], "checkpoint SHA-256 mismatch")
    _require(parent_sha == PARENT_SHA256 == integrity["parent_sha256"] == config["parent"]["sha256"], "parent SHA-256 mismatch")
    _require(selection["epoch"] == earliest["epoch_in_phase"] == 1, "selected epoch is not the earliest maximum")
    _require(abs(recomputed["accuracy"] - evaluation["accuracy"]) < 1e-12, "accuracy does not match the predictions")
    _require(abs(recomputed["macro_f1"] - evaluation["macro_f1"]) < 1e-12, "macro-F1 does not match the predictions")
    _require(recomputed["confusion_matrix"] == evaluation["confusion_matrix"], "confusion matrix does not match")
    _require(recomputed["per_class"] == evaluation["per_class"], "per-class metrics do not match")
    supports = {name: evaluation["per_class"][name]["support"] for name in CLASS_NAMES}
    _require(supports == dict(EXPECTED_VAL_COUNTS), "validation supports changed")
    _require(config["class_weighting"]["capped"] is False, "class weights were capped")
    _require(config["optimizer"]["learning_rate"] == 1e-5, "learning rate changed")
    _require(config["batch_normalization"]["layers"] == 49, "BatchNormalization count changed")
    _require(config["trainable_parameters"] == 164742, "trainable parameter count changed")
    _require(config["provenance"]["taco_replay"] is False and config["provenance"]["realwaste_replay"] is False, "replay flag changed")
    _require(integrity["manifest_hashes"]["keep_jsonl_sha256"] == KEEP_JSONL_SHA256, "keep hash changed")
    _require(integrity["manifest_hashes"]["exclude_jsonl_sha256"] == EXCLUDE_JSONL_SHA256, "exclude hash changed")
    _require(integrity["manifest_hashes"]["policy_json_sha256"] == POLICY_JSON_SHA256, "policy hash changed")
    _require(integrity["manifest_hashes"]["train_jsonl_sha256"] == TRAIN_JSONL_SHA256, "train manifest hash changed")
    _require(sha256_file(VAL_MANIFEST) == VAL_TXT_SHA256, "validation manifest hash changed")
    from src.retraining.protocol import TRAIN_MANIFEST
    _require(sha256_file(TRAIN_MANIFEST) == TRAIN_TXT_SHA256, "TrashNet train manifest hash changed")
    _require(config["near_duplicate_guard"]["decisions_sha256"] == DECISIONS_SHA256, "decision hash changed")
    _require(config["near_duplicate_guard"]["measurements_sha256"] == MEASUREMENTS_SHA256, "measurement hash changed")
    _require(len(history["epochs"]) == 6, "epoch history is incomplete")
    _require((RUN / "warnings.txt").is_file() and (RUN / "environment.json").is_file(), "warnings or environment missing")

    exp007_rows = read_predictions(PARENT / "val_predictions.csv")
    paired = paired_contingency(exp007_rows, rows)
    correct = sum(true == pred for true, pred in zip(labels, predicted))
    exp007_correct = sum(row["true_index"] == row["predicted_index"] for row in exp007_rows)
    comparison = {
        "scope": "VALIDATION",
        "independent_test_set": False,
        "held_out_600_opened": False,
        "note": (
            "Paired comparison of saved predictions on the fixed 501-image TrashNet "
            "validation manifest. This is not evidence of real-world generalization."
        ),
        "manifest": "results/retraining_2026/manifests/trashnet_seed42_dedup/val.txt",
        "manifest_sha256": VAL_TXT_SHA256,
        "left_model": "EXP-007-corrected seed 42",
        "right_model": "EXP-008-corrected seed 42",
        "exp007_correct": exp007_correct,
        "exp008_correct": correct,
        "exp007_accuracy": exp007_correct / 501,
        "exp008_accuracy": correct / 501,
        "both_correct": paired["both_correct"],
        "both_wrong": paired["both_wrong"],
        "exp007_only_correct": paired["left_only_correct"],
        "exp008_only_correct": paired["right_only_correct"],
        "mcnemar_exact_p": paired["mcnemar_exact_p"],
        "test": paired["test"],
        "n": paired["n"],
    }
    _require(comparison["n"] == 501, "paired comparison is not 501 images")
    _require(
        comparison["both_correct"] + comparison["both_wrong"]
        + comparison["exp007_only_correct"] + comparison["exp008_only_correct"] == 501,
        "paired table does not sum to 501",
    )
    payload = {
        "decision": "GO",
        "training_runs": 1,
        "restarted": False,
        "held_out_600_opened": False,
        "status": status["state"],
        "selected_epoch": selection["epoch"],
        "checkpoint_sha256": checkpoint_sha,
        "parent_sha256": parent_sha,
        "prediction_rows": len(rows),
        "correct": correct,
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["macro_f1"],
        "val_loss": evaluation["val_loss"],
        "epochs_completed": len(history["epochs"]),
        "per_class": evaluation["per_class"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "paired_comparison": str(COMPARISON.relative_to(PROJECT_ROOT)),
    }
    for path, document in ((COMPARISON, comparison), (AUDIT, payload)):
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    print(json.dumps({"correct": correct, "macro_f1": evaluation["macro_f1"], "paired": comparison}, indent=2))


if __name__ == "__main__":
    main()
