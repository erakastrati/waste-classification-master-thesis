"""Read-only summary of the six frozen-split runs.

This module does not train and does not modify historical artifacts or the
frozen manifests.
"""

import csv
import json
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exp012_frozen_492_2026_12_03.guards import (
    assert_study_output,
    metrics_from_csv,
    pinned_hash_errors,
    sha256_file,
    write_json,
)
from src.exp012_frozen_492_2026_12_03.protocol import (
    ACCEPTED_LIMITATIONS,
    ANALYSIS_ROOT,
    CLASS_NAMES,
    CONFIGS,
    FULL_RUNS_ROOT,
    PROJECT_ROOT,
    STUDY_ID,
)


def load_run(config_id):
    directory = FULL_RUNS_ROOT / config_id
    complete = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
    history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    recomputed, rows = metrics_from_csv(directory / "val_predictions.csv")
    checkpoint = directory / "best.keras"
    digest = sha256_file(checkpoint)
    if digest != complete["checkpoint_sha256"] or digest != history["checkpoint_sha256"]:
        raise RuntimeError(f"{config_id} checkpoint hash does not match the saved record")
    if recomputed["correct"] != complete["validation_correct"] or recomputed["total"] != 492:
        raise RuntimeError(f"{config_id} predictions do not match the completed count")
    if abs(recomputed["macro_f1"] - metrics["macro_f1"]) > 1e-12:
        raise RuntimeError(f"{config_id} macro-F1 does not match the prediction file")
    if recomputed["confusion_matrix"] != metrics["confusion_matrix"]:
        raise RuntimeError(f"{config_id} confusion matrix does not match the prediction file")
    if len(rows) != 492:
        raise RuntimeError(f"{config_id} does not have 492 prediction rows")
    return {
        "id": config_id,
        "complete": complete,
        "history": history,
        "metrics": metrics,
        "checkpoint_sha256": digest,
    }


def historical_rows():
    rows = []
    root = PROJECT_ROOT / "results/exp012_comment15/full_runs"
    for config in CONFIGS:
        complete = json.loads((root / config["id"] / "COMPLETE.json").read_text(encoding="utf-8"))
        if complete["validation_total"] != 505:
            raise RuntimeError(f"Historical {config['id']} is no longer a 505-image result")
        rows.append(complete)
    return rows


def membership_transition():
    def lines(path):
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    historical_train = set(lines(PROJECT_ROOT / "results/seed_study/manifest/train_paths.txt"))
    historical_val = set(lines(PROJECT_ROOT / "results/seed_study/manifest/val_paths.txt"))
    frozen_train = set(lines(PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt"))
    frozen_val = set(lines(PROJECT_ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"))
    return {
        "stay_train": len(historical_train & frozen_train),
        "stay_validation": len(historical_val & frozen_val),
        "validation_to_train": len(historical_val & frozen_train),
        "train_to_validation": len(historical_train & frozen_val),
        "removed": len((historical_train | historical_val) - (frozen_train | frozen_val)),
        "added": len((frozen_train | frozen_val) - (historical_train | historical_val)),
    }


def write_curves(runs):
    assert_study_output(ANALYSIS_ROOT)
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    by_id = {run["id"]: run for run in runs}
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    panels = (
        (axes[0, 0], [item["id"] for item in CONFIGS if item["batch_size"] == 32], "Validation accuracy, batch size 32"),
        (axes[0, 1], [item["id"] for item in CONFIGS if item["learning_rate"] == 1e-3], "Validation accuracy, learning rate 1e-3"),
        (axes[1, 0], [item["id"] for item in CONFIGS if item["batch_size"] == 32], "Validation loss, batch size 32"),
        (axes[1, 1], [item["id"] for item in CONFIGS if item["learning_rate"] == 1e-3], "Validation loss, learning rate 1e-3"),
    )
    for axis, ids, title in panels:
        metric = "val_loss" if "loss" in title else "val_accuracy"
        for config_id in ids:
            epochs = by_id[config_id]["history"]["epochs"]
            axis.plot(
                [row["epoch"] for row in epochs],
                [row[metric] for row in epochs],
                marker="o",
                label=config_id,
            )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(ANALYSIS_ROOT / "learning_curves.png", dpi=150)
    plt.close(figure)


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(runs, historical, transition, original):
    by_id = {run["id"]: run for run in runs}
    historical_by_id = {row["configuration_id"]: row for row in historical}
    ranked = sorted(runs, key=lambda run: (-run["complete"]["validation_correct"], run["id"]))
    best = ranked[0]
    reference = by_id["lr1e-3_bs32"]
    lr_rows = []
    batch_rows = []
    all_rows = []
    per_class_rows = []
    for config in CONFIGS:
        run = by_id[config["id"]]
        complete = run["complete"]
        old = historical_by_id[config["id"]]
        all_rows.append(
            [
                config["id"],
                config["learning_rate"],
                config["batch_size"],
                complete["best_epoch"],
                complete["completed_epochs"],
                complete["termination_reason"],
                f"{complete['validation_correct']}/492",
                f"{complete['accuracy']:.6f}",
                f"{complete['macro_f1']:.6f}",
                f"{old['validation_correct']}/505",
                old["termination_reason"],
                old["best_epoch"],
            ]
        )
        if config["batch_size"] == 32:
            lr_rows.append(all_rows[-1])
        if config["learning_rate"] == 1e-3:
            batch_rows.append(all_rows[-1])
        for name in CLASS_NAMES:
            per_class = run["metrics"]["per_class"][name]
            per_class_rows.append(
                [
                    config["id"],
                    name,
                    per_class["support"],
                    f"{per_class['precision']:.6f}",
                    f"{per_class['recall']:.6f}",
                    f"{per_class['f1']:.6f}",
                ]
            )
    headers = [
        "Configuration",
        "Learning rate",
        "Batch size",
        "Best epoch",
        "Epochs run",
        "Stopping reason",
        "Frozen correct",
        "Frozen accuracy",
        "Frozen macro-F1",
        "Historical correct",
        "Historical stop",
        "Historical best epoch",
    ]
    original_lr = next(row for row in original if row["type"] == "lr" and row["lr"] == 0.001)
    text = f"""# {STUDY_ID}

Status: separate proposed study, pending author review. This file does not replace the historical EXP-012 results and does not update Table 19 or the thesis document.

## Authorization boundary

The previous decision was NO-GO for replacing the historical EXP-012 study or retuning EXP-001–EXP-011. The present runs are a new study on the accepted frozen 2,016/492 split. They do not authorize a change to those experiments.

## Results

{markdown_table(headers, all_rows)}

Highest frozen-split validation accuracy: `{best['id']}` with {best['complete']['validation_correct']}/492 and macro-F1 {best['complete']['macro_f1']:.6f}. The reference configuration `lr1e-3_bs32` has {reference['complete']['validation_correct']}/492 and macro-F1 {reference['complete']['macro_f1']:.6f}. The gap is {best['complete']['validation_correct'] - reference['complete']['validation_correct']} validation image(s). One training seed and a shared selection/reporting split are not enough to treat another configuration as universally superior, and this gap does not authorize retraining EXP-001–EXP-011.

## Learning rate at batch size 32

{markdown_table(headers, lr_rows)}

## Batch size at learning rate 1e-3

{markdown_table(headers, batch_rows)}

## Per-class validation metrics

{markdown_table(["Configuration", "Class", "Support", "Precision", "Recall", "F1"], per_class_rows)}

## Convergence

Epoch histories are in each `history.json`. Learning curves are `analysis/learning_curves.png`. A stopping reason of `epoch_budget` means all 15 epochs ran. `early_stopping` means patience ended the run before epoch 15. When patience is also exhausted on epoch 15 itself, the reason remains `epoch_budget` and `early_stopping_flag_on_final_epoch` is true, because no epoch was skipped.

## Historical comparison

The controlled historical study used 2,022/505 images. Its six `COMPLETE.json` files remain the record of that study. The original table in `results/hyperparameter_analysis/results.json` reports {original_lr['best_val']}% at learning rate 0.001, batch size 32, epoch {original_lr['best_epoch']}. The trainer that wrote that table is not in the repository. These frozen-split runs are not a reconstruction of the 86.08% result.

Direct membership comparison between the Keras lists and the frozen lists: {transition['stay_train']} images stay in training, {transition['stay_validation']} stay in validation, {transition['validation_to_train']} move from validation to training, {transition['train_to_validation']} move from training to validation, {transition['removed']} historical images are absent, and {transition['added']} frozen images were absent from the historical lists. Accuracy differences therefore combine duplicate removal with a different train/validation assignment. They are not attributed to duplicate removal alone.

## Committee comments

Comment 9: the frozen split is the accepted per-class redraw after the recorded removals. This study uses that split. It still selects the checkpoint and reports performance on the same 492 images. It uses one training seed, while the three-seed requirement applies to EXP-001–EXP-003 and is already recorded for those experiments.

Comment 12: the frozen lists follow the accepted exclusion decisions checked at preflight. The frozen claim is not exhaustive photograph-level or object-level independence. This study did not open the 600-image Real World Dataset.

Comment 15: the model is EfficientNetB0 with a frozen ImageNet backbone and a fresh classification head. The batch comparison holds learning rate at 1e-3. Epoch counts and the actual stopping reason are in the table above.

Comment 25: the historical 86.08% figure remains a separate result whose original implementation is unavailable. The frozen-split study does not replace the explanation of that figure. Architecture ranking continues to rest on the three-seed EXP-001–EXP-003 results, not on this one-seed sensitivity study.

## Limitations

"""
    for item in ACCEPTED_LIMITATIONS:
        text += f"- {item}\n"
    text += """
## Impact on EXP-001–EXP-011

No checkpoint, configuration, or manifest from EXP-001–EXP-011 was modified. None of those checkpoints was loaded. The official final model and Table 19 were not changed.
"""
    assert_study_output(ANALYSIS_ROOT / "REPORT.md")
    (ANALYSIS_ROOT / "REPORT.md").write_text(text, encoding="utf-8")
    with (ANALYSIS_ROOT / "results_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(all_rows)


def main():
    errors = pinned_hash_errors()
    if errors:
        raise RuntimeError("Historical evidence changed before analysis: " + "; ".join(errors))
    runs = [load_run(config["id"]) for config in CONFIGS]
    historical = historical_rows()
    transition = membership_transition()
    if transition["added"] != 0:
        raise RuntimeError("Frozen split contains images that were not in the historical lists")
    original = json.loads(
        (PROJECT_ROOT / "results/hyperparameter_analysis/results.json").read_text(encoding="utf-8")
    )
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    write_curves(runs)
    write_report(runs, historical, transition, original)
    summary = []
    for run in runs:
        complete = run["complete"]
        summary.append(
            {
                "id": run["id"],
                "correct": complete["validation_correct"],
                "accuracy": complete["accuracy"],
                "macro_f1": complete["macro_f1"],
                "best_epoch": complete["best_epoch"],
                "completed_epochs": complete["completed_epochs"],
                "termination_reason": complete["termination_reason"],
                "checkpoint_sha256": run["checkpoint_sha256"],
            }
        )
    write_json(
        ANALYSIS_ROOT / "findings.json",
        {
            "study_id": STUDY_ID,
            "status": "separate_proposed_study_pending_author_review",
            "runs": summary,
            "membership_transition": transition,
            "class_support": {
                name: runs[0]["metrics"]["per_class"][name]["support"] for name in CLASS_NAMES
            },
            "val_support_check": dict(
                Counter(
                    row["true_label"]
                    for row in csv.DictReader(
                        (FULL_RUNS_ROOT / CONFIGS[0]["id"] / "val_predictions.csv").open(encoding="utf-8")
                    )
                )
            ),
        },
    )
    print("ANALYSIS_COMPLETE")
    for row in summary:
        print(
            f"{row['id']} {row['correct']}/492 acc={row['accuracy']:.6f} "
            f"macro_f1={row['macro_f1']:.6f} best={row['best_epoch']} "
            f"ran={row['completed_epochs']} {row['termination_reason']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
