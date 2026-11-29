"""Build the 25 November 2026 EXP-001–004 results record from saved artifacts.

This script reads run JSON, prediction CSV files, manifests, and checkpoint
bytes. It writes only inside this directory and appends one registry key.
It does not train, score a model, open the held-out set, or edit a run.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
EXPERIMENTS = ("EXP-001", "EXP-002", "EXP-003", "EXP-004")
SEEDS = (42, 123, 456)
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
TRAIN_SHA = "bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549"
VAL_SHA = "4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc"
MANIFEST = ROOT / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21"
EVALUATED = {
    "EXP-001": "model.keras",
    "EXP-002": "best.keras",
    "EXP-003": "published.keras",
    "EXP-004": "published.keras",
}
OBJECTIVES = {
    "EXP-001": "Scratch CNN baseline on the frozen TrashNet split.",
    "EXP-002": "MobileNetV2 ImageNet initialization with a new classification head.",
    "EXP-003": "EfficientNetB0 ImageNet initialization with a new classification head and no augmentation.",
    "EXP-004": "EfficientNetB0 ImageNet initialization with a new classification head and training-only augmentation.",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values):
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def run_dir(experiment, seed):
    return ROOT / "experiments" / experiment / "runs" / f"seed_{seed}_freeze_2026_11_21"


def metrics_from_predictions(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matrix = [[0] * 6 for _ in range(6)]
    for row in rows:
        matrix[int(row["true_index"])][int(row["predicted_index"])] += 1
    per_class = {}
    for index, name in enumerate(CLASSES):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(6)) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = 0.0 if true_positive + false_positive == 0 else true_positive / (true_positive + false_positive)
        recall = 0.0 if true_positive + false_negative == 0 else true_positive / (true_positive + false_negative)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(matrix[index]),
        }
    correct = sum(matrix[i][i] for i in range(6))
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "macro_precision": sum(per_class[name]["precision"] for name in CLASSES) / 6,
        "macro_recall": sum(per_class[name]["recall"] for name in CLASSES) / 6,
        "macro_f1": sum(per_class[name]["f1"] for name in CLASSES) / 6,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "paths": [row["path"] for row in rows],
    }


def collect():
    if sha256(MANIFEST / "train.txt") != TRAIN_SHA or sha256(MANIFEST / "val.txt") != VAL_SHA:
        raise RuntimeError("Frozen manifest hash changed")
    train_lines = [line.strip() for line in (MANIFEST / "train.txt").read_text().splitlines() if line.strip()]
    val_lines = [line.strip() for line in (MANIFEST / "val.txt").read_text().splitlines() if line.strip()]
    if len(train_lines) != 2016 or len(val_lines) != 492 or set(train_lines) & set(val_lines):
        raise RuntimeError("Frozen split counts or overlap changed")
    runs = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            directory = run_dir(experiment, seed)
            evaluation = load(directory / "evaluation.json")
            selection = load(directory / "selection.json")
            history = load(directory / "history.json")
            config = load(directory / "config.json")
            timing = load(directory / "timing.json")
            environment = load(directory / "environment.json")
            status = load(directory / "status.json")
            epochs = history["epochs"]
            selected = next(
                row for row in epochs
                if row["global_epoch"] == selection["global_epoch"] and row["phase"] == selection["phase"]
            )
            final = epochs[-1]
            predictions = metrics_from_predictions(directory / "val_predictions.csv")
            checkpoint = directory / EVALUATED[experiment]
            digest = sha256(checkpoint)
            if digest != evaluation["checkpoint_sha256"] or digest != selection["sha256"]:
                raise RuntimeError(f"Checkpoint hash mismatch for {experiment} seed {seed}")
            if predictions["paths"] != val_lines:
                raise RuntimeError(f"Prediction order mismatch for {experiment} seed {seed}")
            if abs(predictions["accuracy"] - evaluation["accuracy"]) > 1e-12:
                raise RuntimeError(f"Accuracy mismatch for {experiment} seed {seed}")
            if abs(predictions["macro_f1"] - evaluation["macro_f1"]) > 1e-12:
                raise RuntimeError(f"Macro-F1 mismatch for {experiment} seed {seed}")
            if evaluation["val_loss"] != selected["val_loss"]:
                raise RuntimeError(f"Validation loss mismatch for {experiment} seed {seed}")
            if predictions["confusion_matrix"] != evaluation["confusion_matrix"]:
                raise RuntimeError(f"Confusion matrix mismatch for {experiment} seed {seed}")
            runs.append({
                "experiment": experiment,
                "objective": OBJECTIVES[experiment],
                "seed": seed,
                "status": status["state"],
                "architecture": config["architecture"],
                "preprocessing": config["preprocessing"],
                "augmentation": config["augmentation"],
                "class_weight": config["class_weight"],
                "loss": config["loss"],
                "label_smoothing": config["label_smoothing"],
                "batch_size": config["batch_size"],
                "optimizer": config["optimizer"],
                "phases": config["phases"],
                "early_stopping": config["early_stopping"],
                "batch_normalization": config["batch_normalization"],
                "selection_rule": config["selection_rule"],
                "initialization": config["initialization"],
                "selected_phase": selection["phase"],
                "selected_epoch_in_phase": selection["epoch_in_phase"],
                "selected_global_epoch": selection["global_epoch"],
                "selected_train_accuracy": selected["accuracy"],
                "selected_train_loss": selected["loss"],
                "selected_val_accuracy_keras": selected["val_accuracy"],
                "selected_val_loss": selected["val_loss"],
                "final_phase": final["phase"],
                "final_epoch_in_phase": final["epoch_in_phase"],
                "final_global_epoch": final["global_epoch"],
                "final_train_accuracy": final["accuracy"],
                "final_train_loss": final["loss"],
                "final_val_accuracy_keras": final["val_accuracy"],
                "final_val_loss": final["val_loss"],
                "validation_accuracy": evaluation["accuracy"],
                "validation_correct": predictions["correct"],
                "macro_precision": predictions["macro_precision"],
                "macro_recall": predictions["macro_recall"],
                "macro_f1": evaluation["macro_f1"],
                "per_class": evaluation["per_class"],
                "confusion_matrix": evaluation["confusion_matrix"],
                "checkpoint": f"experiments/{experiment}/runs/seed_{seed}_freeze_2026_11_21/{EVALUATED[experiment]}",
                "checkpoint_sha256": digest,
                "epochs_by_phase": {
                    str(phase): sum(row["phase"] == phase for row in epochs)
                    for phase in sorted({row["phase"] for row in epochs})
                },
                "duration_seconds": timing["duration_seconds"],
                "started_at": timing["started_at"],
                "ended_at": timing["ended_at"],
                "history": [
                    {
                        "phase": row["phase"],
                        "global_epoch": row["global_epoch"],
                        "accuracy": row["accuracy"],
                        "loss": row["loss"],
                        "val_accuracy": row["val_accuracy"],
                        "val_loss": row["val_loss"],
                    }
                    for row in epochs
                ],
                "python": environment["python_version"],
                "tensorflow": environment["tensorflow"],
                "keras": environment["keras"],
                "op_determinism_enabled": environment["op_determinism_enabled"],
                "git_commit": config["git"]["commit"],
                "git_dirty": config["git"]["dirty"],
                "n_train": config["provenance"]["n_train"],
                "n_validation": config["provenance"]["n_validation"],
                "train_sha256": config["provenance"]["train_txt_sha256"],
                "val_sha256": config["provenance"]["val_txt_sha256"],
                "training_seed_redraws_split": config["provenance"]["training_seed_redraws_split"],
            })
    return runs


def summaries(runs):
    output = {}
    keys = (
        "validation_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "selected_train_accuracy",
        "selected_train_loss",
        "selected_val_loss",
    )
    for experiment in EXPERIMENTS:
        rows = [row for row in runs if row["experiment"] == experiment]
        output[experiment] = {}
        for key in keys:
            mean, deviation = mean_std([row[key] for row in rows])
            output[experiment][key] = {"mean": mean, "sample_std": deviation, "values": [row[key] for row in rows]}
        per_class = {}
        for name in CLASSES:
            for metric in ("precision", "recall", "f1"):
                values = [row["per_class"][name][metric] for row in rows]
                mean, deviation = mean_std(values)
                per_class[f"{name}_{metric}"] = {"mean": mean, "sample_std": deviation}
        output[experiment]["per_class"] = per_class
    return output


def phase_boundaries(rows):
    """Place one boundary halfway between the last phase-1 epoch and the first phase-2 epoch."""
    grouped = {}
    for row in rows:
        phase2 = [item["global_epoch"] for item in row["history"] if item["phase"] == 2]
        if not phase2:
            continue
        grouped.setdefault(min(phase2) - 0.5, []).append(row["seed"])
    return grouped


def draw_phase_boundaries(axis, rows, colors):
    for boundary, seeds in sorted(phase_boundaries(rows).items()):
        seeds = sorted(seeds)
        if len(seeds) == 1:
            color = colors[seeds[0]]
            text = f"seed {seeds[0]}"
        else:
            color = "#4d4d4d"
            text = "seeds " + ", ".join(str(seed) for seed in seeds)
        axis.axvline(boundary, color=color, linewidth=1.0, linestyle=":", zorder=2)
        axis.annotate(
            text,
            xy=(boundary, 0.98),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            xytext=(-3, 0),
            rotation=90,
            va="top",
            ha="right",
            fontsize=7,
            color=color,
        )


def plot_metric_curves(runs, experiments):
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {42: "#1f4e79", 123: "#c47b2b", 456: "#2f6f4e"}
    for experiment in experiments:
        rows = [row for row in runs if row["experiment"] == experiment]
        for metric, ylabel, filename in (
            (("accuracy", "val_accuracy"), "Accuracy", f"{experiment}_accuracy.png"),
            (("loss", "val_loss"), "Loss", f"{experiment}_loss.png"),
        ):
            figure, axis = plt.subplots(figsize=(8.2, 4.6))
            for row in rows:
                epochs = [item["global_epoch"] for item in row["history"]]
                axis.plot(epochs, [item[metric[0]] for item in row["history"]], color=colors[row["seed"]], linewidth=1.6, label=f"seed {row['seed']} training")
                axis.plot(epochs, [item[metric[1]] for item in row["history"]], color=colors[row["seed"]], linewidth=1.6, linestyle="--", label=f"seed {row['seed']} validation")
                chosen = next(item for item in row["history"] if item["global_epoch"] == row["selected_global_epoch"])
                axis.scatter([chosen["global_epoch"]], [chosen[metric[1]]], color=colors[row["seed"]], s=36, zorder=4, edgecolor="black", linewidth=0.6)
            draw_phase_boundaries(axis, rows, colors)
            axis.set_xlabel("Global epoch")
            axis.set_ylabel(ylabel)
            axis.set_title(f"{experiment} {ylabel.lower()} by global epoch")
            axis.legend(ncol=2, fontsize=7, frameon=False)
            figure.tight_layout()
            figure.savefig(figure_dir / filename, dpi=160)
            plt.close(figure)


def plot_curves(runs):
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_metric_curves(runs, EXPERIMENTS)
    for experiment in EXPERIMENTS:
        rows = [row for row in runs if row["experiment"] == experiment]
        figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
        for axis, row in zip(axes, rows):
            image = axis.imshow(row["confusion_matrix"], cmap="Blues")
            axis.set_xticks(range(6), [name[:4] for name in CLASSES], rotation=45, ha="right", fontsize=7)
            axis.set_yticks(range(6), [name[:4] for name in CLASSES], fontsize=7)
            axis.set_title(f"seed {row['seed']}", fontsize=9)
            for i in range(6):
                for j in range(6):
                    value = row["confusion_matrix"][i][j]
                    axis.text(j, i, str(value), ha="center", va="center", fontsize=6, color="white" if value > 40 else "black")
            figure.colorbar(image, ax=axis, fraction=0.046)
        figure.suptitle(f"{experiment} validation confusion matrices, 492 images", fontsize=11)
        figure.tight_layout()
        figure.savefig(figure_dir / f"{experiment}_confusion.png", dpi=160)
        plt.close(figure)


def write_tables(runs, grouped):
    table_dir = OUT / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    selected_fields = (
        "experiment", "seed", "validation_correct", "validation_accuracy", "macro_precision",
        "macro_recall", "macro_f1", "selected_train_accuracy", "selected_train_loss",
        "selected_val_loss", "selected_phase", "selected_epoch_in_phase", "selected_global_epoch",
        "checkpoint", "checkpoint_sha256", "duration_seconds", "status",
    )
    final_fields = (
        "experiment", "seed", "final_phase", "final_epoch_in_phase", "final_global_epoch",
        "final_train_accuracy", "final_val_accuracy_keras", "final_train_loss", "final_val_loss",
    )
    for name, fields in (("selected_epoch_metrics.csv", selected_fields), ("final_epoch_metrics.csv", final_fields)):
        with (table_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in runs:
                writer.writerow({field: row[field] for field in fields})
    with (table_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "seed", "class", "precision", "recall", "f1", "support"])
        for row in runs:
            for name in CLASSES:
                item = row["per_class"][name]
                writer.writerow([row["experiment"], row["seed"], name, item["precision"], item["recall"], item["f1"], item["support"]])
    with (table_dir / "mean_sample_std.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "metric", "mean", "sample_std_n_minus_1"])
        for experiment, block in grouped.items():
            for key, item in block.items():
                if key == "per_class":
                    continue
                writer.writerow([experiment, key, item["mean"], item["sample_std"]])
    with (table_dir / "confusion_matrices.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "seed", "true_class", *CLASSES])
        for row in runs:
            for index, name in enumerate(CLASSES):
                writer.writerow([row["experiment"], row["seed"], name, *row["confusion_matrix"][index]])


def fmt(value):
    """JSON encoding round-trips the stored float. Shorter formats do not."""
    return json.dumps(float(value))


def write_report(runs, grouped, interrupted):
    lines = []
    add = lines.append
    add("# EXP-001–EXP-004 frozen-split validation results")
    add("")
    add("Record date: 25 November 2026.")
    add("")
    add("This file is the current validation record for the 12 completed runs. Every metric below was read from the saved run artifacts while this record was built. The values are validation results on the frozen 492-image split. They are not independent test accuracy.")
    add("")
    add("## Split")
    add("")
    add("| Role | Path | Count | SHA-256 |")
    add("|---|---|---:|---|")
    add(f"| Training | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt` | 2016 | `{TRAIN_SHA}` |")
    add(f"| Validation | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt` | 492 | `{VAL_SHA}` |")
    add("")
    add("Class counts are the same in every run configuration: training cardboard 323, glass 400, metal 327, paper 471, plastic 385, trash 110; validation 80, 100, 78, 112, 96, 26. The path overlap between the two lists is 0. `training_seed_redraws_split` is false for every run. The same 492 paths appear in every prediction file, in manifest order.")
    add("")
    add("## Augmentation semantics")
    add("")
    add("EXP-001, EXP-002, and EXP-003 record `augmentation: null`. EXP-004 calls `RandomFlip(\"horizontal\")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, and `RandomContrast(0.2)` in Keras 3.10.0. These layers are inactive when `training` is false, so validation images are not augmented. The following ranges were checked against the installed layer objects and source, not against the class docstrings alone.")
    add("")
    add("- `RandomRotation(0.15)` stores factor `(-0.15, 0.15)`. The implementation multiplies each bound by 360, so the sampled angle is −54° to +54°. The docstring calls the factor a fraction of 2π; the executed conversion is the multiplication by 360.")
    add("- `RandomZoom(0.15)` stores height bounds `(-0.15, 0.15)` and sets `width_factor` to null, so width uses the same draw as height. The sampled scale is 0.85 to 1.15. The Keras docstring describes a positive factor as zooming out and a negative factor as zooming in, so the float argument includes both directions. The layer is not a zoom-in-only transform.")
    add("- `RandomContrast(0.2)` stores factor `(0.0, 0.2)` because its bounds are `(0, 1)` and the negative side is clamped at 0. The sampled multiplier is drawn from 1.0 to 1.2. The pixel update is `(x - channel mean) * multiplier + channel mean`. A multiplier of 1 leaves contrast unchanged. A multiplier above 1 increases contrast. This call does not sample a multiplier below 1, so it does not decrease contrast. The class docstring says a single float sets both bounds equal and would imply the range 0.8 to 1.2. That sentence does not match `_set_factor` for this layer. The saved run configuration’s statement “0% to +20%, not plus or minus 20%” matches the executed path.")
    add("")
    add("EXP-004 training accuracy and training loss are computed on augmented training batches. Validation accuracy and validation loss are computed on unaugmented validation images. A smaller training-validation gap than EXP-003 does not, by itself, prove better generalization.")
    add("")
    add("## Selected-epoch results")
    add("")
    add("Training accuracy and both losses are the history row at the selected epoch. Validation accuracy, macro-precision, macro-recall, and macro-F1 are computed from `val_predictions.csv`. Macro-precision and macro-recall are the unweighted means of the six per-class values. Macro-F1 is the unweighted mean of the six class F1 scores, and each class F1 is the harmonic mean of that class’s precision and recall.")
    add("")
    add("| Experiment | Seed | Correct | Validation accuracy | Macro-P | Macro-R | Macro-F1 | Train accuracy | Train loss | Val loss | Selected epoch | Checkpoint SHA-256 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in runs:
        add(
            f"| {row['experiment']} | {row['seed']} | {row['validation_correct']} | {fmt(row['validation_accuracy'])} | "
            f"{fmt(row['macro_precision'])} | {fmt(row['macro_recall'])} | {fmt(row['macro_f1'])} | "
            f"{fmt(row['selected_train_accuracy'])} | {fmt(row['selected_train_loss'])} | {fmt(row['selected_val_loss'])} | "
            f"phase {row['selected_phase']}, epoch {row['selected_epoch_in_phase']}, global {row['selected_global_epoch']} | "
            f"`{row['checkpoint_sha256']}` |"
        )
    add("")
    add("Checkpoint paths:")
    add("")
    for row in runs:
        add(f"- {row['experiment']} seed {row['seed']}: `{row['checkpoint']}`")
    add("")
    add("## Mean and sample standard deviation")
    add("")
    add("The sample standard deviation uses divisor n−1 over the three seeds. The inputs are the full-precision values above.")
    add("")
    add("| Experiment | Validation accuracy | Macro-F1 | Macro-precision | Macro-recall |")
    add("|---|---|---|---|---|")
    for experiment in EXPERIMENTS:
        block = grouped[experiment]
        add(
            f"| {experiment} | {fmt(block['validation_accuracy']['mean'])} ± {fmt(block['validation_accuracy']['sample_std'])} | "
            f"{fmt(block['macro_f1']['mean'])} ± {fmt(block['macro_f1']['sample_std'])} | "
            f"{fmt(block['macro_precision']['mean'])} ± {fmt(block['macro_precision']['sample_std'])} | "
            f"{fmt(block['macro_recall']['mean'])} ± {fmt(block['macro_recall']['sample_std'])} |"
        )
    add("")
    add("## Final epoch versus selected epoch")
    add("")
    add("For EXP-001 the final epoch is the selected epoch. For EXP-002, EXP-003, and EXP-004, later epochs were trained and were not selected when their validation accuracy did not set a new strict maximum.")
    add("")
    add("| Experiment | Seed | Final epoch | Final train accuracy | Final val accuracy | Final train loss | Final val loss |")
    add("|---|---:|---|---:|---:|---:|---:|")
    for row in runs:
        add(
            f"| {row['experiment']} | {row['seed']} | phase {row['final_phase']}, epoch {row['final_epoch_in_phase']}, global {row['final_global_epoch']} | "
            f"{fmt(row['final_train_accuracy'])} | {fmt(row['final_val_accuracy_keras'])} | {fmt(row['final_train_loss'])} | {fmt(row['final_val_loss'])} |"
        )
    add("")
    add("## Per-class metrics")
    add("")
    add("Supports are 80, 100, 78, 112, 96, and 26. Each cell is precision / recall / F1. The full values are in `tables/per_class_metrics.csv` and in each `evaluation.json`. Confusion matrices are in those evaluation files and in `figures/EXP-00N_confusion.png`.")
    add("")
    add("| Experiment | Seed | cardboard | glass | metal | paper | plastic | trash |")
    add("|---|---:|---|---|---|---|---|---|")
    for row in runs:
        cells = []
        for name in CLASSES:
            item = row["per_class"][name]
            cells.append(f"{item['precision']:.6f}/{item['recall']:.6f}/{item['f1']:.6f}")
        add(f"| {row['experiment']} | {row['seed']} | " + " | ".join(cells) + " |")
    add("")
    add("## Configuration")
    add("")
    add("All 12 runs use 224×224 images, batch size 32, Adam with β1 0.9, β2 0.999, ε 1e-7, and `amsgrad` false, sparse categorical cross-entropy, `label_smoothing` null, and `class_weight` null. Seeds are 42, 123, and 456. Phase 1 uses learning rate 0.001 for at most 10 epochs. EXP-002, EXP-003, and EXP-004 then use phase 2 at learning rate 1e-5 for at most 15 epochs. Early stopping monitors `val_accuracy` with patience 5 and restores the best weights. EXP-001 has no early stopping and keeps the weights after epoch 10.")
    add("")
    add("| Experiment | Initialization | Phase-2 batch-norm | Augmentation | Evaluated file |")
    add("|---|---|---|---|---|")
    add("| EXP-001 | `keras.utils.set_random_seed(training_seed)` then a new Sequential CNN. Pixels divided by 255. | No batch-norm layers. | None. | `model.keras` |")
    add("| EXP-002 | New MobileNetV2 with `weights=\"imagenet\"` and a new dense head. MobileNet preprocessing. | Phase 2 leaves the batch-norm layers inside the last 30 trainable. The saved call and the installed Keras path are stated below. | None. | `best.keras` |")
    add("| EXP-003 | New EfficientNetB0 with `weights=\"imagenet\"` and a new dense head. | Every base batch-norm layer is set non-trainable before the phase-2 compile. | None. | `published.keras` |")
    add("| EXP-004 | Same builder as EXP-003. | Same batch-norm rule as EXP-003. | Training-only, ranges above. | `published.keras` |")
    add("")
    add("Completed phase epoch counts and durations are in `metrics.json`. Layer counts, parameter counts, the classification head, and dropout are in `tables/hyperparameters.csv`. Base-model layer counts are separate from complete-model layer counts. InputLayer `trainable` is unset in the saved configs and is counted as neither frozen nor trainable. Trainable and frozen layer counts include layers that have no parameters. The three seeds of each experiment have the same counts.")
    add("")
    add("For EXP-002, the saved graph calls MobileNetV2 with `training=false`. Installed Keras 3.10.0 `operation_fn` replaces a child `training` argument with the outer call’s training value when that value is not null, and `train_step` calls the model with `training=True`. `BatchNormalization.call` updates moving mean and moving variance only when `training` and `layer.trainable` are both true. Phase 1 leaves the base non-trainable, so that path does not update moving statistics. Phase 2 leaves the 11 batch-norm layers in the last 30 trainable, so that path updates their moving statistics. Gamma and beta are the trainable batch-norm parameters; moving statistics remain non-trainable variables. Those tensors were not compared before and after a step. EXP-003 and EXP-004 set every base batch-norm layer non-trainable before the phase-2 compile, including the 7 batch-norm layers inside the last 30, so this record does not claim that their moving statistics update.")
    add("")
    add("## Training independence and the interrupted run")
    add("")
    add("`build_exp001` seeds the generator and builds a new CNN with no loaded thesis checkpoint. `build_exp002` seeds the generator and builds MobileNetV2 from ImageNet weights with a new head. `build_model` does the same for EfficientNetB0. `load_model` in the trainers reloads the checkpoint written by that same run before prediction. The three seeds are separate directories and separate fits from epoch 1.")
    add("")
    add(f"The interrupted EXP-002 seed 42 directory is `{interrupted['path']}`. Its status file still says `{interrupted['status']}` because the shutdown did not reach the normal stop writer. It has {interrupted['epochs']} completed history epochs, no `evaluation.json`, and no `val_predictions.csv`. Its `best.keras` SHA-256 is `{interrupted['sha256']}`. The completed replacement checkpoint SHA-256 is `{interrupted['completed_sha256']}`. The files are different. The trainer used for the replacement builds a new model and has no `initial_epoch` argument. The interrupted file was not the initialization of the completed run.")
    add("")
    add("## EXP-002 seed 456 loss reporting error")
    add("")
    seed456 = next(row for row in runs if row["experiment"] == "EXP-002" and row["seed"] == 456)
    add(f"The selected history row is phase {seed456['selected_phase']}, epoch {seed456['selected_epoch_in_phase']}, global epoch {seed456['selected_global_epoch']}. Training loss is {fmt(seed456['selected_train_loss'])}. Validation loss is {fmt(seed456['selected_val_loss'])}. `evaluation.json` stores the same validation loss. The training log prints those values rounded to four decimals as 0.1418 and 0.4202. The figures 0.16433514654636383 and 0.3995581865310669 do not occur in this run. They were a reporting error in an earlier verification message. No training artifact was changed.")
    add("")
    add("## Overfitting and underfitting")
    add("")
    add("The gap is selected-epoch training accuracy minus selected-epoch Keras validation accuracy. It describes the curves. It is not, by itself, a proof that a model has memorized the training images, and for EXP-004 the training side is measured on augmented images.")
    add("")
    add("| Experiment | Seed | Selected accuracy gap | Final accuracy gap |")
    add("|---|---:|---:|---:|")
    for row in runs:
        add(
            f"| {row['experiment']} | {row['seed']} | "
            f"{fmt(row['selected_train_accuracy'] - row['selected_val_accuracy_keras'])} | "
            f"{fmt(row['final_train_accuracy'] - row['final_val_accuracy_keras'])} |"
        )
    add("")
    add("EXP-001 fails to identify trash, the minority class: precision, recall, and F1 are 0 for every seed. Training and validation accuracy both remain near 0.55. Those are observed signs of overall underfitting. These runs do not establish a cause. EXP-002, EXP-003, and EXP-004 have higher training accuracy than validation accuracy at the selected epoch, and the final epoch is usually farther apart. Early stopping and the strict validation-accuracy rule keep the reported checkpoint at the earlier maximum. Validation-based checkpoint selection may introduce optimistic selection bias, because those checkpoints are chosen on the same 492 images used to report the score. EXP-001 reports the epoch-10 weights and does not search over checkpoints. For EXP-004, training accuracy is measured on augmented batches, so a smaller training–validation gap than EXP-003 is not evidence of better generalization.")
    add("")
    add("## Reproducibility and dataset limitations")
    add("")
    add("Every run records Python 3.9.21, TensorFlow 2.16.2, Keras 3.10.0, CPU execution, `op_determinism_enabled` false, Git commit `55e47441ed290e996d0c444463b91435748396c8`, and a dirty worktree. The 27 files in each `source_snapshot/files` tree are the code-provenance record. Operation determinism was off, so another execution is not promised to be bit-identical.")
    add("")
    add("The frozen split removed confirmed copied frames. Unresolved physical-object identity and the incomplete perceptual near-duplicate search remain properties of that split. This record does not close them. Comment 10 on the external class maps remains open and is outside these four experiments. No McNemar test was run, no final model was selected, and the 600-image set was not opened.")
    add("")
    add("## Committee-comment status for these runs")
    add("")
    add("Word comment 118 is met for the runs: the split is stratified, three seeds exist, and the mean and sample standard deviation are reported. The shared validation set remains a limitation that the thesis must state. Comment 130 is met by the saved configurations and still needs to be copied into the thesis table. Comment 131 is met for the weight statement: every run has `class_weight` null. A weighted comparison was not trained. Comment 145 is met by the EXP-001 histories and by the recorded zero trash recall; the explanation belongs in the thesis. Comment 176 is not met yet: the paired predictions exist, and the test has not been run. Comment 183 is met for the three-seed summary and remains open for the wording of any architecture ranking. Comment 508 is met for these runs: the 600-image set was not used to train or select them. Comments about external datasets, TTA, ensembles, EXP-012, and the held-out column remain open. Not every committee comment is closed.")
    add("")
    add("## Figures and tables")
    add("")
    add("Curves connect the saved epoch values without smoothing. The outlined point is the selected checkpoint’s validation value. EXP-001 has one phase and no phase boundary. EXP-002 and EXP-004 complete 10 phase-1 epochs for every seed, so their existing figures use one dotted line at global epoch 10.5. Those two figures were not redrawn. EXP-003 seed 123 completes 9 phase-1 epochs, so its boundary is 9.5. Seeds 42 and 456 complete 10, so they share one boundary at 10.5. The redrawn EXP-003 accuracy and loss figures use one line at 9.5 labeled for seed 123 and one shared line at 10.5 labeled for seeds 42 and 456.")
    add("")
    for experiment in EXPERIMENTS:
        add(f"- `figures/{experiment}_accuracy.png`")
        add(f"- `figures/{experiment}_loss.png`")
        add(f"- `figures/{experiment}_confusion.png`")
    add("- `tables/selected_epoch_metrics.csv`")
    add("- `tables/final_epoch_metrics.csv`")
    add("- `tables/per_class_metrics.csv`")
    add("- `tables/mean_sample_std.csv`")
    add("- `tables/confusion_matrices.csv`")
    add("- `tables/hyperparameters.csv`")
    add("- `proposed_table19_exp001_004.md`")
    add("- `metrics.json`")
    add("")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


BATCH_NORMALIZATION_TEXT = {
    "EXP-001": "The CNN has no batch-norm layers.",
    "EXP-002": (
        "Saved phase1_best.keras freezes every base layer except the InputLayer, whose trainable flag is unset. "
        "Saved phase2_best.keras leaves the last 30 base layers trainable, including all 11 BatchNormalization layers in that tail. "
        "Gamma and beta of those 11 layers are trainable parameters (15680). moving_mean and moving_variance remain non-trainable variables in both phases (34112). "
        "The saved MobileNetV2 call stores training=false. Installed Keras 3.10.0 functional.py operation_fn replaces a child training keyword with the outer call's training value when that value is not None. "
        "tensorflow trainer.py train_step calls the model with training=True. batch_normalization.py updates moving statistics only when training and layer.trainable are both true. "
        "Under that call path, phase 1 does not update moving statistics, and phase 2 updates them for those 11 trainable layers. The tensors were not compared before and after a step."
    ),
    "EXP-003": (
        "Saved phase-2 checkpoints set all 49 base BatchNormalization layers trainable=false, including the 7 inside the last 30. Those 7 are frozen layers. "
        "Gamma and beta (42016) and moving statistics (42016) are non-trainable in both phases. The stem Normalization layer contributes 7 further non-trainable values and is outside the unfrozen tail. "
        "The saved EfficientNetB0 call has no training keyword. Because every base BatchNormalization layer is non-trainable, this record does not claim that moving statistics update."
    ),
    "EXP-004": (
        "Same batch-norm state as EXP-003. Saved phase-2 checkpoints set all 49 base BatchNormalization layers trainable=false, including the 7 inside the last 30. "
        "Gamma and beta (42016) and moving statistics (42016) are non-trainable in both phases. The stem Normalization layer contributes 7 further non-trainable values. "
        "The saved EfficientNetB0 call has no training keyword. This record does not claim that moving statistics update."
    ),
}

ARCHITECTURE_FIELDS = {
    "classification_head": {
        "EXP-001": "GlobalAveragePooling2D, Dense(128, relu), Dropout(0.3), Dense(6, softmax), after three Conv2D 3x3 relu and MaxPooling2D 2x2 blocks with 32, 64, and 128 filters. No pretrained base.",
        "EXP-002": "GlobalAveragePooling2D, Dense(128, relu), Dropout(0.3), Dense(6, softmax), after MobileNetV2 include_top=false.",
        "EXP-003": "GlobalAveragePooling2D, Dense(128, relu), Dropout(0.3), Dense(6, softmax), after EfficientNetB0 include_top=false.",
        "EXP-004": "Same classification head as EXP-003. RandomFlip, RandomRotation, RandomZoom, and RandomContrast are applied before the base and are not part of the head.",
    },
    "dropout": {
        "EXP-001": "Classification-head Dropout rate 0.3. No seed argument. No other dropout layers.",
        "EXP-002": "Classification-head Dropout rate 0.3. No seed argument. The MobileNetV2 base contains no Dropout layers. Saved call nodes store training=false; installed operation_fn replaces that value during fit when the outer training flag is not None, so the stored false does not show that dropout was disabled in training.",
        "EXP-003": "Classification-head Dropout rate 0.3. No seed argument. The EfficientNetB0 base contains 9 Dropout layers. Their saved rates are 0.025, 0.05, 0.075, 0.0875, 0.1125, 0.125, 0.15, 0.1625, and 0.175.",
        "EXP-004": "Same dropout configuration as EXP-003.",
    },
    "layer_counts": {
        "EXP-001": {
            "base_model_layers": None,
            "base_model_note": "no pretrained base",
            "complete_model_layers": 11,
            "complete_model_definition": "saved Sequential layers, including its InputLayer",
            "input_layers_trainable_unset": 1,
            "phase_1": {"frozen_layers": 0, "trainable_layers": 10},
            "phase_2": None,
            "source": "model.keras for seeds 42, 123, and 456",
        },
        "EXP-002": {
            "base_model_layers": 154,
            "base_model_includes_its_input_layer": True,
            "complete_model_layers": 159,
            "complete_model_definition": "outer layers excluding the Functional wrapper, plus every base layer; both InputLayers are included",
            "input_layers_trainable_unset": 2,
            "phase_1": {"base_frozen_layers": 153, "base_trainable_layers": 0, "complete_frozen_layers": 153, "complete_trainable_layers": 4},
            "phase_2": {
                "base_frozen_layers": 123,
                "base_trainable_layers": 30,
                "complete_frozen_layers": 123,
                "complete_trainable_layers": 34,
                "last_30_base_layers_trainable": 30,
                "last_30_base_layers_frozen": 0,
                "batch_norm_layers_in_last_30": 11,
                "batch_norm_layers_in_last_30_trainable": 11,
            },
            "source": "phase1_best.keras and phase2_best.keras for seeds 42, 123, and 456",
        },
        "EXP-003": {
            "base_model_layers": 238,
            "base_model_includes_its_input_layer": True,
            "complete_model_layers": 243,
            "complete_model_definition": "outer layers excluding the Functional wrapper, plus every base layer; both InputLayers are included",
            "input_layers_trainable_unset": 2,
            "phase_1": {"base_frozen_layers": 237, "base_trainable_layers": 0, "complete_frozen_layers": 237, "complete_trainable_layers": 4},
            "phase_2": {
                "base_frozen_layers": 214,
                "base_trainable_layers": 23,
                "complete_frozen_layers": 214,
                "complete_trainable_layers": 27,
                "last_30_base_layers_trainable": 23,
                "last_30_base_layers_frozen": 7,
                "batch_norm_layers_in_last_30": 7,
                "batch_norm_layers_in_last_30_trainable": 0,
            },
            "source": "phase1_best.keras and phase2_best.keras for seeds 42, 123, and 456",
        },
        "EXP-004": {
            "base_model_layers": 238,
            "base_model_includes_its_input_layer": True,
            "complete_model_layers": 247,
            "complete_model_definition": "outer layers excluding the Functional wrapper, plus every base layer; both InputLayers and the four augmentation layers are included",
            "augmentation_layers": 4,
            "augmentation_layers_have_zero_parameters": True,
            "input_layers_trainable_unset": 2,
            "phase_1": {"base_frozen_layers": 237, "base_trainable_layers": 0, "complete_frozen_layers": 237, "complete_trainable_layers": 8},
            "phase_2": {
                "base_frozen_layers": 214,
                "base_trainable_layers": 23,
                "complete_frozen_layers": 214,
                "complete_trainable_layers": 31,
                "last_30_base_layers_trainable": 23,
                "last_30_base_layers_frozen": 7,
                "batch_norm_layers_in_last_30": 7,
                "batch_norm_layers_in_last_30_trainable": 0,
            },
            "source": "phase1_best.keras and phase2_best.keras for seeds 42, 123, and 456",
        },
    },
    "parameter_counts": {
        "EXP-001": {
            "total": 110534,
            "total_equals_weight_file_elements": True,
            "seeds_identical": [42, 123, 456],
            "phase_1": {"trainable": 110534, "non_trainable": 0},
            "phase_2": None,
        },
        "EXP-002": {
            "total": 2422726,
            "total_equals_weight_file_elements": True,
            "seeds_identical": [42, 123, 456],
            "phase_1": {"trainable": 164742, "non_trainable": 2257984},
            "phase_2": {"trainable": 1691142, "non_trainable": 731584},
            "batch_norm_gamma_beta_trainable_phase_1": 0,
            "batch_norm_gamma_beta_trainable_phase_2": 15680,
            "batch_norm_gamma_beta_frozen_phase_2": 18432,
            "batch_norm_moving_statistics_non_trainable": 34112,
        },
        "EXP-003": {
            "total": 4214313,
            "total_equals_weight_file_elements": True,
            "seeds_identical": [42, 123, 456],
            "phase_1": {"trainable": 164742, "non_trainable": 4049571},
            "phase_2": {"trainable": 1648102, "non_trainable": 2566211},
            "batch_norm_gamma_beta_trainable_both_phases": 0,
            "batch_norm_gamma_beta_frozen": 42016,
            "batch_norm_moving_statistics_non_trainable": 42016,
            "stem_normalization_non_trainable": 7,
        },
        "EXP-004": {
            "total": 4214313,
            "total_equals_weight_file_elements": True,
            "seeds_identical": [42, 123, 456],
            "phase_1": {"trainable": 164742, "non_trainable": 4049571},
            "phase_2": {"trainable": 1648102, "non_trainable": 2566211},
            "batch_norm_gamma_beta_trainable_both_phases": 0,
            "batch_norm_gamma_beta_frozen": 42016,
            "batch_norm_moving_statistics_non_trainable": 42016,
            "stem_normalization_non_trainable": 7,
            "augmentation_parameters": 0,
        },
    },
    "documentation_limits": {
        "EXP-001": "InputLayer trainable is unset and that layer has no parameters. No requested count was unknown.",
        "EXP-002": "InputLayer trainable is unset and those layers have no parameters. Moving-statistic updates were not measured by comparing tensors before and after a training step; the update statement is the installed Keras 3.10.0 call path. No requested parameter count was unknown.",
        "EXP-003": "InputLayer trainable is unset and those layers have no parameters. The stem Normalization weights are 7 non-trainable values in the weight file (mean length 3, variance length 3, count scalar). No requested parameter count was unknown. Moving-statistic updates are not claimed.",
        "EXP-004": "Same limits as EXP-003. The four augmentation layers add no parameters. No requested parameter count was unknown. Moving-statistic updates are not claimed.",
    },
}


def write_hyperparameters(runs):
    path = OUT / "tables" / "hyperparameters.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["field", *EXPERIMENTS])
        sample = {experiment: next(row for row in runs if row["experiment"] == experiment and row["seed"] == 42) for experiment in EXPERIMENTS}
        rows = [
            ("objective", lambda row: row["objective"]),
            ("initialization", lambda row: row["initialization"]),
            ("preprocessing", lambda row: row["preprocessing"]),
            ("augmentation", lambda row: json.dumps(row["augmentation"], sort_keys=True)),
            ("loss", lambda row: row["loss"]),
            ("label_smoothing", lambda row: row["label_smoothing"]),
            ("class_weight", lambda row: row["class_weight"]),
            ("batch_size", lambda row: row["batch_size"]),
            ("optimizer", lambda row: json.dumps(row["optimizer"], sort_keys=True)),
            ("phases", lambda row: json.dumps(row["phases"], sort_keys=True)),
            ("early_stopping", lambda row: json.dumps(row["early_stopping"], sort_keys=True)),
            ("batch_normalization", lambda row: BATCH_NORMALIZATION_TEXT[row["experiment"]]),
            ("classification_head", lambda row: ARCHITECTURE_FIELDS["classification_head"][row["experiment"]]),
            ("dropout", lambda row: ARCHITECTURE_FIELDS["dropout"][row["experiment"]]),
            ("layer_counts", lambda row: json.dumps(ARCHITECTURE_FIELDS["layer_counts"][row["experiment"]], sort_keys=True)),
            ("parameter_counts", lambda row: json.dumps(ARCHITECTURE_FIELDS["parameter_counts"][row["experiment"]], sort_keys=True)),
            ("documentation_limits", lambda row: ARCHITECTURE_FIELDS["documentation_limits"][row["experiment"]]),
            ("selection_rule", lambda row: row["selection_rule"]),
            ("seeds", lambda row: "42, 123, 456"),
            ("train_images", lambda row: row["n_train"]),
            ("validation_images", lambda row: row["n_validation"]),
        ]
        for field, getter in rows:
            writer.writerow([field, *[getter(sample[experiment]) for experiment in EXPERIMENTS]])


def write_table19(grouped):
    lines = [
        "# Proposed Table 19 update for EXP-001–EXP-004",
        "",
        "Date: 25 November 2026. This proposal is separate from the historical 501-image registry cells and from the current thesis Word file. It does not fill the 600-image column.",
        "",
        "Metric set: validation on the frozen 492-image split. All three seeds use that same fixed validation split. The same split selects the EXP-002, EXP-003, and EXP-004 checkpoints. EXP-001 reports the epoch-10 weights. Sample standard deviation uses divisor n−1.",
        "",
        "The first table keeps full precision. The presentation table expresses accuracy and Macro-F1 as percentages: 100 times the full-precision mean and sample standard deviation, rounded to two decimal places.",
        "",
        "| Experiment | Model | Validation images | Accuracy mean ± sample SD | Macro-F1 mean ± sample SD | Seeds | Held-out 600-image cell |",
        "|---|---|---:|---|---|---|---|",
    ]
    labels = {
        "EXP-001": "CNN, trained from scratch",
        "EXP-002": "MobileNetV2, ImageNet initialization",
        "EXP-003": "EfficientNetB0, no augmentation",
        "EXP-004": "EfficientNetB0, training-only augmentation",
    }
    for experiment in EXPERIMENTS:
        block = grouped[experiment]
        lines.append(
            f"| {experiment} | {labels[experiment]} | 492 | "
            f"{fmt(block['validation_accuracy']['mean'])} ± {fmt(block['validation_accuracy']['sample_std'])} | "
            f"{fmt(block['macro_f1']['mean'])} ± {fmt(block['macro_f1']['sample_std'])} | "
            "42, 123, 456 | Not evaluated |"
        )
    lines.extend([
        "",
        "## Presentation version",
        "",
        "Accuracy and Macro-F1 are percentage mean ± sample SD, rounded to two decimal places. All three seeds use the same fixed 492-image validation split. The held-out column is Not evaluated for the current checkpoints.",
        "",
        "| Experiment | Model | Validation images | Accuracy mean ± sample SD (%) | Macro-F1 mean ± sample SD (%) | Seeds | Held-out 600-image cell |",
        "|---|---|---:|---|---|---|---|",
    ])
    for experiment in EXPERIMENTS:
        block = grouped[experiment]
        lines.append(
            f"| {experiment} | {labels[experiment]} | 492 | "
            f"{block['validation_accuracy']['mean'] * 100:.2f} ± {block['validation_accuracy']['sample_std'] * 100:.2f} | "
            f"{block['macro_f1']['mean'] * 100:.2f} ± {block['macro_f1']['sample_std'] * 100:.2f} | "
            "42, 123, 456 | Not evaluated |"
        )
    lines.extend([
        "",
        "These cells replace the reporting role of the earlier single-run percentages and of the 501-image registry cells. Those older cells stay in their original files as historical records.",
        "",
    ])
    (OUT / "proposed_table19_exp001_004.md").write_text("\n".join(lines), encoding="utf-8")


def registry_payload(runs):
    records = []
    for row in runs:
        records.append({
            "experiment_id": row["experiment"],
            "seed": row["seed"],
            "split_id": "TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21",
            "metric_set": "VALIDATION",
            "independent_test_set": False,
            "n_validation": 492,
            "validation_accuracy": row["validation_accuracy"],
            "validation_macro_precision": row["macro_precision"],
            "validation_macro_recall": row["macro_recall"],
            "validation_macro_f1": row["macro_f1"],
            "selected_phase": row["selected_phase"],
            "selected_epoch_in_phase": row["selected_epoch_in_phase"],
            "selected_global_epoch": row["selected_global_epoch"],
            "selected_train_loss": row["selected_train_loss"],
            "selected_val_loss": row["selected_val_loss"],
            "class_weight_enabled": False,
            "status": row["status"],
            "checkpoint": {
                "path": row["checkpoint"],
                "sha256": row["checkpoint_sha256"],
            },
            "val_prediction_rows": 492,
            "record_role": "current_frozen_split_validation",
        })
    return {
        "recorded_on": "2026-11-25",
        "role": "Current EXP-001–EXP-004 validation results on the frozen 2016/492 split. The experiments array above remains the historical 501-image registry and was not replaced.",
        "held_out_600_opened": False,
        "statistical_tests_run": False,
        "final_model_selected": False,
        "runs": records,
    }


def append_registry(payload):
    path = ROOT / "results/retraining_2026/audit/experiment_registry/registry.json"
    original = path.read_text(encoding="utf-8")
    before = json.loads(original)
    if "frozen_split_exp001_004_2026_11_25" in before:
        existing = before["frozen_split_exp001_004_2026_11_25"]["runs"]
        if existing != payload["runs"]:
            raise RuntimeError("Existing registry records do not match the artifacts")
        return path
    stripped = original.rstrip()
    if not stripped.endswith("}"):
        raise RuntimeError("Registry file does not end with an object")
    body = json.dumps(payload, indent=2)
    updated = stripped[:-1].rstrip() + ",\n  \"frozen_split_exp001_004_2026_11_25\": " + body + "\n}\n"
    path.write_text(updated, encoding="utf-8")
    after = json.loads(path.read_text(encoding="utf-8"))
    if before["experiments"] != after["experiments"]:
        path.write_text(original, encoding="utf-8")
        raise RuntimeError("Historical registry experiments changed; original restored")
    identities = [(item["experiment_id"], item["seed"], item["checkpoint"]["sha256"]) for item in after["frozen_split_exp001_004_2026_11_25"]["runs"]]
    if len(identities) != 12 or len(set(identities)) != 12:
        raise RuntimeError("Registry records are not 12 unique runs")
    return path


def main():
    runs = collect()
    grouped = summaries(runs)
    interrupted_path = ROOT / "experiments/EXP-002/runs/seed_42_freeze_2026_11_21_interrupted_shutdown_2026_11_25"
    interrupted_history = load(interrupted_path / "history.json")
    interrupted = {
        "path": "experiments/EXP-002/runs/seed_42_freeze_2026_11_21_interrupted_shutdown_2026_11_25",
        "status": load(interrupted_path / "status.json")["state"],
        "epochs": len(interrupted_history["epochs"]),
        "sha256": sha256(interrupted_path / "best.keras"),
        "completed_sha256": next(row["checkpoint_sha256"] for row in runs if row["experiment"] == "EXP-002" and row["seed"] == 42),
        "has_evaluation": (interrupted_path / "evaluation.json").exists(),
        "has_predictions": (interrupted_path / "val_predictions.csv").exists(),
    }
    if interrupted["has_evaluation"] or interrupted["has_predictions"] or interrupted["sha256"] == interrupted["completed_sha256"]:
        raise RuntimeError("Interrupted-run exclusion check failed")
    serializable = []
    for row in runs:
        item = dict(row)
        item.pop("history")
        serializable.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps({"runs": serializable, "summaries": grouped, "interrupted": interrupted}, indent=2) + "\n", encoding="utf-8")
    plot_curves(runs)
    write_tables(runs, grouped)
    write_hyperparameters(runs)
    write_table19(grouped)
    write_report(runs, grouped, interrupted)
    append_registry(registry_payload(runs))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
