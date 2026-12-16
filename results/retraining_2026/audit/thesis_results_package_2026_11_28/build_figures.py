"""Publication figures from accepted artifacts. No photographs. No training."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PKG = Path(__file__).resolve().parent
FIG = PKG / "figures"
TAB = PKG / "tables"
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
VAL_COLOR = "#2c5f8a"
RWD_COLOR = "#b85c38"
MUTED = "#6b6b6b"


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    png = FIG / f"{name}.png"
    pdf = FIG / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return png


def write_csv(name, rows, fieldnames):
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def confusion_figure(matrix, title, name, caption):
    matrix = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(6), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(6), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    ax.grid(False)
    for i in range(6):
        for j in range(6):
            value = int(matrix[i, j])
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value > matrix.max() * 0.55 else "#111111",
                fontsize=8,
            )
    fig.text(0.01, -0.02, caption, fontsize=7, color=MUTED, wrap=True)
    return savefig(fig, name)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    rwd = load_json(
        "experiments/final_evaluation_real_world_600_2026_11_27/results_table.json"
    )
    rwd_by_id = {row["config_id"]: row for row in rwd}
    per_class_rwd = load_json(
        "experiments/final_evaluation_real_world_600_2026_11_27/per_class_results.json"
    )
    mcnemar = load_json(
        "experiments/final_evaluation_real_world_600_2026_11_27/mcnemar_holm.json"
    )
    aggregates = load_json(
        "experiments/final_evaluation_real_world_600_2026_11_27/multi_seed_aggregates.json"
    )
    freeze = load_json(
        "results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/metrics.json"
    )
    exp005_w = load_json(
        "experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/evaluation.json"
    )
    exp005_u = load_json(
        "experiments/EXP-005-proposed-2026_11_26/unweighted/seed_42/evaluation.json"
    )
    exp006 = load_json(
        "experiments/EXP-006-proposed-2026_11_26/validation_exp005_weighted_seed42/evaluation.json"
    )
    exp007 = load_json(
        "experiments/EXP-007-proposed-2026_11_26/weighted/seed_42/evaluation.json"
    )
    exp008 = load_json(
        "experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/evaluation.json"
    )
    exp009 = load_json(
        "experiments/EXP-009-proposed-2026_11_27/validation_exp008_seed42/evaluation.json"
    )
    exp010 = load_json(
        "experiments/EXP-010-proposed-2026_11_27/validation_ensemble_seed42/evaluation.json"
    )
    exp011 = load_json(
        "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/evaluation.json"
    )
    exp011_rwd = load_json(
        "experiments/final_evaluation_real_world_600_2026_11_27/EXP-011/EXP-011_evaluation.json"
    )
    hist008 = load_json(
        "experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/history.json"
    )
    hist011 = load_json(
        "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/history.json"
    )
    mcnemar_492 = load_json(
        "results/retraining_2026/audit/exp001_004_mcnemar_2026_11_25/mcnemar_results.json"
    )

    freeze_val = {}
    freeze_duration = {}
    for run in freeze["runs"]:
        freeze_val[(run["experiment"], run["seed"])] = {
            "accuracy": run["validation_accuracy"],
            "macro_f1": run["macro_f1"],
            "correct": run["validation_correct"],
        }
        freeze_duration[(run["experiment"], run["seed"])] = run["duration_seconds"]

    official = [
        ("EXP-001-seed42", "EXP-001", 42, "CNN from scratch"),
        ("EXP-001-seed123", "EXP-001", 123, "CNN from scratch"),
        ("EXP-001-seed456", "EXP-001", 456, "CNN from scratch"),
        ("EXP-002-seed42", "EXP-002", 42, "MobileNetV2"),
        ("EXP-002-seed123", "EXP-002", 123, "MobileNetV2"),
        ("EXP-002-seed456", "EXP-002", 456, "MobileNetV2"),
        ("EXP-003-seed42", "EXP-003", 42, "EfficientNetB0"),
        ("EXP-003-seed123", "EXP-003", 123, "EfficientNetB0"),
        ("EXP-003-seed456", "EXP-003", 456, "EfficientNetB0"),
        ("EXP-004-seed42", "EXP-004", 42, "EfficientNetB0 + aug"),
        ("EXP-004-seed123", "EXP-004", 123, "EfficientNetB0 + aug"),
        ("EXP-004-seed456", "EXP-004", 456, "EfficientNetB0 + aug"),
        ("EXP-005", "EXP-005", 42, "TACO fine-tune, weighted"),
        ("EXP-006-rembg", "EXP-006", 42, "EXP-005 + rembg"),
        ("EXP-007", "EXP-007", 42, "RealWaste fine-tune"),
        ("EXP-008", "EXP-008", 42, "Household fine-tune"),
        ("EXP-009", "EXP-009", 42, "EXP-008 + TTA"),
        ("EXP-010-ensemble_original", "EXP-010", 42, "Ensemble original"),
        ("EXP-010-ensemble_tta", "EXP-010", 42, "Ensemble TTA"),
        ("EXP-011", "EXP-011", 42, "Garbage v2 fine-tune"),
        ("EXP-011-tta", "EXP-011", 42, "EXP-011 + TTA"),
    ]

    val_lookup = {
        "EXP-001-seed42": freeze_val[("EXP-001", 42)],
        "EXP-001-seed123": freeze_val[("EXP-001", 123)],
        "EXP-001-seed456": freeze_val[("EXP-001", 456)],
        "EXP-002-seed42": freeze_val[("EXP-002", 42)],
        "EXP-002-seed123": freeze_val[("EXP-002", 123)],
        "EXP-002-seed456": freeze_val[("EXP-002", 456)],
        "EXP-003-seed42": freeze_val[("EXP-003", 42)],
        "EXP-003-seed123": freeze_val[("EXP-003", 123)],
        "EXP-003-seed456": freeze_val[("EXP-003", 456)],
        "EXP-004-seed42": freeze_val[("EXP-004", 42)],
        "EXP-004-seed123": freeze_val[("EXP-004", 123)],
        "EXP-004-seed456": freeze_val[("EXP-004", 456)],
        "EXP-005": {"accuracy": exp005_w["accuracy"], "macro_f1": exp005_w["macro_f1"]},
        "EXP-006-rembg": {
            "accuracy": exp006["rembg"]["accuracy"],
            "macro_f1": exp006["rembg"]["macro_f1"],
        },
        "EXP-007": {"accuracy": exp007["accuracy"], "macro_f1": exp007["macro_f1"]},
        "EXP-008": {"accuracy": exp008["accuracy"], "macro_f1": exp008["macro_f1"]},
        "EXP-009": {"accuracy": exp009["accuracy"], "macro_f1": exp009["macro_f1"]},
        "EXP-010-ensemble_original": {
            "accuracy": exp010["results"]["ensemble_original"]["primary_492"]["accuracy"],
            "macro_f1": exp010["results"]["ensemble_original"]["primary_492"]["macro_f1"],
        },
        "EXP-010-ensemble_tta": {
            "accuracy": exp010["results"]["ensemble_tta"]["primary_492"]["accuracy"],
            "macro_f1": exp010["results"]["ensemble_tta"]["primary_492"]["macro_f1"],
        },
        "EXP-011": {"accuracy": exp011["accuracy"], "macro_f1": exp011["macro_f1"]},
        "EXP-011-tta": {"accuracy": None, "macro_f1": None},
    }

    comparison_rows = []
    for config_id, experiment, seed, label in official:
        val = val_lookup[config_id]
        held = rwd_by_id[config_id]
        comparison_rows.append(
            {
                "config_id": config_id,
                "experiment": experiment,
                "seed": seed,
                "label": label,
                "val_n": "" if val["accuracy"] is None else 492,
                "val_split": ""
                if val["accuracy"] is None
                else "frozen_492_TrashNet",
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "rwd_n": 600,
                "rwd_accuracy": held["accuracy"],
                "rwd_macro_f1": held["macro_f1"],
                "rwd_correct": held["correct"],
                "rwd_wilson_lower": held["accuracy_wilson_lower"],
                "rwd_wilson_upper": held["accuracy_wilson_upper"],
                "gap_accuracy": None
                if val["accuracy"] is None
                else val["accuracy"] - held["accuracy"],
            }
        )
    write_csv(
        "val_vs_real_world_exact.csv",
        comparison_rows,
        list(comparison_rows[0].keys()),
    )

    # Representative seed-42 / official-chain comparison (no EXP-011-tta val)
    chart_ids = [
        "EXP-001-seed42",
        "EXP-002-seed42",
        "EXP-003-seed42",
        "EXP-004-seed42",
        "EXP-005",
        "EXP-006-rembg",
        "EXP-007",
        "EXP-008",
        "EXP-009",
        "EXP-010-ensemble_original",
        "EXP-010-ensemble_tta",
        "EXP-011",
        "EXP-011-tta",
    ]
    short = {
        "EXP-001-seed42": "001",
        "EXP-002-seed42": "002",
        "EXP-003-seed42": "003",
        "EXP-004-seed42": "004",
        "EXP-005": "005",
        "EXP-006-rembg": "006",
        "EXP-007": "007",
        "EXP-008": "008",
        "EXP-009": "009",
        "EXP-010-ensemble_original": "010-o",
        "EXP-010-ensemble_tta": "010-t",
        "EXP-011": "011",
        "EXP-011-tta": "011-t",
    }

    def series(metric_val, metric_rwd):
        val_vals = []
        rwd_vals = []
        labels = []
        for cid in chart_ids:
            row = next(item for item in comparison_rows if item["config_id"] == cid)
            labels.append(short[cid])
            val_vals.append(
                np.nan if row[metric_val] is None else 100 * row[metric_val]
            )
            rwd_vals.append(100 * row[metric_rwd])
        return labels, val_vals, rwd_vals

    labels, val_acc, rwd_acc = series("val_accuracy", "rwd_accuracy")
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(x - width / 2, val_acc, width, label="Frozen 492-image validation", color=VAL_COLOR)
    ax.bar(x + width / 2, rwd_acc, width, label="Real World Dataset (600)", color=RWD_COLOR)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Locked configuration (seed 42 / official chain; 011-t has no 492 TTA cell)")
    ax.set_title("Accuracy on frozen TrashNet validation versus Real World Dataset")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.06,
        "Source: freeze evaluation.json / official 492 evaluation files and "
        "experiments/final_evaluation_real_world_600_2026_11_27. "
        "EXP-011-tta has no 492-image TTA evaluation file.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig01_accuracy_val_vs_rwd")

    labels, val_f1, rwd_f1 = series("val_macro_f1", "rwd_macro_f1")
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(x - width / 2, val_f1, width, label="Frozen 492-image validation", color=VAL_COLOR)
    ax.bar(x + width / 2, rwd_f1, width, label="Real World Dataset (600)", color=RWD_COLOR)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Macro F1 (%)")
    ax.set_xlabel("Locked configuration (seed 42 / official chain)")
    ax.set_title("Macro F1 on frozen TrashNet validation versus Real World Dataset")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.06,
        "Macro F1 is the unweighted mean of six class F1 scores. "
        "492-image values are not independent test scores.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig02_macro_f1_val_vs_rwd")

    gap_ids = [cid for cid in chart_ids if val_lookup[cid]["accuracy"] is not None]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    gaps = [
        100
        * (
            next(item for item in comparison_rows if item["config_id"] == cid)[
                "gap_accuracy"
            ]
        )
        for cid in gap_ids
    ]
    ax.bar([short[cid] for cid in gap_ids], gaps, color=VAL_COLOR)
    ax.set_ylabel("Validation accuracy minus Real World Dataset accuracy (pp)")
    ax.set_xlabel("Configuration")
    ax.set_title("Observed 492-to-600 generalization gap (percentage points)")
    ax.axhline(0, color="#333333", linewidth=0.8)
    fig.text(
        0.01,
        -0.05,
        "Positive values mean the frozen validation score is higher than the "
        "Real World Dataset score. This is an observed gap, not a causal estimate.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig03_generalization_gap")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=False)
    for ax, metric, ylabel, title in (
        (
            axes[0],
            "accuracy",
            "Accuracy",
            "Three-seed accuracy",
        ),
        (
            axes[1],
            "macro_f1",
            "Macro F1",
            "Three-seed macro F1",
        ),
    ):
        experiments = ["EXP-001", "EXP-002", "EXP-003", "EXP-004"]
        val_mean = []
        val_sd = []
        rwd_mean = []
        rwd_sd = []
        freeze_means = {
            "EXP-001": (0.5467479674796748, 0.003520428470668453, 0.46625904635847554, 0.002661934658214914),
            "EXP-002": (0.8658536585365854, 0.002032520325203291, 0.8568578112077111, 0.0035543330680796524),
            "EXP-003": (0.9058265582655826, 0.006209452161186784, 0.9012925717035655, 0.00592008415812544),
            "EXP-004": (0.9071815718157182, 0.0011734761568895056, 0.9007623451732938, 0.0029582516701080574),
        }
        for experiment in experiments:
            if metric == "accuracy":
                val_mean.append(100 * freeze_means[experiment][0])
                val_sd.append(100 * freeze_means[experiment][1])
                rwd_mean.append(100 * aggregates[experiment]["metrics"]["accuracy"]["mean"])
                rwd_sd.append(100 * aggregates[experiment]["metrics"]["accuracy"]["sample_sd"])
            else:
                val_mean.append(100 * freeze_means[experiment][2])
                val_sd.append(100 * freeze_means[experiment][3])
                rwd_mean.append(100 * aggregates[experiment]["metrics"]["macro_f1"]["mean"])
                rwd_sd.append(100 * aggregates[experiment]["metrics"]["macro_f1"]["sample_sd"])
        xpos = np.arange(4)
        ax.errorbar(
            xpos - 0.08,
            val_mean,
            yerr=val_sd,
            fmt="o",
            color=VAL_COLOR,
            label="492-val mean ± sample SD",
            capsize=3,
        )
        ax.errorbar(
            xpos + 0.08,
            rwd_mean,
            yerr=rwd_sd,
            fmt="s",
            color=RWD_COLOR,
            label="RWD mean ± sample SD",
            capsize=3,
        )
        ax.set_xticks(xpos, ["001", "002", "003", "004"])
        ax.set_ylabel(ylabel + " (%)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Multi-seed variability on the same three seeds (42, 123, 456)")
    fig.text(
        0.01,
        -0.04,
        "Sample SD uses divisor n−1. Validation SD is on 492 images; Real World Dataset SD is on 600 images.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig04_multiseed_variability")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(6)
    val_f1 = [100 * exp011["per_class"][name]["f1"] for name in CLASS_NAMES]
    rwd_f1 = [100 * per_class_rwd["EXP-011"][name]["f1"] for name in CLASS_NAMES]
    ax.bar(x - 0.2, val_f1, 0.4, label="EXP-011 492-val", color=VAL_COLOR)
    ax.bar(x + 0.2, rwd_f1, 0.4, label="EXP-011 Real World Dataset", color=RWD_COLOR)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("F1 (%)")
    ax.set_title("EXP-011 per-class F1: frozen validation versus Real World Dataset")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.05,
        "Validation supports: 80, 100, 78, 112, 96, 26. Real World Dataset support: 100 per class. "
        "EXP-011 is the predefined final trained model.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig05_exp011_perclass_f1")

    confusion_figure(
        exp011["confusion_matrix"],
        "EXP-011 confusion matrix — frozen 492-image validation",
        "fig06_exp011_confusion_val492",
        "Source: experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/evaluation.json. Not an independent test.",
    )
    confusion_figure(
        exp011_rwd["confusion_matrix"],
        "EXP-011 confusion matrix — Real World Dataset (600)",
        "fig07_exp011_confusion_rwd600",
        "Source: experiments/final_evaluation_real_world_600_2026_11_27/EXP-011/EXP-011_evaluation.json. Support 100 per class.",
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w_f1 = [100 * exp005_w["per_class"][name]["f1"] for name in CLASS_NAMES]
    u_f1 = [100 * exp005_u["per_class"][name]["f1"] for name in CLASS_NAMES]
    x = np.arange(6)
    ax.bar(x - 0.2, u_f1, 0.4, label="Unweighted (ablation)", color=MUTED)
    ax.bar(x + 0.2, w_f1, 0.4, label="Weighted (official parent)", color=VAL_COLOR)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("F1 (%)")
    ax.set_title("EXP-005 class-weight comparison on frozen 492-image validation")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.06,
        "Unweighted 492 accuracy 0.8983739837398373, macro F1 0.8952093242479283. "
        "Weighted 492 accuracy 0.9024390243902439, macro F1 0.8963844906395663. "
        "The unweighted checkpoint was not scored on the Real World Dataset.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig08_exp005_class_weights_val")

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    variants = [
        ("005 orig", exp005_w["accuracy"], rwd_by_id["EXP-005"]["accuracy"]),
        ("006 rembg", exp006["rembg"]["accuracy"], rwd_by_id["EXP-006-rembg"]["accuracy"]),
        ("008 orig", exp008["accuracy"], rwd_by_id["EXP-008"]["accuracy"]),
        ("009 TTA", exp009["accuracy"], rwd_by_id["EXP-009"]["accuracy"]),
        (
            "010 ens",
            exp010["results"]["ensemble_original"]["primary_492"]["accuracy"],
            rwd_by_id["EXP-010-ensemble_original"]["accuracy"],
        ),
        (
            "010 ens+TTA",
            exp010["results"]["ensemble_tta"]["primary_492"]["accuracy"],
            rwd_by_id["EXP-010-ensemble_tta"]["accuracy"],
        ),
        ("011 orig", exp011["accuracy"], rwd_by_id["EXP-011"]["accuracy"]),
        ("011 TTA", np.nan, rwd_by_id["EXP-011-tta"]["accuracy"]),
    ]
    names = [item[0] for item in variants]
    val = [100 * item[1] for item in variants]
    rwdv = [100 * item[2] for item in variants]
    x = np.arange(len(names))
    ax.bar(x - 0.2, val, 0.4, label="492-val", color=VAL_COLOR)
    ax.bar(x + 0.2, rwdv, 0.4, label="Real World Dataset", color=RWD_COLOR)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Locked inference variants: rembg, TTA, ensemble")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.08,
        "EXP-011-tta has no 492 TTA evaluation. TTA and ensemble were locked before 600 scoring and were not selected from held-out rank.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig09_inference_variants")

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labels_m = [
        "003s42 vs 004s42",
        "003s123 vs 004s123",
        "003s456 vs 004s456",
        "008 vs 011",
        "011 vs 011-tta",
    ]
    raw_p = [row["exact_p_float"] for row in mcnemar]
    holm_p = [row["holm_adjusted_p_float"] for row in mcnemar]
    x = np.arange(5)
    ax.bar(x - 0.2, raw_p, 0.4, label="Exact two-sided p", color=VAL_COLOR)
    ax.bar(x + 0.2, holm_p, 0.4, label="Holm-adjusted p", color=RWD_COLOR)
    ax.axhline(0.05, color="#333333", linewidth=0.9, linestyle="--", label="α = 0.05")
    ax.set_xticks(x, labels_m, rotation=18, ha="right")
    ax.set_ylabel("p-value")
    ax.set_title("Predefined Real World Dataset McNemar family (n = 600)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        -0.10,
        "Independence of the 600 observations is not established (45,851 pending pairs). "
        "Holm rejection is not a confirmatory claim.",
        fontsize=7,
        color=MUTED,
    )
    savefig(fig, "fig10_mcnemar_holm_rwd")

    def learning_curve(history, title, name, selected_epoch):
        epochs = np.arange(1, len(history["accuracy"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
        axes[0].plot(epochs, history["accuracy"], color=VAL_COLOR, label="train acc.")
        axes[0].plot(epochs, history["val_accuracy"], color=RWD_COLOR, label="val acc.")
        axes[0].axvline(selected_epoch, color=MUTED, linestyle="--", linewidth=0.9)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Accuracy")
        axes[0].legend(frameon=False)
        axes[1].plot(epochs, history["loss"], color=VAL_COLOR, label="train loss")
        axes[1].plot(epochs, history["val_loss"], color=RWD_COLOR, label="val loss")
        axes[1].axvline(selected_epoch, color=MUTED, linestyle="--", linewidth=0.9)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].set_title("Loss")
        axes[1].legend(frameon=False)
        fig.suptitle(title)
        fig.text(
            0.01,
            -0.06,
            f"Dashed line: first-maximum val_accuracy selected epoch {selected_epoch}. "
            "Validation is the shared 492-image TrashNet split.",
            fontsize=7,
            color=MUTED,
        )
        return savefig(fig, name)

    learning_curve(
        hist008,
        "EXP-008 training curves (seed 42, Household – Frozen-Backbone Classifier Training)",
        "fig11_exp008_learning_curves",
        1,
    )
    learning_curve(
        hist011,
        "EXP-011 training curves (seed 42, Garbage v2 – Frozen-Backbone Classifier Training)",
        "fig12_exp011_learning_curves",
        1,
    )

    src_fig = ROOT / (
        "results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/figures"
    )
    for src_name, dest in (
        ("EXP-001_accuracy.png", "fig13_exp001_val_accuracy_curves.png"),
        ("EXP-001_loss.png", "fig14_exp001_val_loss_curves.png"),
        ("EXP-002_accuracy.png", "fig15_exp002_val_accuracy_curves.png"),
        ("EXP-003_accuracy.png", "fig16_exp003_val_accuracy_curves.png"),
        ("EXP-004_accuracy.png", "fig17_exp004_val_accuracy_curves.png"),
        ("EXP-001_confusion.png", "fig18_exp001_val_confusion.png"),
        ("EXP-002_confusion.png", "fig19_exp002_val_confusion.png"),
        ("EXP-003_confusion.png", "fig20_exp003_val_confusion.png"),
        ("EXP-004_confusion.png", "fig21_exp004_val_confusion.png"),
    ):
        shutil.copy2(src_fig / src_name, FIG / dest)

    shutil.copy2(
        ROOT
        / "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/learning_curves.png",
        FIG / "fig22_exp011_learning_curves_run_artifact.png",
    )

    rwd_perclass_rows = []
    for config_id, _, _, _ in official:
        for name in CLASS_NAMES:
            cell = per_class_rwd[config_id][name]
            rwd_perclass_rows.append(
                {
                    "config_id": config_id,
                    "class_name": name,
                    "precision": cell["precision"],
                    "recall": cell["recall"],
                    "f1": cell["f1"],
                    "support": cell["support"],
                }
            )
    write_csv(
        "rwd_per_class_exact.csv",
        rwd_perclass_rows,
        ["config_id", "class_name", "precision", "recall", "f1", "support"],
    )

    mcnemar_rows = []
    for row in mcnemar:
        mcnemar_rows.append(
            {
                "left": row["left"],
                "right": row["right"],
                "both_correct": row["both_correct"],
                "left_only_correct": row["left_only_correct"],
                "right_only_correct": row["right_only_correct"],
                "both_wrong": row["both_wrong"],
                "discordant": row["discordant"],
                "exact_p_float": row["exact_p_float"],
                "exact_p": row["exact_p"],
                "holm_adjusted_p_float": row["holm_adjusted_p_float"],
                "holm_adjusted_p": row["holm_adjusted_p"],
                "reject_null_alpha_0.05": row["reject_null_alpha_0.05"],
                "confirmatory_claim_authorized": row["confirmatory_claim_authorized"],
            }
        )
    write_csv(
        "mcnemar_holm_rwd_exact.csv",
        mcnemar_rows,
        list(mcnemar_rows[0].keys()),
    )

    duration_rows = []
    for experiment, seed in (
        ("EXP-001", 42),
        ("EXP-001", 123),
        ("EXP-001", 456),
        ("EXP-002", 42),
        ("EXP-002", 123),
        ("EXP-002", 456),
        ("EXP-003", 42),
        ("EXP-003", 123),
        ("EXP-003", 456),
        ("EXP-004", 42),
        ("EXP-004", 123),
        ("EXP-004", 456),
    ):
        duration_rows.append(
            {
                "experiment": experiment,
                "seed": seed,
                "duration_seconds": freeze_duration[(experiment, seed)],
                "source": "exp001_004_frozen_split_results_2026_11_25/metrics.json",
            }
        )
    duration_rows.append(
        {
            "experiment": "EXP-011",
            "seed": 42,
            "duration_seconds": 6223.911,
            "source": "experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/status.json",
        }
    )
    write_csv(
        "training_durations_available.csv",
        duration_rows,
        ["experiment", "seed", "duration_seconds", "source"],
    )

    compiled = {
        "val_lookup": {
            key: value
            for key, value in val_lookup.items()
            if value["accuracy"] is not None
        },
        "exp005_unweighted_val": {
            "accuracy": exp005_u["accuracy"],
            "macro_f1": exp005_u["macro_f1"],
        },
        "exp011_tta_has_492_evaluation": False,
        "mcnemar_492_file": "results/retraining_2026/audit/exp001_004_mcnemar_2026_11_25/mcnemar_results.json",
        "n_mcnemar_492_rows": len(mcnemar_492.get("results", []))
        if isinstance(mcnemar_492, dict)
        else None,
    }
    (PKG / "compiled_val_lookup.json").write_text(
        json.dumps(compiled, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", FIG)
    print("wrote", TAB)


if __name__ == "__main__":
    main()
