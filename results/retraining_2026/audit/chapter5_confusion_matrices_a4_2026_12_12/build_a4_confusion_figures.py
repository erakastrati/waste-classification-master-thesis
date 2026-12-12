"""Draw A4 confusion-matrix figures from accepted frozen-split predictions.

Reads val_predictions.csv and checks it against evaluation.json and the
25 November 2026 audit table. Does not load a model, train, or write into
an existing results directory.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
MANIFEST = (
    ROOT
    / "results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt"
)
AUDIT_CSV = (
    ROOT
    / "results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/tables/confusion_matrices.csv"
)
ORIGINAL_DIR = (
    ROOT
    / "results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/figures"
)
EXPERIMENTS = ("EXP-001", "EXP-002", "EXP-003", "EXP-004")
SEEDS = (42, 123, 456)
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_SUPPORT = (80, 100, 78, 112, 96, 26)
TITLES = {
    "EXP-001": "Baseline CNN",
    "EXP-002": "MobileNetV2",
    "EXP-003": "EfficientNetB0",
    "EXP-004": "EfficientNetB0, training-only augmentation",
}
ORIGINAL_SHA256 = {
    "EXP-001_confusion.png": "f7a76734acf4f42183614a40e9f9d4d975b2c178ad49af3dc6a29422d4d65196",
    "EXP-002_confusion.png": "958ecf40d2a985f0de27c8d8ad1ab0ad8cc6e023010f39d2a50a651ea73e4790",
    "EXP-003_confusion.png": "b718938b71c8d1a469754416f6fef81225b5f8e0dfe5af919be70ff547714309",
    "EXP-004_confusion.png": "97d9e01321c75d4753ff9f5633ea2eb9585ed8d121d1a22e0a9374bf67bc4ff2",
}

# Inches. Width fits an A4 text column of about 16–17 cm at 300 DPI.
FIG_W = 7.55
FIG_H = 7.95
SIDE = 2.12
LEFT = 1.18
GAP = 0.98
BOTTOM = 1.20
ROW_GAP = 1.38


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix_from_predictions(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matrix = [[0] * 6 for _ in range(6)]
    for row in rows:
        true_index = int(row["true_index"])
        predicted_index = int(row["predicted_index"])
        if CLASSES[true_index] != row["true_class"]:
            raise RuntimeError(f"True class mismatch in {path}")
        if CLASSES[predicted_index] != row["predicted_class"]:
            raise RuntimeError(f"Predicted class mismatch in {path}")
        if Path(row["path"]).parent.name != row["true_class"]:
            raise RuntimeError(f"Path class mismatch in {path}")
        matrix[true_index][predicted_index] += 1
    return rows, matrix


def load_audit_csv():
    stored = {}
    with AUDIT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["experiment"], int(row["seed"]))
            stored.setdefault(key, []).append([int(row[name]) for name in CLASSES])
    return stored


def check_originals():
    for name, expected in ORIGINAL_SHA256.items():
        path = ORIGINAL_DIR / name
        found = sha256(path)
        if found != expected:
            raise RuntimeError(f"Accepted figure changed before redraw: {path}")


def collect():
    check_originals()
    val_lines = [line.strip() for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(val_lines) != 492 or len(set(val_lines)) != 492:
        raise RuntimeError("Frozen validation manifest is not 492 unique paths")
    audit = load_audit_csv()
    runs = []
    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            directory = ROOT / "experiments" / experiment / "runs" / f"seed_{seed}_freeze_2026_11_21"
            evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
            rows, matrix = matrix_from_predictions(directory / "val_predictions.csv")
            if [row["path"] for row in rows] != val_lines:
                raise RuntimeError(f"{experiment} seed {seed} predictions are not in manifest order")
            if evaluation.get("class_names") != list(CLASSES):
                raise RuntimeError(f"{experiment} seed {seed} class order differs")
            if evaluation.get("n_validation") != 492:
                raise RuntimeError(f"{experiment} seed {seed} n_validation is not 492")
            if matrix != evaluation["confusion_matrix"]:
                raise RuntimeError(f"{experiment} seed {seed} predictions differ from evaluation.json")
            if matrix != audit[(experiment, seed)]:
                raise RuntimeError(f"{experiment} seed {seed} predictions differ from the audit table")
            supports = tuple(sum(row) for row in matrix)
            if supports != EXPECTED_SUPPORT:
                raise RuntimeError(f"{experiment} seed {seed} row totals {supports}")
            if sum(supports) != 492:
                raise RuntimeError(f"{experiment} seed {seed} does not sum to 492")
            diagonal = sum(matrix[i][i] for i in range(6))
            if abs(diagonal / 492 - float(evaluation["accuracy"])) > 1e-12:
                raise RuntimeError(f"{experiment} seed {seed} accuracy does not match the diagonal")
            runs.append({
                "experiment": experiment,
                "seed": seed,
                "matrix": matrix,
                "supports": supports,
                "diagonal": diagonal,
                "predictions": str(directory / "val_predictions.csv"),
            })
    return runs


def text_color(cmap, norm, value):
    red, green, blue, _ = cmap(norm(value))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if luminance < 0.50 else "#1a1a1a"


def draw_matrix(ax, matrix, seed, cmap, norm, show_actual_title):
    ax.imshow(
        matrix,
        cmap=cmap,
        norm=norm,
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xticks(range(6), CLASSES, rotation=35, ha="right", rotation_mode="anchor", fontsize=10.5)
    ax.set_yticks(range(6), CLASSES, fontsize=10.5)
    ax.set_xlabel("Predicted class", fontsize=12, labelpad=6)
    if show_actual_title:
        ax.set_ylabel("Actual class", fontsize=12, labelpad=6)
    ax.set_title(f"Seed {seed}", fontsize=13, pad=8)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax.grid(which="minor", color="#c5ceda", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_color("#4a5562")
        spine.set_linewidth(0.8)
    for row in range(6):
        for column in range(6):
            value = matrix[row][column]
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=13,
                color=text_color(cmap, norm, value),
            )


def draw_experiment(experiment, runs, vmax):
    top_y = BOTTOM + SIDE + ROW_GAP
    left_x = LEFT
    right_x = LEFT + SIDE + GAP
    pair_center = (left_x + right_x + SIDE) / 2
    bottom_x = pair_center - SIDE / 2
    positions = (
        (left_x, top_y),
        (right_x, top_y),
        (bottom_x, BOTTOM),
    )
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    cmap = plt.get_cmap("Blues").copy()
    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    for (x, y), run in zip(positions, runs):
        ax = fig.add_axes([x / FIG_W, y / FIG_H, SIDE / FIG_W, SIDE / FIG_H])
        draw_matrix(ax, run["matrix"], run["seed"], cmap, norm, show_actual_title=run["seed"] != 123)
    colorbar_x = right_x + SIDE + 0.16
    colorbar_bottom = BOTTOM
    colorbar_height = top_y + SIDE - BOTTOM
    cax = fig.add_axes([colorbar_x / FIG_W, colorbar_bottom / FIG_H, 0.16 / FIG_W, colorbar_height / FIG_H])
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(np.array([0, vmax]))
    colorbar = fig.colorbar(mappable, cax=cax)
    colorbar.set_ticks([0, 15, 30, 45, 60, 75, 90, 105] if vmax == 105 else [0, vmax])
    colorbar.ax.tick_params(labelsize=10)
    colorbar.set_label("Number of images", fontsize=11, labelpad=8)
    fig.text(
        FIG_W / 2 / FIG_W,
        7.78 / FIG_H,
        f"{experiment}  ·  {TITLES[experiment]}",
        ha="center",
        va="top",
        fontsize=14,
    )
    fig.text(
        FIG_W / 2 / FIG_W,
        7.46 / FIG_H,
        "Validation confusion matrices, frozen TrashNet split, 492 images",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#333333",
    )
    fig.text(
        FIG_W / 2 / FIG_W,
        0.08 / FIG_H,
        f"Cell values are image counts. The color scale 0–{vmax:g} is shared by EXP-001, EXP-002, EXP-003, and EXP-004.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    destination = OUT / f"{experiment}_confusion_a4.png"
    if destination.resolve().is_relative_to(ORIGINAL_DIR.resolve()):
        raise RuntimeError("Refusing to write into the accepted figure directory")
    fig.savefig(destination, dpi=300, facecolor="white")
    plt.close(fig)
    return destination


def main():
    runs = collect()
    vmax = max(cell for run in runs for row in run["matrix"] for cell in row)
    if vmax != 105:
        raise RuntimeError(f"Shared scale maximum changed: {vmax}")
    by_experiment = {}
    for run in runs:
        by_experiment.setdefault(run["experiment"], []).append(run)
    written = []
    for experiment in EXPERIMENTS:
        ordered = sorted(by_experiment[experiment], key=lambda item: SEEDS.index(item["seed"]))
        written.append(draw_experiment(experiment, ordered, vmax))
    check_originals()
    record = {
        "description": "A4 redraw of accepted EXP-001–EXP-004 validation confusion matrices. Counts come from the frozen 492-image prediction files.",
        "validation_manifest": str(MANIFEST.relative_to(ROOT)),
        "class_order_rows_actual_columns_predicted": list(CLASSES),
        "shared_color_scale": {"vmin": 0, "vmax": vmax},
        "layout": "seeds 42 and 123 on the first row, seed 456 centered below",
        "dpi": 300,
        "figures": [],
    }
    for run in runs:
        record.setdefault("counts", []).append({
            "experiment": run["experiment"],
            "seed": run["seed"],
            "row_totals": list(run["supports"]),
            "diagonal_sum": run["diagonal"],
            "matrix": run["matrix"],
            "predictions": str(Path(run["predictions"]).relative_to(ROOT)),
        })
    for path in written:
        record["figures"].append({
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    (OUT / "figure_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for run in runs:
        print(
            f"{run['experiment']} seed {run['seed']}: "
            f"rows={list(run['supports'])} diagonal={run['diagonal']}"
        )
    print(f"shared_vmax={vmax}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
