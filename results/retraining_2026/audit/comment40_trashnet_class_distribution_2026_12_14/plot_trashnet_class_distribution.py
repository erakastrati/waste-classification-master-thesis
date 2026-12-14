"""Comment 40: TrashNet class-distribution bar chart after filtering.

Derives class counts only from the accepted frozen train/validation manifests.
Does not open image files, modify manifests, train models, or touch the Real
World Dataset.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(__file__).resolve().parent
MANIFEST_DIR = (
    ROOT
    / "results/retraining_2026/manifests"
    / "trashnet_seed42_2016_492_photolevel_freeze_2026_11_21"
)
TRAIN_MANIFEST = MANIFEST_DIR / "train.txt"
VAL_MANIFEST = MANIFEST_DIR / "val.txt"
OUTPUT_PNG = OUT_DIR / "fig_trashnet_class_distribution.png"

CLASS_ORDER = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_TRAIN = 2016
EXPECTED_VAL = 492
EXPECTED_TOTAL = 2508
BAR_COLOR = "#2c5f8a"


def read_manifest(path: Path) -> list[str]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise RuntimeError(f"Manifest is empty: {path}")
    return lines


def class_from_path(relative_path: str) -> str:
    parts = Path(relative_path).parts
    if len(parts) < 2:
        raise RuntimeError(f"Unexpected manifest path: {relative_path}")
    class_name = parts[-2]
    if class_name not in CLASS_ORDER:
        raise RuntimeError(f"Unknown class '{class_name}' in {relative_path}")
    return class_name


def count_classes(paths: list[str]) -> dict[str, int]:
    counts = Counter(class_from_path(path) for path in paths)
    return {name: int(counts.get(name, 0)) for name in CLASS_ORDER}


def main() -> None:
    train_paths = read_manifest(TRAIN_MANIFEST)
    val_paths = read_manifest(VAL_MANIFEST)

    if len(train_paths) != EXPECTED_TRAIN:
        raise RuntimeError(
            f"Training count {len(train_paths)} != {EXPECTED_TRAIN}"
        )
    if len(val_paths) != EXPECTED_VAL:
        raise RuntimeError(
            f"Validation count {len(val_paths)} != {EXPECTED_VAL}"
        )

    total_paths = train_paths + val_paths
    if len(total_paths) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Total count {len(total_paths)} != {EXPECTED_TOTAL}"
        )

    train_set = set(train_paths)
    val_set = set(val_paths)
    if train_set & val_set:
        raise RuntimeError("Train/validation path overlap detected")

    class_counts = count_classes(total_paths)
    if sum(class_counts.values()) != EXPECTED_TOTAL:
        raise RuntimeError("Per-class sum does not equal 2,508")

    labels = list(CLASS_ORDER)
    values = [class_counts[name] for name in CLASS_ORDER]

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x_positions = range(len(labels))
    bars = ax.bar(x_positions, values, color=BAR_COLOR, width=0.72, zorder=3)

    ax.set_xticks(list(x_positions), labels)
    ax.set_xlabel("Klasa")
    ax.set_ylabel("Numri i imazheve")
    ax.set_ylim(0, max(values) * 1.18)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)

    for bar, count in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.02,
            str(count),
            ha="center",
            va="bottom",
            fontsize=10,
            color="#111111",
        )

    fig.savefig(OUTPUT_PNG, dpi=300)
    plt.close(fig)

    print("Verified frozen TrashNet class distribution (train + val):")
    for name in CLASS_ORDER:
        print(f"  {name}: {class_counts[name]}")
    print(f"  train: {len(train_paths)}")
    print(f"  validation: {len(val_paths)}")
    print(f"  total: {len(total_paths)}")
    print(f"Wrote: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
