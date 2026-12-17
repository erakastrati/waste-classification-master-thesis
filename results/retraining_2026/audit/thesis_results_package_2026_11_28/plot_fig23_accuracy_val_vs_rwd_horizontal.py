#!/usr/bin/env python3
"""Generate fig23: horizontal grouped accuracy chart (Section 5.11 / Table 19).

Reads accepted evaluation artifacts only. Does not train, score, or overwrite
fig01–fig22. Numerical values are verified against Table 19 full-precision cells.

Usage (from any cwd):
  python plot_fig23_accuracy_val_vs_rwd_horizontal.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[3]
FIG = PKG / "figures"

VAL_COLOR = "#2c5f8a"
RWD_COLOR = "#b85c38"
INFER_FACE = "#f4f4f4"

# A4 text-block friendly: ~170 mm wide when printed at full column width.
FIGSIZE_IN = (6.8, 8.9)
DPI = 300


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct2(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.2f}"


def main() -> None:
    rwd_rows = load_json(
        ROOT / "experiments/final_evaluation_real_world_600_2026_11_27/results_table.json"
    )
    rwd_by_id = {row["config_id"]: row for row in rwd_rows}
    aggregates = load_json(
        ROOT
        / "experiments/final_evaluation_real_world_600_2026_11_27/multi_seed_aggregates.json"
    )
    val_lookup = load_json(PKG / "compiled_val_lookup.json")["val_lookup"]

    val_means_001_004 = {}
    for exp in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
        vals = [
            val_lookup[f"{exp}-seed{seed}"]["accuracy"] for seed in (42, 123, 456)
        ]
        val_means_001_004[exp] = float(statistics.fmean(vals))

    expected = [
        ("EXP-001", 0.5467479674796748, 0.2072222222222222),
        ("EXP-002", 0.8658536585365854, 0.6294444444444444),
        ("EXP-003", 0.9058265582655826, 0.6644444444444444),
        ("EXP-004", 0.9071815718157182, 0.6544444444444445),
        ("EXP-005", 0.9024390243902439, 0.67),
        ("EXP-006 (inf.)", 0.7378048780487805, 0.6666666666666666),
        ("EXP-007", 0.9044715447154471, 0.68),
        ("EXP-008", 0.8922764227642277, 0.7016666666666667),
        ("EXP-009 (inf.)", 0.8841463414634146, 0.7183333333333334),
        ("EXP-010 no TTA (inf.)", 0.8983739837398373, 0.6816666666666666),
        ("EXP-010 TTA (inf.)", 0.8902439024390244, 0.7),
        ("EXP-011", 0.8943089430894309, 0.7316666666666667),
        ("EXP-011 TTA (inf.)", None, 0.7483333333333333),
    ]

    plotted = []
    for exp in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
        plotted.append(
            {
                "label": exp,
                "val": val_means_001_004[exp],
                "rwd": aggregates[exp]["metrics"]["accuracy"]["mean"],
                "inference": False,
            }
        )

    single = [
        ("EXP-005", "EXP-005", "EXP-005", False),
        ("EXP-006 (inf.)", "EXP-006-rembg", "EXP-006-rembg", True),
        ("EXP-007", "EXP-007", "EXP-007", False),
        ("EXP-008", "EXP-008", "EXP-008", False),
        ("EXP-009 (inf.)", "EXP-009", "EXP-009", True),
        (
            "EXP-010 no TTA (inf.)",
            "EXP-010-ensemble_original",
            "EXP-010-ensemble_original",
            True,
        ),
        (
            "EXP-010 TTA (inf.)",
            "EXP-010-ensemble_tta",
            "EXP-010-ensemble_tta",
            True,
        ),
        ("EXP-011", "EXP-011", "EXP-011", False),
    ]
    for label, val_key, rwd_key, inference in single:
        plotted.append(
            {
                "label": label,
                "val": val_lookup[val_key]["accuracy"],
                "rwd": rwd_by_id[rwd_key]["accuracy"],
                "inference": inference,
            }
        )

    plotted.append(
        {
            "label": "EXP-011 TTA (inf.)",
            "val": None,
            "rwd": rwd_by_id["EXP-011-tta"]["accuracy"],
            "inference": True,
        }
    )

    mismatches = []
    for row, exp_row in zip(plotted, expected):
        if row["label"] != exp_row[0]:
            mismatches.append(f"label order: {row['label']} vs {exp_row[0]}")
        if (row["val"] is None) != (exp_row[1] is None):
            mismatches.append(f"{row['label']} val presence mismatch")
        elif row["val"] is not None and abs(row["val"] - exp_row[1]) > 1e-12:
            mismatches.append(f"{row['label']} val: {row['val']} vs {exp_row[1]}")
        if abs(row["rwd"] - exp_row[2]) > 1e-12:
            mismatches.append(f"{row['label']} rwd: {row['rwd']} vs {exp_row[2]}")
    if mismatches:
        raise SystemExit("Verification failed:\n" + "\n".join(mismatches))

    n = len(plotted)
    y = np.arange(n)[::-1]
    height = 0.36

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=FIGSIZE_IN)
    # Leave a clear band above the axes for title + legend (outside the plot).
    ax = fig.add_axes([0.20, 0.09, 0.76, 0.78])
    for i, row in enumerate(plotted):
        yi = y[i]
        if row["inference"]:
            ax.axhspan(yi - 0.48, yi + 0.48, color=INFER_FACE, zorder=0)

        val = row["val"]
        rwd = row["rwd"]
        if val is not None:
            ax.barh(
                yi + height / 2,
                100.0 * val,
                height=height,
                color=VAL_COLOR,
                edgecolor="none",
                zorder=2,
            )
            ax.text(
                100.0 * val + 1.0,
                yi + height / 2,
                f"{100.0 * val:.2f}%",
                va="center",
                ha="left",
                fontsize=7.5,
                color="#1a1a1a",
                clip_on=False,
                zorder=3,
            )
        ax.barh(
            yi - height / 2,
            100.0 * rwd,
            height=height,
            color=RWD_COLOR,
            edgecolor="none",
            zorder=2,
        )
        ax.text(
            100.0 * rwd + 1.0,
            yi - height / 2,
            f"{100.0 * rwd:.2f}%",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#1a1a1a",
            clip_on=False,
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([row["label"] for row in plotted], fontsize=8.5)
    ax.set_xlabel("Accuracy (%)", fontsize=9.5)
    # Extra headroom so end labels (up to ~90.72%) remain fully visible;
    # tick marks stay on the 0–100% academic scale.
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.grid(True, color="#dddddd", linewidth=0.7, zorder=1)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")

    fig.suptitle(
        "Accuracy on TrashNet validation versus Real World Dataset",
        fontsize=11,
        y=0.975,
    )

    legend_handles = [
        Patch(facecolor=VAL_COLOR, edgecolor="none", label="TrashNet validation (492)"),
        Patch(facecolor=RWD_COLOR, edgecolor="none", label="Real World Dataset (600)"),
        Patch(
            facecolor=INFER_FACE,
            edgecolor="#bbbbbb",
            label="Inference-only configuration",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.945),
        ncol=3,
        fontsize=7.5,
        handlelength=1.2,
        columnspacing=1.2,
    )

    fig.text(
        0.02,
        0.012,
        "EXP-001–004: three-seed mean (42, 123, 456). "
        "EXP-005–011: seed 42. "
        "EXP-011 TTA has no TrashNet validation TTA evaluation. "
        "EXP-012 excluded (not evaluated on Real World Dataset). "
        "Sources: compiled_val_lookup.json, multi_seed_aggregates.json, "
        "results_table.json, Table 19 (02_proposed_table19.md).",
        fontsize=6.5,
        color="#6b6b6b",
        wrap=True,
    )

    FIG.mkdir(parents=True, exist_ok=True)
    png = FIG / "fig23_accuracy_val_vs_rwd_horizontal.png"
    pdf = FIG / "fig23_accuracy_val_vs_rwd_horizontal.pdf"
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, dpi=DPI, facecolor="white")
    plt.close(fig)

    print("PNG:", png)
    print("PDF:", pdf)
    print("All values match Table 19 full-precision cells.")
    for row in plotted:
        print(
            f"{row['label']:24s}  Val={pct2(row['val']):>7s}  "
            f"RWD={pct2(row['rwd']):>7s}  "
            f"{'inference' if row['inference'] else 'trained'}"
        )


if __name__ == "__main__":
    main()
