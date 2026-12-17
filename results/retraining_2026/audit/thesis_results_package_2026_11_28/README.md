# Thesis results package — 28 November 2026

**Mode:** documentation only. Training, fine-tuning, held-out scoring, model selection, experimental redesign, and Word thesis editing are **not** authorized.

## Protocol decision

- **Current state:** locked 21-configuration Real World Dataset evaluation is complete. Scoring and training grants are closed. This package compiles accepted artifacts into tables, figures, analyses, and a committee-comment matrix for later thesis writing.
- **Relevant requirements:** report every locked configuration, including worse-than-baseline rows; keep EXP-011 as the predefined final trained model; do not restore the 78-image set; distinguish 492-image validation from EXP-012 505-image historical validation; preserve independence and Comment 19/28 disclosures.
- **Risk assessment:** low for this documentation step. Highest remaining *reporting* risk is treating 492-image validation as an independent test, treating Holm rejection as confirmatory, or filling historical v1 cells.
- **Evidence:** freeze evaluation files; official 492 evaluation JSON; `experiments/final_evaluation_real_world_600_2026_11_27/`; committee register; Comment 10 appendix.
- **Decision:** **GO** for this results package. **NO-GO** for Word editing until a separate grant. **NO-GO** for retraining, rescoring, or replacing EXP-011.
- **Next action:** stop after this package. Await approval before thesis document editing.
- **Retraining impact:** none.

## What this package is

A versioned, cite-from-files compilation of completed experiments EXP-001–012 for the thesis. Exact values come from saved evaluation files, not from rounded chat summaries.

## Contents

| File | Purpose |
| --- | --- |
| `01_consolidated_exp001_012.md` | Full experiment table, composition, durations, limitations |
| `02_proposed_table19.md` | Proposed Word Table 19 replacement (not written into the .docx) |
| `03_scientific_analysis.md` | Evidence-based comparisons from prediction tables and confusion matrices |
| `04_committee_comment_closure_matrix.md` | All 35 original comments |
| `05_limitations_and_remaining_thesis_tasks.md` | Preserved limitations and remaining Word work |
| `appendix_comment10_tables.md` | Copy of the approved class-mapping appendix |
| `tables/` | Exact CSVs |
| `figures/` | Publication PNG/PDF figures |
| `build_figures.py` | Regenerator (reads artifacts only) |
| `plot_fig23_accuracy_val_vs_rwd_horizontal.py` | Additive fig23 horizontal accuracy chart for Section 5.11 / Table 19 (does not overwrite fig01–fig22) |

Interactive companion: open the canvas beside chat after it is created in this session.

## Locked policy (unchanged)

- Official trained final model: **EXP-011**, SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`
- EXP-011-tta is a locked inference variant, not a replacement
- Historical 78-image results are retired from final tables
- EXP-012 (`EXP-012-FROZEN-492-2026-12-03`, formally accepted 11 December 2026) is an independent frozen-backbone sensitivity study on the frozen 2,016/492 split (not scored on the Real World Dataset; does not alter EXP-001–011 or EXP-011 selection); the historical 2,022/505 study is superseded for official reporting and retained for audit traceability
- 45,851 pending detector pairs remain; Wilson/McNemar are not confirmatory claims
