# Official acceptance of EXP-012 (frozen 2,016/492 split)

**Date.** 11 December 2026  
**Study ID.** `EXP-012-FROZEN-492-2026-12-03`  
**Status.** **ACCEPTED_WITH_DISCLOSURES**

The thesis author formally approved `EXP-012-FROZEN-492-2026-12-03` as the official hyperparameter sensitivity study for the master's thesis. Live SHA-256 hashes of all six EXP-012 checkpoints and all 16 accepted EXP-001–EXP-011 checkpoints were verified against saved records before recording this acceptance.

The historical EXP-012 study on the 2,022/505 split (`results/exp012_comment15/`) is **retained unchanged for audit traceability** and is **superseded for official thesis reporting**.

## Protocol decision

- **Current state.** `EXP-012-FROZEN-492-2026-12-03` is accepted as the official EXP-012 hyperparameter sensitivity study on the frozen 2,016/492 TrashNet split (`TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21`). All six configurations use an independently initialized ImageNet EfficientNetB0 with a **frozen backbone** and freshly initialized classification head (164,742 trainable parameters), no augmentation, no class weights, and a 15-epoch budget (seed 42).
- **Relevant requirements.** MSc Thesis Research Integrity Protocol Sections 2–5 and 7; Committee Comments 15 and 25; non-mixing of historical 505-image and accepted 492-image results; preservation of historical audit artifacts.
- **Risk assessment.** Zero risk of leakage, checkpoint contamination, or retraining. EXP-012 is strictly an independent sensitivity study and does not modify EXP-001–EXP-011 or the official final trained model (`EXP-011`, SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`).
- **Evidence.** `results/retraining_2026/exp012_frozen_492_2026_12_03/{preflight_report.json,analysis/REPORT.md,analysis/findings.json,analysis/results_table.csv}`; live SHA-256 verification of 6/6 EXP-012 checkpoints and 16/16 EXP-001–EXP-011 checkpoints.
- **Decision.** **GO** for official acceptance, registry update, and Table 19 documentation update. **NO-GO** for retraining EXP-001–EXP-011, evaluating EXP-012 on the held-out 600-image Real World Dataset, or replacing `EXP-011`.
- **Next action.** Propagate this acceptance into the experiment registry, consolidated experiment documentation, and Table 19.
- **Retraining impact.** None.

## Accepted six-configuration results (frozen 2,016/492 split, seed 42)

| Configuration | Role | Learning rate | Batch size | Best epoch | Epochs run | Stopping reason | Val correct (/492) | Val accuracy | Val macro-F1 | Checkpoint SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `lr1e-3_bs16` | Batch-size arm | 0.001 | 16 | 15 | 15 | `epoch_budget` | 421/492 | 0.855691 (85.57%) | 0.853390 (85.34%) | `47b8acf8…` |
| **`lr1e-3_bs32`** | **Reference configuration** | **0.001** | **32** | **14** | **15** | `epoch_budget` | **436/492** | **0.886179 (88.62%)** | **0.881332 (88.13%)** | `9782fc50…` |
| **`lr1e-3_bs64`** | **Highest observed val accuracy** | **0.001** | **64** | **14** | **15** | `epoch_budget` | **440/492** | **0.894309 (89.43%)** | **0.882958 (88.30%)** | `3bc8cb61…` |
| `lr1e-4_bs32` | Learning-rate arm | 0.0001 | 32 | 15 | 15 | `epoch_budget` | 426/492 | 0.865854 (86.59%) | 0.847641 (84.76%) | `0f2c906b…` |
| `lr1e-5_bs32` | Learning-rate arm | 0.00001 | 32 | 15 | 15 | `epoch_budget` | 342/492 | 0.695122 (69.51%) | 0.623337 (62.33%) | `c48fcf34…` |
| `lr1e-6_bs32` | Learning-rate arm | 0.000001 | 32 | 15 | 15 | `epoch_budget` | 145/492 | 0.294715 (29.47%) | 0.254020 (25.40%) | `3e40f308…` |

## Explicit distinctions and independence boundary

- **Reference configuration:** `lr1e-3_bs32` (LR = 0.001, batch size = 32), validation accuracy = **88.62%** (436/492, macro-F1 = 88.13%).
- **Highest observed validation accuracy:** `lr1e-3_bs64` (LR = 0.001, batch size = 64), validation accuracy = **89.43%** (440/492, macro-F1 = 88.30%). The 4-image accuracy gap (+0.81 pp, macro-F1 +0.16 pp) on a single seed and shared selection/reporting split does not establish universal superiority and does not authorize retraining EXP-001–EXP-011.
- **Independence:** EXP-012 is an independent frozen-backbone hyperparameter sensitivity study. It is not a parent of EXP-005–EXP-011, was not evaluated on the Real World Dataset (n = 600), and does not alter the accepted training configuration, checkpoint lineage, or official selection of `EXP-011`.
- **Superseded historical record:** The historical 2,022/505 study (`results/exp012_comment15/`, max 457/505 = 90.50% at `lr1e-3_bs32`) and the earlier un-reconstructed 86.08% table (`results/hyperparameter_analysis/results.json`) remain preserved on disk for audit traceability only and are superseded for official thesis reporting.
