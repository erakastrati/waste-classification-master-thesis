# Table 19 readiness

Corrected validation cells use saved evaluation files on the 501-image manifest.
The 600-image column is incomplete for every row.
Historical 78-image results are excluded from the final thesis.
Historical 600-image percentages in `docs/notes.md` are not corrected results and are not copied here.

| Experiment | Corrected validation evidence | Real-world 600-image cell | Missing |
|---|---|---|---|
| EXP-001 | 3 seed evaluations present | incomplete; the 600-image set was not opened | 600-image evaluation; thesis text |
| EXP-002 | 3 seed evaluations present | incomplete; the 600-image set was not opened | 600-image evaluation; thesis text |
| EXP-003 | 3 seed evaluations present | incomplete; the 600-image set was not opened | 600-image evaluation; thesis text |
| EXP-004 | 3 seed evaluations present | incomplete; the 600-image set was not opened | 600-image evaluation; thesis text |
| EXP-005 | three corrected seed-42 arms have evaluation files: control, unweighted, weighted | incomplete; the 600-image set was not opened | one historical table row cannot represent the three arms; 600-image evaluation |
| EXP-006 | two corrected 501-image paired studies; Comment 24 remains open | incomplete; the 600-image set was not opened | 600-image rembg evaluation required by Comment 24 |
| EXP-007 | seed 42 validation accuracy 0.9021956087824351 | incomplete; the 600-image set was not opened | 600-image evaluation |
| EXP-008 | seed 42 validation accuracy 0.8942115768463074; macro-F1 0.886694295235793 | incomplete; the 600-image set was not opened | 600-image evaluation; this validation cell is not real-world generalization |
| EXP-009 | seed 42 five-view TTA validation accuracy 0.8842315369261478; macro-F1 0.8701468585419395; paired with EXP-008, exact McNemar p 0.332305908203125 | incomplete; the 600-image set was not opened | 600-image evaluation; this validation cell is not real-world generalization |
| EXP-010 | seed 42 equal-weight original-view ensemble accuracy 0.8982035928143712; macro-F1 0.8881855335215948; paired with EXP-008, exact McNemar p 0.6875 | incomplete; the 600-image set was not opened | 600-image evaluation; this validation cell is not real-world generalization |
| EXP-011 | not started | incomplete; the 600-image set was not opened | leakage audit of the training list, training, 600-image evaluation |
| EXP-012 | six completed configuration runs record a 505-image historical validation total; no 501-image evaluation or per-image predictions | incomplete; the 600-image set was not opened | corrected 501-image rerun if required; this row remains a six-configuration study, not one model |

Comment 10 remains open. Comment 24 remains open.

## Frozen 492-image section, 25 November 2026

The table above remains the readiness record for the historical 501-image validation files. Its EXP-001–EXP-004 rows are those 501-image runs. They are not the current frozen-split results.

The current EXP-001–EXP-004 validation cells are proposed separately in `results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/proposed_table19_exp001_004.md`. Each cell is a three-seed mean and sample standard deviation on 492 validation images. The 600-image column in that proposal is “Not evaluated.” The proposal does not replace this file’s 501-image rows, and it was not written into the thesis.

The machine-readable copies of the 12 current runs are the `frozen_split_exp001_004_2026_11_25` key in `registry.json`. The `experiments` array was left in place.

## Official EXP-011 close-out, 27 November 2026

Clean EXP-011 training is complete. Checkpoint SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. 492-image validation accuracy 0.8943089430894309; macro-F1 0.8895657138223894. The 600-image column remains **Not evaluated**. This section does not edit the Word Table 19 file.

The contaminated 16,578-image checkpoint `655af589…` remains invalid historical evidence.

## Official EXP-012 acceptance (frozen 492 split), 11 December 2026

`EXP-012-FROZEN-492-2026-12-03` is formally accepted as the official hyperparameter sensitivity study on the frozen 2,016/492 TrashNet split (`results/retraining_2026/audit/official_acceptance_exp012_frozen_492_2026_12_11/acceptance.json`). Six frozen-backbone EfficientNetB0 configurations (seed 42, 164,742 trainable head parameters, no augmentation, no class weights, 15 epochs) were completed:

- **Reference configuration:** `lr1e-3_bs32` (LR = 0.001, batch size = 32), validation accuracy **88.62%** (436/492, macro-F1 = 88.13%).
- **Highest observed validation accuracy:** `lr1e-3_bs64` (LR = 0.001, batch size = 64), validation accuracy **89.43%** (440/492, macro-F1 = 88.30%).
- **Real World Dataset (n = 600):** Not evaluated (independent sensitivity study).

The historical 2,022/505 EXP-012 study (`results/exp012_comment15/`, max 457/505 = 90.50%) is retained for audit traceability and superseded for official thesis reporting. EXP-012 does not alter EXP-001–EXP-011 or the official final trained model (`EXP-011`). This update does not edit the Word thesis file.
