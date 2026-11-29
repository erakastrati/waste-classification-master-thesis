# Proposed replacement for Word Table 19

**Status:** proposal only. The Word document is not edited.

Dataset name in the held-out column: **Real World Dataset** (600 author-captured photographs). Do not label this column “v1” or “v2”.

The historical 78-image column is **not restored**. Empty 78-image cells are intentional. Comments 19 and 28 remain partially unresolved for that reason.

EXP-011 remains the predefined final trained model even if EXP-011-tta has a higher Real World Dataset accuracy.

Validation cells for EXP-001–011 are the frozen **492-image** TrashNet split. EXP-012 validation cells, if shown at all, must be labeled **historical 505-image** and must not share a numeric column with 492.

## Full-precision Table 19 (cite this)

For EXP-001–004 the displayed validation and Real World Dataset cells are three-seed mean ± sample SD (ddof = 1). Individual seeds are in `01_consolidated_exp001_012.md`. EXP-005–011 are seed 42.

| Exp | Model | Train n | Val n | Val acc | Val macro F1 | Real World Dataset acc | Real World Dataset macro F1 | Seeds | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| EXP-001 | CNN from scratch | 2016 | 492 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 | 0.2072222222222222 ± 0.011097213530798986 | 0.14607753229035705 ± 0.009920598799137008 | 42, 123, 456 | no aug; class_weight null; epoch-10 weights |
| EXP-002 | MobileNetV2 | 2016 | 492 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 | 0.6294444444444444 ± 0.018282758524338187 | 0.6186516332261766 ± 0.014770618097755315 | 42, 123, 456 | ImageNet init |
| EXP-003 | EfficientNetB0, no aug | 2016 | 492 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 | 0.6644444444444444 ± 0.011706281947614146 | 0.6542572160560322 ± 0.011727249703585024 | 42, 123, 456 | ImageNet init |
| EXP-004 | EfficientNetB0 + aug | 2016 | 492 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 | 0.6544444444444445 ± 0.026684022130050732 | 0.645531014932274 ± 0.02890130251822605 | 42, 123, 456 | freeze parent of EXP-005 is seed 42 |
| EXP-005 | EfficientNetB0 + TACO, weighted | 5668 | 492 | 0.9024390243902439 | 0.8963844906395663 | 0.67 | 0.6617535280181365 | 42 | unweighted ablation val acc 0.8983739837398373 is not a 600 row; metadata RECONSTRUCTED |
| EXP-006 | EXP-005 + rembg | — | 492 / 600 | 0.7378048780487805 | 0.7043628131249317 | 0.6666666666666666 | 0.6649480209528665 | 42 | inference only |
| EXP-007 | + RealWaste, weighted | 5603 | 492 | 0.9044715447154471 | 0.9010831675798042 | 0.68 | 0.6737986783789297 | 42 | single seed |
| EXP-008 | + Household, weighted | 11325 | 492 | 0.8922764227642277 | 0.887020353384124 | 0.7016666666666667 | 0.6968178681707204 | 42 | selected epoch 1 |
| EXP-009 | EXP-008 + five-view TTA | — | 492 / 600 | 0.8841463414634146 | 0.86869747761799 | 0.7183333333333334 | 0.7143376909476172 | 42 | name: EXP-008+TTA, not a separately trained model |
| EXP-010 | Ensemble 005+007+008 original | — | 492 / 600 | 0.8983739837398373 | 0.8917701952401734 | 0.6816666666666666 | 0.674623196991853 | 42 | TTA ensemble val 0.8902439024390244 / RWD 0.7 reported in the text, not as a second Table 19 model unless a second row is added |
| EXP-011 | + Garbage v2, weighted | 16538 | 492 | 0.8943089430894309 | 0.8895657138223894 | 0.7316666666666667 | 0.7287977062663943 | 42 | **predefined final trained model**; selected epoch 1 |
| EXP-011-tta | EXP-011 + five-view TTA | — | 600 only | no 492 TTA file | — | 0.7483333333333333 | 0.7467060605366128 | 42 | locked inference variant; **not** the final trained model |
| EXP-012 | EfficientNetB0 LR/batch study | 2022 | **505 historical** | see six-config table; max 457/505 = 0.904950495049505 | not computed as freeze macro F1 | not scored | not scored | config IDs | **not comparable** to 492 cells |

If Table 19 has only one EXP-010 row, use the original-view ensemble. Put the TTA ensemble in the caption or in a methods table.

Optional second EXP-010 row (if the Word table has space):

| EXP-010-tta | Ensemble 005+007+008 TTA | — | 492 / 600 | 0.8902439024390244 | 0.884150763936781 | 0.7 | 0.6952418201668692 | 42 | locked; not selected from 600 |

## Presentation version (percent, two decimals)

Mean ± sample SD for EXP-001–004. Single seed otherwise. Rounding is for Word display only; the full-precision table is authoritative.

| Exp | Val acc (%) | Val macro F1 (%) | Real World Dataset acc (%) | Real World Dataset macro F1 (%) |
| --- | --- | --- | --- | --- |
| EXP-001 | 54.67 ± 0.35 | 46.63 ± 0.27 | 20.72 ± 1.11 | 14.61 ± 0.99 |
| EXP-002 | 86.59 ± 0.20 | 85.69 ± 0.36 | 62.94 ± 1.83 | 61.87 ± 1.48 |
| EXP-003 | 90.58 ± 0.62 | 90.13 ± 0.59 | 66.44 ± 1.17 | 65.43 ± 1.17 |
| EXP-004 | 90.72 ± 0.12 | 90.08 ± 0.30 | 65.44 ± 2.67 | 64.55 ± 2.89 |
| EXP-005 weighted | 90.24 | 89.64 | 67.00 | 66.18 |
| EXP-006 rembg | 73.78 | 70.44 | 66.67 | 66.49 |
| EXP-007 | 90.45 | 90.11 | 68.00 | 67.38 |
| EXP-008 | 89.23 | 88.70 | 70.17 | 69.68 |
| EXP-009 | 88.41 | 86.87 | 71.83 | 71.43 |
| EXP-010 orig. ensemble | 89.84 | 89.18 | 68.17 | 67.46 |
| EXP-011 | 89.43 | 88.96 | 73.17 | 72.88 |
| EXP-011-tta | — | — | 74.83 | 74.67 |
| EXP-012 | historical 505; do not mix | — | not scored | not scored |

## Caption text to keep with the table

Validation is the frozen 492-image TrashNet split used for checkpoint selection (except EXP-001). The Real World Dataset is 600 photographs, 100 per class, scored once under a locked protocol. The historical 78-image set is not in this table. Wilson 95% intervals and McNemar tests assume independence that was not established (45,851 pending pairs). EXP-011 is the predefined final trained model; EXP-011-tta is reported and was not used to replace it. Comments 19 and 28 are not fully satisfied because the requested 78-image cells are absent.

## What must not appear

- Historical 78-image percentages (including 11.54%, 39.74%, 78.33%, −11.57 pp, −50 pp as current freeze/EXP-011 numbers).
- 501-image registry cells as current validation.
- Contaminated EXP-011 `655af589…`.
- Unweighted EXP-005 as a 600-image row.
- Any statement that EXP-011-tta is the selected final model.
