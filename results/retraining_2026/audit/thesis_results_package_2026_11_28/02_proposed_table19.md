# Official replacement for Word Table 19 (updated 11 December 2026)

**Status:** official verified Table 19 record (incorporating the 11 December 2026 formal acceptance of `EXP-012-FROZEN-492-2026-12-03` and the verified "Model / Approach" descriptions). The Word `.docx` document is not edited here.

Dataset name in the held-out column: **Real World Dataset** (600 author-captured photographs). Do not label this column “v1” or “v2”.

The historical 78-image column is **not restored**. Empty 78-image cells are intentional. Comments 19 and 28 remain partially unresolved for that reason.

**EXP-011** (`cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`) remains the predefined official final trained model even though `EXP-011 + 5-view TTA` has a higher Real World Dataset accuracy.

Validation cells for **all 12 experiments (EXP-001–EXP-012)** use the frozen **2,016 / 492-image** TrashNet split (`TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21`). The historical 2,022/505 EXP-012 study is retained in `results/exp012_comment15/` for audit traceability and is **superseded** for official thesis reporting.

## Full-precision Table 19 (cite this)

For EXP-001–004 the displayed validation and Real World Dataset cells are three-seed mean ± sample SD (ddof = 1; seeds 42, 123, 456). Individual seeds are in `01_consolidated_exp001_012.md`. EXP-005–012 use training seed 42.

| Exp | Model / Approach | Train n | Val n | Val acc | Val macro F1 | Real World Dataset acc | Real World Dataset macro F1 | Seeds | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| EXP-001 | Baseline CNN (from scratch) | 2016 | 492 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 | 0.2072222222222222 ± 0.011097213530798986 | 0.14607753229035705 ± 0.009920598799137008 | 42, 123, 456 | TrashNet only; no aug; class_weight null; full CNN trained; epoch-10 weights |
| EXP-002 | MobileNetV2 (ImageNet transfer learning) | 2016 | 492 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 | 0.6294444444444444 ± 0.018282758524338187 | 0.6186516332261766 ± 0.014770618097755315 | 42, 123, 456 | TrashNet only; 2-phase (P1 head, P2 last 30 layers); selected P1 (42, 456), P2 (123) |
| EXP-003 | EfficientNetB0 (ImageNet transfer learning) | 2016 | 492 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 | 0.6644444444444444 ± 0.011706281947614146 | 0.6542572160560322 ± 0.011727249703585024 | 42, 123, 456 | TrashNet only; no aug; 2-phase (P2 base BN frozen); selected P2 (42, 456), P1 (123) |
| EXP-004 | EfficientNetB0 + Data Augmentation | 2016 | 492 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 | 0.6544444444444445 ± 0.026684022130050732 | 0.645531014932274 ± 0.02890130251822605 | 42, 123, 456 | TrashNet only; training-only aug; 2-phase; seed-42 parent of EXP-005 (`1520ad90…`, P1 epoch 7) |
| EXP-005 | EXP-004 + head fine-tuning (TrashNet + TACO, class-weighted) | 5668 | 492 | 0.9024390243902439 | 0.8963844906395663 | 0.67 | 0.6617535280181365 | 42 | Parent EXP-004 seed 42; 164,742 head params (backbone + 49 BN frozen); unweighted ablation (val 0.8984) not scored on 600; envelope RECONSTRUCTED |
| EXP-006 | EXP-005 + background removal (`rembg`, inference only) | — | 492 / 600 | 0.7378048780487805 | 0.7043628131249317 | 0.6666666666666666 | 0.6649480209528665 | 42 | Inference only on EXP-005 weighted (`0e12dcaa…`); `u2net`, white background |
| EXP-007 | EXP-005 + head fine-tuning (TrashNet + RealWaste, class-weighted) | 5603 | 492 | 0.9044715447154471 | 0.9010831675798042 | 0.68 | 0.6737986783789297 | 42 | Parent EXP-005 weighted (`0e12dcaa…`); `taco_replay: false`; 164,742 head params (backbone + 49 BN frozen); selected epoch 2 |
| EXP-008 | EXP-007 + head fine-tuning (TrashNet + TACO + Household Waste, class-weighted) | 11325 | 492 | 0.8922764227642277 | 0.887020353384124 | 0.7016666666666667 | 0.6968178681707204 | 42 | Parent EXP-007 (`e2bdff0b…`); `taco_replay: true`, `realwaste_replay: false`; 164,742 head params (backbone + 49 BN frozen); selected epoch 1 |
| EXP-009 | EXP-008 + 5-view TTA (inference only) | — | 492 / 600 | 0.8841463414634146 | 0.86869747761799 | 0.7183333333333334 | 0.7143376909476172 | 42 | Inference only on EXP-008 (`93d33179…`); not a separately trained model |
| EXP-010 (no TTA) | Ensemble (EXP-005 + EXP-007 + EXP-008, no TTA, inference only) | — | 492 / 600 | 0.8983739837398373 | 0.8917701952401734 | 0.6816666666666666 | 0.674623196991853 | 42 | Inference only; equal 1/3 softmax mean; excludes EXP-011 |
| EXP-010 (TTA) | Ensemble (EXP-005 + EXP-007 + EXP-008, 5-view TTA, inference only) | — | 492 / 600 | 0.8902439024390244 | 0.884150763936781 | 0.7 | 0.6952418201668692 | 42 | Inference only; equal 1/3 softmax mean with 5-view TTA; locked; not selected from 600 |
| EXP-011 | EXP-008 + head fine-tuning (TrashNet + TACO + Household + Garbage v2, class-weighted; final trained model) | 16538 | 492 | 0.8943089430894309 | 0.8895657138223894 | 0.7316666666666667 | 0.7287977062663943 | 42 | **Predefined official final trained model** (`cc5400fc…`); parent EXP-008 (`93d33179…`); `realwaste_replay: false`; 164,742 head params (backbone + 49 BN frozen); selected epoch 1 |
| EXP-011 (TTA) | EXP-011 + 5-view TTA (inference only) | — | 600 only | no 492 TTA file | — | 0.7483333333333333 | 0.7467060605366128 | 42 | Locked inference-only variant on EXP-011 (`cc5400fc…`); **does not** replace EXP-011 as the final trained model |
| EXP-012 | EfficientNetB0 (frozen backbone) – LR & batch-size sensitivity study | 2016 | 492 | Ref (`lr=1e-3, bs=32`): 0.8861788617886179; Max (`lr=1e-3, bs=64`): 0.8943089430894309 | Ref: 0.8813323288434152; Max: 0.8829577495468572 | not evaluated | not evaluated | 42 (6 configs) | Accepted `EXP-012-FROZEN-492-2026-12-03`; 164,742 head params, no aug, no class weights; independent study (does not alter EXP-001–011 or EXP-011 selection); historical 505-image study superseded and retained for audit |

## Presentation version (percent, two decimals)

Mean ± sample SD (ddof = 1) for EXP-001–004. Single seed (42) otherwise. Rounding is for Word display only; the full-precision table above is authoritative.

| Exp | Model / Approach | Val acc (%) | Val macro F1 (%) | Real World Dataset acc (%) | Real World Dataset macro F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| EXP-001 | Baseline CNN (from scratch) | 54.67 ± 0.35 | 46.63 ± 0.27 | 20.72 ± 1.11 | 14.61 ± 0.99 |
| EXP-002 | MobileNetV2 (ImageNet transfer learning) | 86.59 ± 0.20 | 85.69 ± 0.36 | 62.94 ± 1.83 | 61.87 ± 1.48 |
| EXP-003 | EfficientNetB0 (ImageNet transfer learning) | 90.58 ± 0.62 | 90.13 ± 0.59 | 66.44 ± 1.17 | 65.43 ± 1.17 |
| EXP-004 | EfficientNetB0 + Data Augmentation | 90.72 ± 0.12 | 90.08 ± 0.30 | 65.44 ± 2.67 | 64.55 ± 2.89 |
| EXP-005 | EXP-004 + head fine-tuning (TrashNet + TACO, class-weighted) | 90.24 | 89.64 | 67.00 | 66.18 |
| EXP-006 | EXP-005 + background removal (`rembg`, inference only) | 73.78 | 70.44 | 66.67 | 66.49 |
| EXP-007 | EXP-005 + head fine-tuning (TrashNet + RealWaste, class-weighted) | 90.45 | 90.11 | 68.00 | 67.38 |
| EXP-008 | EXP-007 + head fine-tuning (TrashNet + TACO + Household Waste, class-weighted) | 89.23 | 88.70 | 70.17 | 69.68 |
| EXP-009 | EXP-008 + 5-view TTA (inference only) | 88.41 | 86.87 | 71.83 | 71.43 |
| EXP-010 (no TTA) | Ensemble (EXP-005 + EXP-007 + EXP-008, no TTA, inference only) | 89.84 | 89.18 | 68.17 | 67.46 |
| EXP-010 (TTA) | Ensemble (EXP-005 + EXP-007 + EXP-008, 5-view TTA, inference only) | 89.02 | 88.42 | 70.00 | 69.52 |
| EXP-011 | EXP-008 + head fine-tuning (TrashNet + TACO + Household + Garbage v2, class-weighted; final trained model) | 89.43 | 88.96 | 73.17 | 72.88 |
| EXP-011 (TTA) | EXP-011 + 5-view TTA (inference only) | — | — | 74.83 | 74.67 |
| EXP-012 | EfficientNetB0 (frozen backbone) – LR & batch-size sensitivity study | 88.62 (ref: `1e-3, bs32`); 89.43 (max: `1e-3, bs64`) | 88.13 (ref); 88.30 (max) | not evaluated | not evaluated |

## Caption text to keep with the table

Validation is the frozen 492-image TrashNet split used for checkpoint selection (except EXP-001). EXP-005, EXP-007, EXP-008, and EXP-011 perform class-weighted, frozen-backbone classification-head fine-tuning (164,742 trainable parameters, seed 42) with the replay datasets listed per row. EXP-006, EXP-009, EXP-010, and EXP-011 + 5-view TTA are inference-only evaluations. EXP-012 (`EXP-012-FROZEN-492-2026-12-03`) is an independent six-configuration frozen-backbone sensitivity study on the same 2,016/492 split (reference `lr=0.001, bs=32`: 88.62%; highest observed `lr=0.001, bs=64`: 89.43%; not evaluated on the Real World Dataset; does not modify EXP-001–EXP-011 or EXP-011 selection). The Real World Dataset is 600 photographs, 100 per class, scored once under a locked protocol. The historical 78-image set is not in this table. Wilson 95% intervals and McNemar tests assume independence that was not established (45,851 pending pairs). EXP-011 is the predefined final trained model; EXP-011 + 5-view TTA is reported and was not used to replace it. Comments 19 and 28 are not fully satisfied because the requested 78-image cells are absent.

## What must not appear

- Historical 78-image percentages (including 11.54%, 39.74%, 78.33%, −11.57 pp, −50 pp as current freeze/EXP-011 numbers).
- 501-image registry cells as current validation.
- Superseded historical 505-image EXP-012 cells as current Table 19 results.
- Contaminated EXP-011 `655af589…`.
- Unweighted EXP-005 as a 600-image row.
- Any statement that EXP-011 + TTA is the selected final trained model or that EXP-012 altered EXP-001–EXP-011.
