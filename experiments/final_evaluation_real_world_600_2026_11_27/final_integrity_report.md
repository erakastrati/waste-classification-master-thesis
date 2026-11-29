# Final Real World Dataset evaluation close-out

**Status:** `COMPLETED`  
**Scoring window:** 2026-11-27T22:52:11Z – 2026-11-27T23:50:35Z (elapsed 3,506 s)  
**Authorization:** `HELD_OUT_600_AUTHORIZED` / `HELD_OUT_SCORING_AUTHORIZED` opened only for this locked scoring run and closed after completion.

## Protocol decision

- **Current state:** 21/21 locked inference configurations scored on all 600 Real World Dataset photographs. Scoring grant closed. Training remains unauthorized.
- **Relevant requirements:** locked evaluation design; frozen catalog hashes; Wilson 95% intervals; exact two-sided McNemar with Holm α = 0.05 on the predefined five-test family; no held-out selection; EXP-011 remains the predefined final trained model; Comments 19 and 28 remain partially unresolved; 45,851 pending detector pairs disclosed.
- **Risk assessment:** low for this completed scoring action. No training, no dataset change, no locked-design change, no Table 19 edit.
- **Evidence:** live locked-manifest SHA-256 `e2a74475fa5b9fedd1e0e1ae497b693badec977122608f60be9fbe61bd7bc856`; live path-order SHA-256 `d8052fd56a245ace89aa16edb9a47b313f4edc05978b1b3dd4cb60c0abd32013`; 21 catalog checkpoints verified against live bytes before scoring; EXP-011 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`; 600 image-byte hashes verified against the locked CSV; all 21 prediction tables share the locked path order and 100 labels per class.
- **Decision:** **GO** for evaluation close-out. **NO-GO** for training, fine-tuning, EXP-012, historical 78-image restore, Word Table 19 edit, or replacing EXP-011 from held-out rank.
- **Next action:** stop. Thesis wording may later cite these artifacts; Table 19 is not edited here.
- **Retraining impact:** none.

## Locked inputs (verified before scoring)

| Input | SHA-256 |
| --- | --- |
| Locked Real World Dataset manifest CSV | `e2a74475fa5b9fedd1e0e1ae497b693badec977122608f60be9fbe61bd7bc856` |
| Locked path order | `d8052fd56a245ace89aa16edb9a47b313f4edc05978b1b3dd4cb60c0abd32013` |
| `queries_meta.json` | `81dbd4e814bfa7c3f219364052e024751685b95ee55285c4f6f5b7fcb48f64f3` |
| Official EXP-011 `best.keras` | `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2` |
| rembg `u2net.onnx` | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` |

- Dataset name: **Real World Dataset**
- N = 600 photographs, 100 per class (cardboard, glass, metal, paper, plastic, trash)
- Historical 78-image set was not opened
- EXP-012 was not run
- Training flags remained false (`EXECUTION_AUTHORIZED`, `TRAINING_AUTHORIZED`, integrity `EXECUTE_HELD_OUT_GLOB`)

## Complete results table (21 locked configurations)

Accuracy Wilson intervals are 95%. Support is 100 per class, so weighted P/R/F1 equals macro P/R/F1 to rounding. EXP-011 is the predefined final trained model and is **not** selected from this table.

| Config | Seed | Mode | Correct | Acc. | Wilson 95% CI | Macro P | Macro R | Macro F1 | Weighted F1 | Duration (s) |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| EXP-001-seed42 | 42 | original | 126/600 | 0.210 | [0.179, 0.244] | 0.126 | 0.210 | 0.144 | 0.144 | 28.5 |
| EXP-001-seed123 | 123 | original | 130/600 | 0.217 | [0.186, 0.251] | 0.146 | 0.217 | 0.157 | 0.157 | 27.8 |
| EXP-001-seed456 | 456 | original | 117/600 | 0.195 | [0.165, 0.229] | 0.293 | 0.195 | 0.137 | 0.137 | 28.0 |
| EXP-002-seed42 | 42 | original | 365/600 | 0.608 | [0.569, 0.647] | 0.677 | 0.608 | 0.602 | 0.602 | 59.0 |
| EXP-002-seed123 | 123 | original | 384/600 | 0.640 | [0.601, 0.677] | 0.667 | 0.640 | 0.627 | 0.627 | 66.7 |
| EXP-002-seed456 | 456 | original | 384/600 | 0.640 | [0.601, 0.677] | 0.666 | 0.640 | 0.628 | 0.628 | 65.4 |
| EXP-003-seed42 | 42 | original | 392/600 | 0.653 | [0.614, 0.690] | 0.682 | 0.653 | 0.646 | 0.646 | 88.6 |
| EXP-003-seed123 | 123 | original | 398/600 | 0.663 | [0.625, 0.700] | 0.692 | 0.663 | 0.649 | 0.649 | 87.0 |
| EXP-003-seed456 | 456 | original | 406/600 | 0.677 | [0.638, 0.713] | 0.710 | 0.677 | 0.668 | 0.668 | 86.9 |
| EXP-004-seed42 | 42 | original | 409/600 | 0.682 | [0.643, 0.718] | 0.700 | 0.682 | 0.676 | 0.676 | 83.2 |
| EXP-004-seed123 | 123 | original | 377/600 | 0.628 | [0.589, 0.666] | 0.668 | 0.628 | 0.618 | 0.618 | 76.7 |
| EXP-004-seed456 | 456 | original | 392/600 | 0.653 | [0.614, 0.690] | 0.678 | 0.653 | 0.643 | 0.643 | 76.3 |
| EXP-005 | 42 | original | 402/600 | 0.670 | [0.631, 0.706] | 0.686 | 0.670 | 0.662 | 0.662 | 76.5 |
| EXP-006-rembg | 42 | rembg | 400/600 | 0.667 | [0.628, 0.703] | 0.682 | 0.667 | 0.665 | 0.665 | 562.4 |
| EXP-007 | 42 | original | 408/600 | 0.680 | [0.642, 0.716] | 0.702 | 0.680 | 0.674 | 0.674 | 78.6 |
| EXP-008 | 42 | original | 421/600 | 0.702 | [0.664, 0.737] | 0.712 | 0.702 | 0.697 | 0.697 | 76.4 |
| EXP-009 (EXP-008 + TTA) | 42 | tta | 431/600 | 0.718 | [0.681, 0.753] | 0.731 | 0.718 | 0.714 | 0.714 | 462.4 |
| EXP-010 ensemble original | 42 | ensemble | 409/600 | 0.682 | [0.643, 0.718] | 0.697 | 0.682 | 0.675 | 0.675 | 0.0* |
| EXP-010 ensemble TTA | 42 | ensemble_tta | 420/600 | 0.700 | [0.662, 0.735] | 0.716 | 0.700 | 0.695 | 0.695 | 925.8 |
| **EXP-011 (predefined final trained model)** | 42 | original | **439/600** | **0.732** | **[0.695, 0.766]** | **0.736** | **0.732** | **0.729** | **0.729** | 76.6 |
| EXP-011-tta | 42 | tta | 449/600 | 0.748 | [0.712, 0.781] | 0.753 | 0.748 | 0.747 | 0.747 | 459.1 |

\*EXP-010 original ensemble duration is ~0 s because it reused the already scored EXP-005/007/008 softmax tables (equal 1/3 mean). That is the locked ensemble, not a new inference recipe.

### Configurations that scored worse than the corresponding locked baseline

These rows remain in the official table. They were not dropped and were not used to change the design.

- EXP-006-rembg accuracy 0.667 vs EXP-005 0.670 (2 fewer correct).
- EXP-010 original ensemble 0.682 vs EXP-008 0.702.
- EXP-010 TTA ensemble 0.700 vs EXP-009 0.718.
- EXP-004 three-seed mean accuracy 0.654 vs EXP-003 0.664. Seed 123 and seed 456 of EXP-004 are below the matched EXP-003 seeds; seed 42 of EXP-004 is above the matched EXP-003 seed.

EXP-011-tta accuracy 0.748 is above EXP-011 original 0.732. That TTA row is a locked inference variant. **It does not replace EXP-011 as the predefined final trained model.**

## Multi-seed aggregates (sample SD, ddof = 1)

| Experiment | Acc. mean ± SD | Macro F1 mean ± SD | Correct counts (42, 123, 456) |
| --- | --- | --- | --- |
| EXP-001 | 0.207 ± 0.011 | 0.146 ± 0.010 | 126, 130, 117 |
| EXP-002 | 0.629 ± 0.018 | 0.619 ± 0.015 | 365, 384, 384 |
| EXP-003 | 0.664 ± 0.012 | 0.654 ± 0.012 | 392, 398, 406 |
| EXP-004 | 0.654 ± 0.027 | 0.646 ± 0.029 | 409, 377, 392 |

No seed was selected from these held-out values.

## Per-class F1 (support = 100)

| Config | cardboard | glass | metal | paper | plastic | trash | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-001-seed42 | 0.282 | 0.018 | 0.243 | 0.321 | 0.000 | 0.000 | 0.144 |
| EXP-001-seed123 | 0.348 | 0.079 | 0.201 | 0.314 | 0.000 | 0.000 | 0.157 |
| EXP-001-seed456 | 0.280 | 0.034 | 0.204 | 0.288 | 0.020 | 0.000 | 0.137 |
| EXP-002-seed42 | 0.697 | 0.621 | 0.649 | 0.588 | 0.609 | 0.446 | 0.602 |
| EXP-002-seed123 | 0.646 | 0.670 | 0.632 | 0.744 | 0.637 | 0.431 | 0.627 |
| EXP-002-seed456 | 0.672 | 0.615 | 0.667 | 0.701 | 0.659 | 0.452 | 0.628 |
| EXP-003-seed42 | 0.738 | 0.629 | 0.677 | 0.635 | 0.673 | 0.523 | 0.646 |
| EXP-003-seed123 | 0.737 | 0.625 | 0.677 | 0.697 | 0.695 | 0.464 | 0.649 |
| EXP-003-seed456 | 0.746 | 0.677 | 0.652 | 0.672 | 0.732 | 0.528 | 0.668 |
| EXP-004-seed42 | 0.773 | 0.650 | 0.670 | 0.693 | 0.653 | 0.615 | 0.676 |
| EXP-004-seed123 | 0.701 | 0.626 | 0.559 | 0.635 | 0.677 | 0.511 | 0.618 |
| EXP-004-seed456 | 0.739 | 0.618 | 0.641 | 0.669 | 0.680 | 0.510 | 0.643 |
| EXP-005 | 0.764 | 0.643 | 0.648 | 0.697 | 0.646 | 0.571 | 0.662 |
| EXP-006-rembg | 0.715 | 0.648 | 0.635 | 0.709 | 0.700 | 0.584 | 0.665 |
| EXP-007 | 0.743 | 0.670 | 0.681 | 0.692 | 0.660 | 0.597 | 0.674 |
| EXP-008 | 0.787 | 0.692 | 0.659 | 0.725 | 0.663 | 0.655 | 0.697 |
| EXP-009 | 0.798 | 0.698 | 0.709 | 0.726 | 0.684 | 0.671 | 0.714 |
| EXP-010 ensemble original | 0.764 | 0.667 | 0.674 | 0.704 | 0.649 | 0.590 | 0.675 |
| EXP-010 ensemble TTA | 0.765 | 0.702 | 0.688 | 0.685 | 0.701 | 0.629 | 0.695 |
| EXP-011 | 0.805 | 0.722 | 0.685 | 0.772 | 0.677 | 0.711 | 0.729 |
| EXP-011-tta | 0.812 | 0.728 | 0.720 | 0.794 | 0.691 | 0.735 | 0.747 |

### EXP-011 per-class (predefined final trained model)

| Class | Precision | Recall | F1 | Support | Recall Wilson 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| cardboard | 0.722 | 0.910 | 0.805 | 100 | [0.838, 0.952] |
| glass | 0.672 | 0.780 | 0.722 | 100 | [0.689, 0.850] |
| metal | 0.750 | 0.630 | 0.685 | 100 | [0.532, 0.718] |
| paper | 0.765 | 0.780 | 0.772 | 100 | [0.689, 0.850] |
| plastic | 0.707 | 0.650 | 0.677 | 100 | [0.553, 0.736] |
| trash | 0.800 | 0.640 | 0.711 | 100 | [0.542, 0.727] |

EXP-011 raw confusion matrix (rows = true class, columns = predicted, order cardboard/glass/metal/paper/plastic/trash):

```
91  0   0   3   0   6
0   78  5   3  14   0
3  20  63   3   6   5
18   0   1  78   1   2
1  18   7   6  65   3
13   0   8   9   6  64
```

## Exact two-sided McNemar + Holm (α = 0.05, family of 5)

`left_only` = left correct and right wrong. `right_only` = right correct and left wrong. Discordant = left_only + right_only. Holm is applied to the five predefined tests only.

| Comparison | both correct | left only | right only | both wrong | discordant | exact p | Holm-adjusted p | Holm reject α=0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| EXP-003-seed42 vs EXP-004-seed42 | 361 | 31 | 48 | 160 | 79 | 0.0712 | 0.2135 | no |
| EXP-003-seed123 vs EXP-004-seed123 | 347 | 51 | 30 | 172 | 81 | 0.0257 | 0.1026 | no |
| EXP-003-seed456 vs EXP-004-seed456 | 368 | 38 | 24 | 170 | 62 | 0.0980 | 0.2135 | no |
| EXP-008 vs EXP-011 | 418 | 3 | 21 | 158 | 24 | 0.000277 | 0.00139 | yes* |
| EXP-011 vs EXP-011-tta | 426 | 13 | 23 | 138 | 36 | 0.1325 | 0.2135 | no |

\*Holm rejection is a **conditional** exact-test result. Confirmatory statistical claims are **not authorized** because photograph-level independence was not established. `confirmatory_claim_authorized` is false on every row.

## Independence limitation (preserved)

Wilson intervals and exact McNemar tests assume independent evaluation observations. The qualified Real World Dataset integrity close-out left **45,851** detector pairs pending and did not establish photograph-level independence. Within-test similarity clusters may therefore make the nominal coverage and p-values optimistic. Treat the intervals and tests as confirmatory only under that independence assumption; otherwise they are descriptive paired summaries.

## Qualified held-out integrity disclosures (reused, not re-audited)

- Qualified close-out date: 27 Nov 2026
- Adjudicated Path B: 133 DIFFERENT, 0 CONFIRMED
- Pending detector pairs: **45,851**
- Author-captured provenance of all 600 photographs: previously accepted
- Comments **19** and **28**: **partially unresolved** because the historical 78-image dataset was replaced and is not restored to final results

## Final-model policy (unchanged by held-out rank)

- Official trained final model: **EXP-011**, checkpoint `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`
- Selection set: frozen 492-image TrashNet validation; first-maximum `val_accuracy`
- Held-out scores were not used to choose a seed, model, TTA recipe, ensemble, threshold, or hyperparameter
- Word Table 19 was not edited

## Runtime notes (not design changes)

- No scoring failure. Exit code 0.
- Keras 3 `functional.py` input-structure UserWarning on named inputs vs a `(batch, 224, 224, 3)` tensor. Same pattern as EXP-008/EXP-011 frozen-validation inference. Predictions were produced.
- rembg printed macOS `Context leak detected, CoreAnalytics returned false` twice. u2net hash matched. EXP-006 completed 400/600.
- Ensemble original reused cached member softmaxes; ensemble TTA reused EXP-008 TTA from EXP-009 and newly computed EXP-005 and EXP-007 TTA. Aggregation remains equal arithmetic mean of member softmaxes.
- Interpreter: `/usr/local/opt/python@3.9/bin/python3.9`; TensorFlow 2.16.2; Keras 3.10.0; numpy 1.26.4; CPU-only macOS x86_64.

## Artifact paths

Versioned evaluation directory:

`experiments/final_evaluation_real_world_600_2026_11_27/`

| Artifact | SHA-256 |
| --- | --- |
| `results_table.csv` | `b7d24233baefc00b142f594f1645ff4460b606d5646119256112d75e23df8209` |
| `mcnemar_holm.json` | `c5a275101e02f3149978ab33b865ff3dcaba9841c6b23e512502ebc57dcfdb8f` |
| `multi_seed_aggregates.json` | `d7da4a4abe25d75d81f62392c2945335f8798de78afd6b0f8e7fc31884ee7714` |
| `EXP-011/EXP-011_evaluation.json` | `89f44196cace01d6d16152703cf580771f80f88f5b4564b0d383de3ef633a40a` |
| `EXP-011/EXP-011_predictions.csv` | `1cbee33d6c7e3c083c9b398d56d51b82843c3f4db2381ed61236203ba8d48b5b` |

Per configuration the directory contains predictions CSV (path, true class, predicted class, six probabilities), evaluation JSON, per-class CSV, raw and row-normalized confusion matrices.

Audit directory:

`results/retraining_2026/audit/final_evaluation_real_world_600_2026_11_27/`

## Authorization close-out

- `HELD_OUT_SCORING_AUTHORIZED = False`
- `HELD_OUT_600_AUTHORIZED = False`
- `TRAINING_AUTHORIZED = False`
- EXP-011 `EXECUTION_AUTHORIZED = False`
- Integrity-audit glob remains false
- Subsequent `score_held_out("EXP-011")` is refused
