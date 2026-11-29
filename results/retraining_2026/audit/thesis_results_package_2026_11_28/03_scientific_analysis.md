# Scientific results analysis

All comparisons use saved prediction tables and confusion matrices. The 600 photographs were not reopened. Observed differences are not automatically causal effects and are not confirmatory statistical claims unless independence holds.

**Predefined final trained model:** EXP-011 original-view inference. Held-out rank was not used to choose a seed, architecture, TTA recipe, ensemble, threshold, or hyperparameter.

Sources: freeze `evaluation.json` / `val_predictions.csv`; official 492 evaluation files; `experiments/final_evaluation_real_world_600_2026_11_27/*_predictions.csv` and `*_evaluation.json`.

## 1. CNN versus transfer learning

On frozen 492-image validation, EXP-001 three-seed mean accuracy is 0.5467479674796748 ± 0.003520428470668453. EXP-002 is 0.8658536585365854 ± 0.002032520325203291. EXP-003 is 0.9058265582655826 ± 0.006209452161186784.

On the Real World Dataset, EXP-001 mean accuracy is 0.2072222222222222 ± 0.011097213530798986 (near six-class chance 1/6 ≈ 0.1667). EXP-002 is 0.6294444444444444 ± 0.018282758524338187. EXP-003 is 0.6644444444444444 ± 0.011706281947614146.

CNN trash F1 is 0.0 on every freeze seed (support 26). On the Real World Dataset, EXP-001 trash F1 is also 0.0 for all three seeds; plastic F1 is 0.0 or 0.0198. That is an observed failure of the scratch CNN on the minority class and on several materials in the real photographs.

This is **not** a pure “transfer learning effect.” EXP-001 differs in architecture, initialization, optimizer phase, parameter count, and (for EXP-002/003) ImageNet pretraining. The fair statement is: under the locked protocols, the ImageNet-initialized MobileNetV2 and EfficientNetB0 runs outperform the scratch CNN on both the shared validation split and the Real World Dataset.

## 2. MobileNetV2 versus EfficientNetB0

492-val mean accuracy: EXP-002 0.8658536585365854 ± 0.002032520325203291 vs EXP-003 0.9058265582655826 ± 0.006209452161186784.

Real World Dataset mean: EXP-002 0.6294444444444444 ± 0.018282758524338187 vs EXP-003 0.6644444444444444 ± 0.011706281947614146.

Paired McNemar on the **492** predictions (family of six architecture tests, Holm): the only Holm rejection among EXP-002 vs EXP-003 seeds is seed 456 (exact p 0.001402688503695515, Holm-adjusted reject at α = 0.05). Seeds 42 and 123 do not reject after Holm. Those 492 tests still use the same images that selected checkpoints.

On the **600** set, EXP-002 vs EXP-003 was **not** in the locked McNemar family. The mean difference is observed, not a predefined confirmatory test.

Do not rank the architectures as uniformly “significantly different” across seeds.

## 3. Effect of external training datasets

Sequential fine-tunes add TACO (EXP-005), RealWaste (EXP-007), Household (EXP-008), then Garbage v2 (EXP-011). Each step also changes class weights, epoch-1 selection for some runs, and training size. They are not a single-factor ablation.

492-val accuracy does **not** increase monotonically:

- EXP-004 seed 42: 0.9065040650406504
- EXP-005 weighted: 0.9024390243902439
- EXP-007: 0.9044715447154471
- EXP-008: 0.8922764227642277
- EXP-011: 0.8943089430894309

Real World Dataset seed-42 original-view accuracy **does** increase along 005 → 007 → 008 → 011:

- EXP-004 seed 42: 0.6816666666666666
- EXP-005: 0.67
- EXP-007: 0.68
- EXP-008: 0.7016666666666667
- EXP-011: 0.7316666666666667

EXP-005 is slightly **below** EXP-004 seed 42 on the Real World Dataset (402/600 vs 409/600). Adding TACO did not produce a higher 600-image score for that matched seed. Later Household and Garbage v2 stages have higher 600-image scores and **smaller** 492-to-600 gaps (EXP-004 seed 42 gap 0.22483739837398375; EXP-011 gap 0.1626422764227642).

Causal language (“Garbage v2 caused the 600-image gain”) is not licensed: the stages are sequential, single-seed, and share the 492-image selection split. The locked McNemar family includes EXP-008 vs EXP-011 on the 600 set (see §13).

## 4. Weighted versus unweighted EXP-005

492-val:

- Weighted: accuracy 0.9024390243902439, macro F1 0.8963844906395663 (444/492)
- Unweighted: accuracy 0.8983739837398373, macro F1 0.8952093242479283

The official chain uses the weighted checkpoint. Exploratory McNemar on 492 for weighted vs unweighted was previously recorded as p = 0.6875; that is not a 600-image result.

The unweighted checkpoint SHA-256 `53805cd7…` was **forbidden** for the 600 evaluation. There is no Real World Dataset comparison of the two arms. Comment 14 is satisfied by the 492-image with/without comparison, not by a 600-image weight ablation.

## 5. Background removal (EXP-006)

Same EXP-005 weighted checkpoint.

- 492-val original: 0.9024390243902439 (444/492)
- 492-val rembg: 0.7378048780487805, macro F1 0.7043628131249317
- Real World Dataset original: 0.67 (402/600)
- Real World Dataset rembg: 0.6666666666666666 (400/600)

Rembg **hurts** accuracy on the frozen TrashNet validation by a large observed margin and is **essentially tied** (2 fewer correct) on the Real World Dataset. That is an observed domain-dependent pattern, not a general proof that rembg “does not work.” It is also not a statistically confirmed 600-image difference (not in the locked McNemar family). Historical wording that called rembg “negative” from n = 78 should not be reused; the 600 result is a near-tie, and the 492 result is a large drop.

## 6. TTA

Locked TTA: five views, crop-before-resize, equal softmax mean.

EXP-008 vs EXP-009 (same checkpoint `93d33179…`):

- 492-val: 0.8922764227642277 → 0.8841463414634146 (TTA worse; 439 vs 435 correct)
- Real World Dataset: 0.7016666666666667 → 0.7183333333333334 (TTA better; 421 vs 431 correct)

EXP-011 vs EXP-011-tta (no 492 TTA file):

- Real World Dataset: 0.7316666666666667 → 0.7483333333333333 (439 vs 449 correct)
- McNemar 600: discordant 36 (13 vs 23), exact p 0.13249816396273673, Holm p 0.2134902260858735, **do not reject**

TTA was locked before scoring. The 492 and 600 directions disagree for EXP-008. Do not say TTA was kept because it helped on the Real World Dataset (Comment 35 / 508). EXP-011-tta is not the final trained model.

## 7. Ensemble inference (EXP-010)

Equal arithmetic mean of EXP-005, EXP-007, and EXP-008 softmax.

Original-view ensemble:

- 492-val: 0.8983739837398373 vs EXP-008 0.8922764227642277
- Real World Dataset: 0.6816666666666666 vs EXP-008 0.7016666666666667 (worse than EXP-008; 409 vs 421 correct)

TTA ensemble:

- 492-val: 0.8902439024390244
- Real World Dataset: 0.7 vs EXP-009 0.7183333333333334 (worse than EXP-008+TTA)

The ensemble is **not** the best locked 600-image configuration. That is reported, not used to drop the ensemble from the table.

## 8. EXP-008 versus EXP-011

492-val: 0.8922764227642277 vs 0.8943089430894309 (439 vs 440 correct on 492). Small observed difference on the selection split.

Real World Dataset: 0.7016666666666667 vs 0.7316666666666667 (421 vs 439 correct). Discordant pairs: 3 EXP-008-only correct, 21 EXP-011-only correct, both correct 418, both wrong 158. Exact two-sided McNemar p = 2325/8388608 ≈ 0.0002771615982055664. Holm-adjusted p = 11625/8388608 ≈ 0.001385807991027832. Holm rejects at α = 0.05 **if observations are independent**.

Independence is **not** established. The paired count (21 vs 3) is a descriptive summary. Do not write “EXP-011 is significantly better on the Real World Dataset” as an unconditional confirmatory claim.

EXP-011 remains the predefined final trained model because it is the approved chain endpoint, not because of this p-value.

## 9. Validation-to-real-world gaps

Gap = 492-val accuracy − Real World Dataset accuracy.

Largest gaps: EXP-001 seeds (0.328 to 0.350). Transfer models cluster around 0.19–0.28. EXP-011 has the smallest official-chain original-view gap among 005–011 original checkpoints (0.1626422764227642). EXP-006 rembg has a small gap (0.071) because its 492 score already collapsed.

This interval **replaces** the historical v1/v2 domain-shift numbers for current checkpoints. It is not the interval Comment 19 originally requested (78 vs 600).

## 10. Per-class performance (EXP-011)

Frozen 492-val (supports 80/100/78/112/96/26):

| Class | P | R | F1 |
| --- | ---: | ---: | ---: |
| cardboard | 0.961038961038961 | 0.925 | 0.9426751592356688 |
| glass | 0.8482142857142857 | 0.95 | 0.8962264150943396 |
| metal | 0.8372093023255814 | 0.9230769230769231 | 0.8780487804878049 |
| paper | 0.9339622641509434 | 0.8839285714285714 | 0.908256880733945 |
| plastic | 0.927710843373494 | 0.8020833333333334 | 0.8603351955307262 |
| trash | 0.8214285714285714 | 0.8846153846153846 | 0.8518518518518519 |

Real World Dataset (support 100):

| Class | P | R | F1 |
| --- | ---: | ---: | ---: |
| cardboard | 0.7222222222222222 | 0.91 | 0.8053097345132744 |
| glass | 0.6724137931034483 | 0.78 | 0.7222222222222223 |
| metal | 0.75 | 0.63 | 0.6847826086956522 |
| paper | 0.7647058823529411 | 0.78 | 0.7722772277227723 |
| plastic | 0.7065217391304348 | 0.65 | 0.6770833333333333 |
| trash | 0.8 | 0.64 | 0.7111111111111111 |

On the Real World Dataset the weakest EXP-011 recalls are metal 0.63, trash 0.64, and plastic 0.65. Cardboard recall remains 0.91. Full 21-configuration per-class values: `tables/rwd_per_class_exact.csv`.

## 11. Confusion matrices and error patterns

EXP-011 Real World Dataset raw counts (rows true, columns predicted, order cardboard/glass/metal/paper/plastic/trash):

```
91  0   0   3   0   6
0   78  5   3  14   0
3  20  63   3   6   5
18   0   1  78   1   2
1  18   7   6  65   3
13   0   8   9   6  64
```

Observed off-diagonals that should be kept consistent across chapters:

- metal → glass 20
- plastic → glass 18
- paper → cardboard 18
- glass → plastic 14
- trash → cardboard 13

492-val EXP-011 plastic → glass is 12 (of 96), metal → glass is 3 (of 78). The metal–glass and plastic–glass confusions are larger on the Real World Dataset. Do not copy 492 off-diagonal counts into the 600 discussion.

CNN (EXP-001) never predicts trash correctly on 492 or 600.

Figures: `figures/fig06_exp011_confusion_val492.png`, `figures/fig07_exp011_confusion_rwd600.png`.

## 12. Multi-seed variability

On 492-val, EXP-004 sample SD of accuracy is 0.0011734761568895056 (tight). On the Real World Dataset it is 0.026684022130050732 (EXP-004 seed 123 is 0.6283333333333333 vs seed 42 0.6816666666666666).

A small validation SD is not evidence of stable real-world performance. Fine-tunes after EXP-004 have no second seed, so their 600-image numbers have no seed interval.

No seed was chosen from the 600 results.

## 13. McNemar and Wilson intervals

Wilson 95% for EXP-011 Real World Dataset accuracy: successes 439, n = 600, estimate 0.7316666666666667, lower 0.6948210142467807, upper 0.7655647309502048. Per-config intervals are in `results_table.csv` of the evaluation directory.

Locked 600 McNemar family (Holm α = 0.05):

| Comparison | Discordant (left/right only) | exact p | Holm p | Holm reject |
| --- | --- | ---: | ---: | --- |
| EXP-003-s42 vs EXP-004-s42 | 79 (31/48) | 0.07116340869529117 | 0.2134902260858735 | no |
| EXP-003-s123 vs EXP-004-s123 | 81 (51/30) | 0.02565435797169625 | 0.102617431886785 | no |
| EXP-003-s456 vs EXP-004-s456 | 62 (38/24) | 0.09795444051950737 | 0.2134902260858735 | no |
| EXP-008 vs EXP-011 | 24 (3/21) | 0.0002771615982055664 | 0.001385807991027832 | yes* |
| EXP-011 vs EXP-011-tta | 36 (13/23) | 0.13249816396273673 | 0.2134902260858735 | no |

\*Conditional on independence. `confirmatory_claim_authorized` is false. 45,851 detector pairs remain pending.

492-image EXP-003 vs EXP-004 McNemar (different family, n = 492) did not reject for any seed. Augmentation is not a confirmed improvement on either set.

## Language that the thesis must not use

- “TTA was selected because it was best on the Real World Dataset.”
- “The ensemble is the final model.”
- “Rembg is negative” as a global conclusion.
- “EXP-012 90.50% is comparable to EXP-003 90.58%.”
- Historical 78-image percentages as current EXP-011 results.
- Unconditional “statistically significant improvement” on the 600-image McNemar family.
