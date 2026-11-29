# Paired validation comparisons for EXP-002, EXP-003, and EXP-004

Date: 25 November 2026. This report records the six approved exact McNemar tests on the completed frozen-split validation predictions. The method is in `analysis_protocol.md`. Exact counts and rational p-values are in `paired_contingency_tables.csv`, `mcnemar_results.csv`, and `mcnemar_results.json`.

## Pairing verification

All nine prediction files passed before any test was calculated.

- Each file is `val_predictions.csv` in `experiments/EXP-002`, `EXP-003`, or `EXP-004`, directory `seed_{42,123,456}_freeze_2026_11_21`.
- Each file has 492 rows, 492 unique paths, and the same order as the frozen `val.txt`. That manifest hash is `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`.
- For every paired path, the ground-truth index and class name agree. The class folder in the path agrees with `true_class`.
- `predicted_index` is the first maximum of `prob_cardboard`, `prob_glass`, `prob_metal`, `prob_paper`, `prob_plastic`, and `prob_trash`, in that class order, and it matches `predicted_class`.
- The checkpoint bytes in each run match `evaluation.json`, `metrics.json`, and the current registry key `frozen_split_exp001_004_2026_11_25`.
- No historical 501-image prediction file and no interrupted-run artifact was read.
- Reconstructed correct counts equal the accepted prediction accuracies: EXP-002 has 425, 427, and 426 correct; EXP-003 has 443, 445, and 449; EXP-004 has 446, 447, and 446.

Every contingency table sums to 492. No comparison had zero discordant pairs. The zero-discordant rule, p = 1, was therefore not used. SciPy 1.13.1 `binomtest` agreed with the exact binomial sum. The largest absolute difference was 6.94e-18, on EXP-002 versus EXP-003, seed 123.

## Thesis-ready results

Model A is the first experiment. Model B is the second. The difference is B minus A, in percentage points. The p-values are two-sided exact McNemar p-values. Holm adjustment uses all six tests as one family. Alpha is 0.05.

| Comparison | Seed | Correct A | Correct B | Difference (percentage points) | b | c | Discordant | Raw p | Holm p | Decision at 0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| EXP-003 vs EXP-004 | 42 | 443 | 446 | +0.61 | 13 | 16 | 29 | 0.711 | 1 | Do not reject |
| EXP-003 vs EXP-004 | 123 | 445 | 447 | +0.41 | 9 | 11 | 20 | 0.824 | 1 | Do not reject |
| EXP-003 vs EXP-004 | 456 | 449 | 446 | −0.61 | 13 | 10 | 23 | 0.678 | 1 | Do not reject |
| EXP-002 vs EXP-003 | 42 | 425 | 443 | +3.66 | 16 | 34 | 50 | 0.0153 | 0.0767 | Do not reject |
| EXP-002 vs EXP-003 | 123 | 427 | 445 | +3.66 | 18 | 36 | 54 | 0.0198 | 0.0793 | Do not reject |
| EXP-002 vs EXP-003 | 456 | 426 | 449 | +4.67 | 13 | 36 | 49 | 0.00140 | 0.00842 | Reject |

b counts images that A classified correctly and B classified incorrectly. c counts the opposite. Full rational values:

| Comparison | Seed | Exact raw p | Holm-adjusted p |
|---|---:|---|---|
| EXP-003 vs EXP-004 | 42 | 23859587/33554432 = 0.711071103811264 | 1 |
| EXP-003 vs EXP-004 | 123 | 215955/262144 = 0.8238029479980469 | 1 |
| EXP-003 vs EXP-004 | 456 | 1421113/2097152 = 0.6776394844055176 | 1 |
| EXP-002 vs EXP-003 | 42 | 8639411571051/562949953421312 = 0.015346677832630107 | 0.07673338916315053 |
| EXP-002 vs EXP-003 | 123 | 89325866461673/4503599627370496 = 0.019834326728068286 | 0.07933730691227314 |
| EXP-002 vs EXP-003 | 456 | 197410856955/140737488355328 = 0.001402688503695515 | 0.00841613102217309 |

## Interpretation

### EXP-003 versus EXP-004

On seed 42, EXP-004 is correct on 3 more images than EXP-003. On seed 123, the margin is 2 images. On seed 456, the margin reverses and EXP-003 is correct on 3 more images. The raw p-values are 0.711, 0.824, and 0.678. All three Holm-adjusted p-values are 1. None of these tests rejects the McNemar null hypothesis at alpha 0.05.

The observed accuracy gaps are 0.41 to 0.61 percentage points, and the sign is not the same on every seed. That is a small and unstable numerical difference on this split. Failure to reject the null hypothesis leaves equal discordant-pair probabilities tenable for these paired samples. It does not establish that the unaugmented and augmented training procedures are equivalent.

### EXP-002 versus EXP-003

EXP-003 is correct on more validation images on every seed: 18 images on seed 42, 18 on seed 123, and 23 on seed 456. Those gaps are 3.66, 3.66, and 4.67 percentage points. In the discordant pairs, EXP-003 is the correct model more often: 34 against 16, 36 against 18, and 36 against 13.

The raw p-values are 0.0153, 0.0198, and 0.00140. After Holm correction, only seed 456 remains below 0.05, with adjusted p = 0.00842. Seeds 42 and 123 have adjusted p-values of 0.0767 and 0.0793, so those two tests do not reject the null hypothesis at the family-wise alpha of 0.05.

The observed direction is stable across the three seeds, and the seed-456 comparison is statistically significant under the approved correction. The magnitude, about 4 percentage points on this 492-image split, is larger than the EXP-003 versus EXP-004 gaps. These remain three separate paired comparisons. They are not one population-level test of MobileNetV2 against EfficientNetB0, and they do not select a final model.

## Limitations

This is exploratory validation-set analysis.

- The same 492 images were used to select the EXP-002, EXP-003, and EXP-004 checkpoints and to make these comparisons. Validation-based checkpoint selection may introduce optimistic selection bias.
- The split is fixed across seeds, so the three seeds are not three independent validation samples.
- The aggregate validation results were already known when this analysis protocol was approved.
- Unresolved physical-object identity and incomplete perceptual duplicate detection may affect image-level independence.
- A non-significant result is not evidence of equivalence.
- The results are not independent test performance and are not an estimate of real-world generalization.

Comment 22 (Word Comment ID 176) is partially addressed for these six validation comparisons. It remains partially open until the required later comparisons on the Real World Dataset are completed under a separately approved protocol. The 600-image set was not opened. Comment 25 (Word Comment ID 183) can use this table as paired validation evidence. Any architecture ranking in the thesis still needs wording that respects the seed-specific decisions and these limitations.

## Provenance

Python 3.9.21 and SciPy 1.13.1. The primary p-value is the exact binomial sum. Holm–Bonferroni is applied to that exact value across the six tests. No model was trained, no image was scored, and no training artifact, checkpoint, manifest, or historical registry entry was modified.
