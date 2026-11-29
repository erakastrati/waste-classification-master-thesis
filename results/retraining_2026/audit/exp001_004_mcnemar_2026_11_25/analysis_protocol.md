# Analysis protocol: paired validation comparisons, 25 November 2026

This file records the statistical protocol approved for the completed EXP-001–004 frozen-split validation predictions. It does not authorize retraining, new inference, held-out evaluation, or any comparison beyond the six tests below.

## Question

Committee Comment 22 (Word Comment ID 176) asks for paired statistical comparisons. Comment 25 (Word Comment ID 183) concerns the architecture comparison. This analysis supplies seed-specific paired tests on the frozen 492-image validation split.

## Tests

Two-sided exact McNemar test from the binomial distribution.

For discordant counts b and c, with n = b + c:

- When n = 0, the p-value is 1. There are no discordant pairs.
- When n > 0, let k be either discordant count. The two-sided p-value is the sum of the binomial probabilities, under p = 0.5, of every outcome whose probability is less than or equal to the probability of the observed outcome. Because p = 0.5, that is

  sum of C(n, i) / 2^n over every i with C(n, i) <= C(n, k).

The primary value is that exact rational. `scipy.stats.binomtest(k, n, 0.5, alternative="two-sided")` is an independent numerical check. `binomtest` rejects n = 0, so the zero-discordant case is defined here and is not passed to SciPy.

Significance level: alpha = 0.05.

## Multiple testing

The six tests are one family. Holm–Bonferroni adjusted p-values are

adjusted_(i) = min(1, max over j = 1..i of (m - j + 1) * p_(j))

after sorting the raw p-values so that p_(1) <= p_(2) <= ... <= p_(m), with m = 6. Equal p-values keep the original comparison order as a tie break, and the running maximum enforces monotonic adjusted values. A test is significant when its adjusted p-value is less than or equal to 0.05.

## Comparisons

Model A is the first-named experiment. Model B is the second. The accuracy difference is B minus A.

1. EXP-003 versus EXP-004, seed 42.
2. EXP-003 versus EXP-004, seed 123.
3. EXP-003 versus EXP-004, seed 456.
4. EXP-002 versus EXP-003, seed 42.
5. EXP-002 versus EXP-003, seed 123.
6. EXP-002 versus EXP-003, seed 456.

Each comparison uses that seed’s own predictions. Seeds are not pooled, probabilities are not averaged, and no ensemble is formed. The best seed is not selected.

## Contingency cells

- a: both correct.
- b: A correct and B incorrect.
- c: A incorrect and B correct.
- d: both incorrect.

a + b + c + d must equal 492. Reconstructed accuracy must equal the accepted prediction accuracy for that run.

## Inputs

Only `val_predictions.csv` from the completed directories `experiments/EXP-002`, `EXP-003`, and `EXP-004`, `runs/seed_{42,123,456}_freeze_2026_11_21`. Class order is cardboard, glass, metal, paper, plastic, trash. A prediction is correct when `predicted_index` equals `true_index`. Those columns must agree with the class names and with the first maximum of the six saved probabilities.

## What this analysis is not

These are exploratory validation-set tests. The same 492 images selected the EXP-002, EXP-003, and EXP-004 checkpoints and are the images being compared. The split is fixed across seeds. The aggregate validation results were already known when this protocol was approved. Unresolved physical-object identity and incomplete perceptual duplicate detection may affect image-level independence. A non-significant result is not equivalence. Three seed-specific tests are not one population-level test of the training method. The results are not independent test performance and not real-world generalization.

Comment 22 remains partially open until the required later comparisons on the Real World Dataset are completed under a separately approved protocol.
