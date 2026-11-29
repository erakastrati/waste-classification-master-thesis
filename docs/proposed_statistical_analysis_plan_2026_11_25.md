# Proposed statistical analysis plan

Status: **proposed. Pending final user approval.** This document does not report experimental results, and it is not a professor approval.

The plan applies to the frozen split `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21` after EXP-001–EXP-004 have been run. It does not authorize training.

## Units

- One fixed dataset split. The split generator seed was 42. Training seeds 42, 123, and 456 do not create new splits.
- Each comparison uses the same 492 validation images. Predictions from different seeds are repeated measurements of those images. They are not pooled into 1,476 independent observations.
- Accuracy and macro-F1 for each experiment are summarized as the mean and the sample standard deviation across the three training seeds, with divisor `n - 1`.

## Primary family

EXP-003 versus EXP-004, matched by seed, one exact two-sided McNemar test per seed. The discordant counts are the images one model classifies correctly and the other classifies incorrectly. The implementation is `mcnemar_exact_p` in `src/corrected_baselines/evidence.py`.

Three tests. The Bonferroni threshold is `0.05 / 3`.

## Secondary family

EXP-001 versus EXP-002, and EXP-002 versus EXP-003, each matched by seed. Six tests. The Bonferroni threshold is `0.05 / 6`. This family is separate from the primary family.

## What each test reports

- Seed.
- Both accuracies and the direction of the accuracy difference.
- Both discordant counts.
- The raw exact p-value.
- The significance decision after that family's Bonferroni threshold.

A non-significant result is reported with those counts. It is not called an improvement, and it is not called equivalence.

## Selection rules

- No seed is dropped or highlighted because its accuracy is higher.
- Checkpoint selection stays the training rule already in the code: EXP-001 uses epoch 10, EXP-002 uses the global strict maximum of `val_accuracy`, and EXP-003 and EXP-004 publish the phase with the strictly higher `val_accuracy`, keeping phase 1 on a tie.
- These tests do not choose a checkpoint.

## Validation-selection optimism

EXP-002, EXP-003, and EXP-004 select their checkpoints on these same 492 images. The reported validation scores, and the paired tests, use that selected checkpoint. EXP-001 has no checkpoint callback. The limitation is stated with every table.

## Later comparisons

TTA, the ensemble, and cross-dataset comparisons are not part of this plan. Each requires its own approved analysis definition before it is run. EXP-005–EXP-012 are not authorized by this document.

## Evidence already specified

A completed clean run stores one row per validation image, in manifest order, with the path, the label, the predicted class, and six probabilities. Accuracy, macro-F1, the confusion matrix, and McNemar can be recomputed from those rows. No further training is required for this plan.
