# Locked final evaluation design (27 November 2026)

**Author approval:** evaluation design locked.  
**Held-out scoring:** not authorized.  
**Historical 78-image set:** not reopened.

Full narrative: `protocol.md`. Machine copy: `protocol.json`. Scorer: `src/final_evaluation_real_world_2026_11_27/`.

## Official trained final model

EXP-011 seed 42, SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`.

This is the end of the accepted sequential fine-tune chain (EXP-004 freeze → EXP-005 weighted → EXP-007 → EXP-008 → EXP-011) on the frozen 16,538-image membership. The checkpoint was selected by first-maximum 492-image `val_accuracy` before any Real World Dataset scoring. The designation is methodological (chain endpoint, pre-registered). It is **not** a claim that EXP-011 is the highest-performing model on the Real World Dataset, on 492 validation, or under TTA.

EXP-011+TTA is a predefined inference variant. It is reported. It is not accepted or rejected using held-out scores.

## Inference configurations: 21

12 freeze seeds (EXP-001–004 × {42,123,456}) + EXP-005 weighted + EXP-006 rembg + EXP-007 + EXP-008 + EXP-009 (EXP-008+TTA) + EXP-010 original ensemble + EXP-010 TTA ensemble + EXP-011 + EXP-011+TTA.

## Statistical plan

- Metrics: accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, confusion matrix, per-image six-class probabilities.
- EXP-001–004: mean ± sample SD (ddof=1) across three seeds; no seed picking.
- Single-configuration accuracy: Wilson 95% interval, n=600. Per-class recall: Wilson 95%, n=100.
- McNemar family (exact two-sided, Holm α=0.05): EXP-003 vs EXP-004 on each freeze seed; EXP-008 vs EXP-011; EXP-011 vs EXP-011+TTA. These are the Comment 22 named pairs (003 vs 004, 008 vs 011, 011 ± TTA).
- A non-significant gap is not an “improvement”.
- Independence disclosure: Wilson and McNemar assume independent observations. The qualified integrity close-out left 45,851 pairs pending and did not establish photograph-level independence. Nominal coverage and p-values may be optimistic. Distingish confirmatory claims (only if that assumption is accepted) from descriptive paired counts.

## Scorer gates

`HELD_OUT_SCORING_AUTHORIZED = False`. The scorer rejects held-out paths, historical 78 paths, contaminated/unweighted/501-image checkpoints, unknown configs, and any training flag. Tests: 9/9 passed, including live checkpoint hash verification and a six-image synthetic control that never touched the Real World Dataset.
