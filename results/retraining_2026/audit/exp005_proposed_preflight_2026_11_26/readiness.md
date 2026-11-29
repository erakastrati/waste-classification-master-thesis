# EXP-005 readiness

Date: 2026-11-26. The preflight loaded the parent with `compile=False` and did not call `fit`, predict, or score an image. The 600-image set was not opened. No manifest was frozen and no class weight was calculated.

Preflight result: 11 checks passed. Machine record: `preflight.json`.

## Current state

The isolated package is `src/exp005_proposed_2026_11_26/`. `src/exp005/protocol.py` still names the 2,827-image TACO directory, the 501-image validation hash, and the historical parent hash. `data/taco-prepared` still has 3,601 images. `data/local_train` still has 7,500 images.

| Input | Count | Role in EXP-005 |
| --- | ---: | --- |
| Frozen TrashNet training | 2,016 | Loaded |
| Frozen TrashNet validation | 492 | Loaded |
| TACO candidate | 3,652 | Loaded |
| Combined training | 5,668 | 178 batches of 32 |
| RealWaste | 3,587 | Not loaded by EXP-005 |
| Household | 5,983 | Not loaded by EXP-005 |
| Garbage v2 | 5,253 | Not loaded by EXP-005 |

Combined class counts: cardboard 595, glass 566, metal 789, paper 677, plastic 2,405, trash 636.

## Mapping and exclusions

Six-class order is cardboard, glass, metal, paper, plastic, trash. Out-of-scope categories remain only in the exclusion manifests: TACO Food waste 7, Shoe 7, Battery 2; RealWaste Textile Trash 318; Household clothing, coffee grounds, eggshells, food waste, shoes, and tea bags, 250 each; Garbage biological 699, battery 756, clothes 1,892, shoes 1,449. None of those category names remain in an included manifest.

The 18 TACO quality crops are absent from the 3,652-image manifest. The 17 Household conflicts are absent from the 5,983-image manifest and still present in the preserved 6,000-image manifest.

## Leakage

The 5,253-image Garbage manifest excludes 432 byte-identical validation copies and both perceptual validation copies, 434 in total, and 1,776 byte-identical training copies. Those two lists do not overlap, and none of the paths remain in the included Garbage manifest. The 434 are validation leakage. The 1,776 are repeated exposure of photographs already in the frozen training set.

File hashes of all 492 frozen validation images were compared with the SHA-256 column of every proposed included manifest. Matches: 0.

The five low-texture validation images were reviewed against their highest whole-frame and template candidates. The candidates are different scenes. The scores match low-contrast regions, and many unrelated sources exceed the same threshold. That review does not prove independence. Report: `results/retraining_2026/audit/low_texture_validation_ncc_2026_11_26/visual_review.md`.

## Parent

`experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras`, SHA-256 `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926`, phase 1, global epoch 7.

Loaded structure: input 224×224×3, one EfficientNetB0, dense_12 with 128 units, dense_13 with 6 softmax units, 164,742 trainable head parameters after the base is frozen, 49 batch-normalization layers and none trainable. Augmentation is horizontal flip, rotation factor (−0.15, 0.15), zoom height factor 0.15, and contrast factor (0, 0.2). Contrast therefore runs from 0% to +20%. The thesis sentence that says ±20% does not match the stored layer. The layer was not changed.

The historical `assert_head_only` looks for layers named `dense` and `dense_1`. This file names them `dense_12` and `dense_13`. The isolated loader checks the units and activation instead. Seed 42 is the continuity parent, chosen after the baseline results were known. It is not the validation-accuracy winner. Phase 2 tied the phase-1 accuracy, and the existing tie rule kept phase 1. The same 492 images select that checkpoint and are the reported validation score.

Seeds 123 and 456 remain `79a63b8fa317530998d0e7e01e4806fcf0d48fcc73f6c010ecdda468417d98d2` and `8a9e7390eaabb5d36fce321bc534d4242069df03d4da839895915b4dd67a388b`.

## Dependency graph from the current code

- EXP-001 through EXP-004 train on the frozen split. Their twelve configs have `class_weight` null.
- Historical `src/exp005/protocol.py` still points at `experiments/EXP-004/runs/seed_42/published.keras`.
- EXP-006 inference loads `experiments/EXP-005-weighted/runs/seed_42/best.keras`. A separate EXP-006 entry loads the historical EXP-004 file.
- EXP-007 loads `experiments/EXP-005-weighted/runs/seed_42/best.keras`.
- EXP-008 loads `experiments/EXP-007-corrected/runs/seed_42/best.keras`.
- EXP-009 loads `experiments/EXP-008-corrected/runs/seed_42/best.keras` and does not train.
- EXP-010 averages the historical EXP-005-weighted, EXP-007, and EXP-008 checkpoints. Those three files are nested, and their recorded weights belong to the old runs.
- EXP-011 has no clean parent. The historical script loads `results/efficientnet_household/efficientnet_household.keras`.
- EXP-012 remains on the 505-image split and does not load the external datasets.

The proposed chain is the phase-1 seed-42 file, then the two EXP-005 arms. It is not activated.

## Class-weight comparison

Historical fine-tuning scripts compute `N / (6 * n_c)` from their own old counts and pass the result to `fit`. The completed EXP-005-weighted, EXP-007, and EXP-008 runs recorded weights in `src/exp010/protocol.py`. Those numbers describe the old manifests. They are not reused.

The proposed arms share the parent, the 5,668-image training list, the 492-image validation list, seed 42, Adam at `1e-5`, batch 32, 15 epochs, patience 5, the parent augmentation, the frozen base, and the same checkpoint rule. The weighted arm would apply the formula to the frozen training labels only. The unweighted arm would pass no class weight. The values are not calculated because the manifest is not frozen.

Required later comparison: accuracy, macro-precision, macro-recall, macro-F1, six-class precision, recall, and F1, both confusion matrices, paired predictions, absolute differences, and a separate reading of trash. The paired test is an exact McNemar test on discordant validation predictions. One seed does not estimate seed variability, and the same validation images select both checkpoints, so the test is not an independent confirmation.

Proposed downstream arm, before either arm is trained: the weighted arm. That is the historical fine-tuning design. The unweighted arm exists to measure it. Choosing the continuation after seeing the 492-image scores would add another selection on the validation set. This proposal is not activated. The 600-image set is not a selection set.

## EXP-008 composition, not a training manifest

Frozen TrashNet training 2,016, TACO 3,652, and Household 5,983 sum to 11,651. Shares: cardboard 1,095 (9.40%), glass 1,314 (11.28%), metal 1,788 (15.35%), paper 1,671 (14.34%), plastic 5,147 (44.18%), trash 636 (5.46%). RealWaste is not loaded again. No resampling is proposed. Household trash is 0 because clothing, shoes, and the four organic categories stay excluded. Those shares are not class weights.

## Committee coverage

| Requirement | State |
| --- | --- |
| Historical split was not stratified | Documented. Keras cut 20% of a shuffled list. |
| Corrected split | Per-class redraw, then seven visual copies removed, then nine validation files removed. |
| Selection bias | The reported EXP-002, EXP-003, and EXP-004 scores are the scores of checkpoints selected on these 492 images. |
| Three-seed mean and sample SD | Recorded for EXP-001–004. Divisor n−1 = 2. |
| Biological exclusion | Applied in the candidate counts. It removes the old practice of putting those categories in trash. |
| EXP-008 composition | Counted above. Not frozen. |
| Class weights | Formula and comparison protocol written. Numbers withheld. |
| McNemar | Test specified. No predictions, so no statistic. |
| EXP-012 | Stays on 505 images and is reported separately. |
| Registry and Table 19 | The EXP-001–004 proposal exists. No registry cell was edited. EXP-005 rows and the 600-image column wait for a future authorized evaluation. |
| Reproducibility | Seed 42, deterministic `tf.data`, operation determinism left off, as in EXP-004. |

## Commands

Already run, and it does not train:

`./venv/bin/python -m src.exp005_proposed_2026_11_26.preflight`

Not run. The module raises before creating a run directory or calling `fit`:

`./venv/bin/python -m src.exp005_proposed_2026_11_26.train`

## Decisions

| Requirement | Decision |
| --- | --- |
| Proposed dataset counts, mapping, and provenance | GO |
| Confirmed Garbage leakage and training-copy exclusions | GO in the proposed manifests |
| Five low-texture images | NEEDS VERIFICATION |
| Parent compatibility and isolated trainer | GO as a blocked configuration |
| Execute training or edit the historical package | NO-GO |
| Calculate or apply class weights | NO-GO until the manifest is frozen |
| Weighted-versus-unweighted protocol | GO as a written protocol |
| Continue the weighted arm downstream | Proposed only. NO-GO to activate |
| Table 19 cells for EXP-005 and the 600-image column | Future evaluation |

## Retraining impact

None in this step. An authorized later run would create `experiments/EXP-005-proposed-2026_11_26/` and would leave the historical experiments in place.
