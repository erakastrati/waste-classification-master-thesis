# Pre-training configuration review

Date: 2026-11-26. No training, no evaluation, no frozen-manifest edit, no class-weight calculation, and no checkpoint activation. The 600-image set was not opened.

## Current state

The proposed inputs are isolated candidates. The live EXP-005 module still describes the old TACO directory, the 501-image validation hash, and the historical EXP-004 parent hashes.

| Input | Count | Manifest SHA-256 | Status |
| --- | ---: | --- | --- |
| TACO | 3,652 | `4b98e1019a069f16a952c9bb1f5efe4a38e0479040e62173b560f551cb9b8553` | Proposed, not frozen |
| RealWaste | 3,587 | `e44a6a015c30f25dd0cf6902ace43c5053f4ae4b1d661b7a7b769acff75a737f` | Proposed, not frozen |
| Garbage v2 | 5,253 | `98e1111d1cd21b5255acdd7a6dcab42de8d94dcb7af059661de4ca24eee44bc2` | Proposed, not frozen |
| Household | 5,983 | `d7cbcb05285746327a1ece0ffef0127abffb89ec58441f92f4f4f649dfadd843` | Proposed, not frozen |

Household class counts: cardboard 500, glass 748, metal 999, paper 994, plastic 2,742, trash 0. The 6,000-image candidate hash remains `c3eee26f45a50bd99bebafbf7b5cfb121c136553abd7f6149ca58b3b17636658`. All 6,000 source hashes were recomputed, including the 17 excluded files. None differed.

## Low-texture validation images

All five were compared with all 1,483 TACO sources by whole-frame correlation and multi-scale template matching under eight orientations. No whole-frame score reached 0.90. The highest template scores match other low-contrast regions and are shared by many unrelated sources. The inspected peak pairs are different photographs. No confirmed copy was found. A low score is not independence. Report: `results/retraining_2026/audit/low_texture_validation_ncc_2026_11_26/report.md`.

## Split history

The Keras 2,022 / 505 split is not stratified. The 2,021 / 503 split is a new per-class assignment, which is why 395 images move each way and class counts can rise on one side. Three label-conflict files are removed there. Seven visual copies are then removed to reach 2,016 / 501. Nine validation files are then removed to reach 2,016 / 492. The provisional and frozen lists match in order. Report: `results/retraining_2026/audit/split_membership_transition_2026_11_26/report.md`.

## Parent checkpoint

`published.keras` and `phase1_best.keras` share SHA-256 `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926`. `phase2_best.keras` is `62c85800dc6a7266c959aa5a2435a4f17d3c69d4fa04c6368b4db2237e808129`.

The corrected selection rule compares both phases and keeps phase 1 on a tie. Phase 2 global epochs 13 and 17 logged the same validation accuracy as phase 1 epoch 7, `0.9065040946006775`, so phase 1 is the selected file. The thesis says ModelCheckpoint kept the best validation model after a two-phase procedure. It does not say that the saved weights are the phase-2 weights. These saved weights are the phase-1 weights: the base was frozen and the head was trained. They match the EXP-005 head-only initialization. The phase-2 file is preserved and is not substituted.

Seeds 123 and 456 remain `79a63b8fa317530998d0e7e01e4806fcf0d48fcc73f6c010ecdda468417d98d2` and `8a9e7390eaabb5d36fce321bc534d4242069df03d4da839895915b4dd67a388b`.

## EXP-005

The proposed configuration is `results/retraining_2026/audit/exp005_proposed_configuration_2026_11_26/proposed_config.json`. Learning rate, optimizer, batch size, epoch limit, EarlyStopping, ModelCheckpoint, head-only training, frozen BatchNormalization, and the parent's augmentation are unchanged. The live constants that still name the 501-image split, the historical parent, and the 2,827-image TACO directory are mandatory corrections. They were not edited. Class weights were not calculated. The weighted arm remains a comparison whose numbers wait for a frozen training manifest.

The thesis text says RandomContrast changes contrast by ±20%. The saved EXP-004 configuration records a factor from 0% to +20%. The proposed run keeps the stored layer.

## Committee coverage

| Requirement | State |
| --- | --- |
| Non-stratified historical split | Recorded. The later per-class redraw is stratified; the freeze is a removal from that redraw. |
| Validation selection bias | The same 492 images select EXP-002, EXP-003, and EXP-004 and are the reported scores. EXP-001 reports epoch 10. |
| Three-seed mean and sample standard deviation | EXP-001 0.546748 ± 0.003520; EXP-002 0.865854 ± 0.002033; EXP-003 0.905827 ± 0.006209; EXP-004 0.907182 ± 0.001173 accuracy. Divisor n−1 = 2. |
| Class mapping and biological exclusion | Already applied in the candidate counts. Household trash remains 0. |
| EXP-008 composition | Frozen TrashNet train 2,016, TACO 3,652, and Household 5,983 sum to 11,651 before any further duplicate removal. RealWaste is not loaded again. This sum is not a frozen manifest and is not a set of class weights. |
| Class weights | Formula unchanged. Numbers not calculated. The with/without comparison remains. |
| McNemar | No new paired predictions exist, so no test was computed. |
| Checkpoint lineage | Seed 42 is proposed and not activated. |
| EXP-012 | Remains on the historical 505-image validation split and is reported separately. |

## Decisions

| Item | Decision |
| --- | --- |
| TACO 3,652, RealWaste 3,587, Garbage v2 5,253, Household 5,983 | GO as proposed inputs |
| Freeze those manifests, calculate weights, or train | NO-GO |
| Five low-texture images | No confirmed match. NEEDS VERIFICATION as a discriminative clearance |
| Frozen split | GO to retain |
| Seed-42 phase-1 parent | GO as the proposed checkpoint. NO-GO to activate it or replace it with phase 2 |
| Live EXP-005 constants | NO-GO until a separate edit is authorized |

## Retraining impact

None. No checkpoint was loaded into a training step.
