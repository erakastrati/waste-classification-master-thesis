# Targeted dataset resolution and checkpoint preparation

Date: 2026-11-26. No training, no evaluation, no frozen-manifest edit, no class weights, and no deletion of source images. The 600-image Real World Dataset was not opened.

## Current state

Isolated, unfrozen candidates now exist for the two approved exclusions. The Household conflict list is written and not applied. The TACO-source geometric search is complete. Seed 42 is recorded as the proposed parent lineage and is not wired into the trainer.

| Artifact | Count | Status |
| --- | ---: | --- |
| Garbage v2 candidate without validation copies and without TrashNet training copies | 5,253 | Proposed, not frozen |
| TACO candidate without 8 background and 10 wrong-object crops | 3,652 | Proposed, not frozen |
| Household eight-group exclusion | 17 files | Proposed, not applied |
| Frozen TrashNet split | 2,016 / 492 | Unchanged |
| EXP-004 seed-42 freeze checkpoint | Preserved | Proposed parent, not activated |

## 1. Garbage v2

The 434 validation copies and the 1,776 training copies are disjoint. Removing the 434 corrects leakage into the frozen validation set. Removing the 1,776 is a methodological choice: those files repeat photographs already in the frozen training set, and excluding them reduces repeated exposure so the remaining Garbage images measure additional data.

Remaining class counts: cardboard 1,024, glass 1,375, metal 535, paper 771, plastic 1,146, trash 402.

Evidence: `results/retraining_2026/candidate_datasets/garbage_v2_no_trashnet_copies_proposal_2026_11_26/`. The 7,463 category-policy manifest and the earlier 7,029 validation-only proposal are unchanged.

Decision: GO as an unfrozen candidate. NO-GO for freezing, deletion, or training.

## 2. TACO quality

The 18 exclusions are the crops whose corrected region is background or a different object. The 10 unclear crops and the recovered valid crops stay. Remaining counts: cardboard 272, glass 166, metal 462, paper 206, plastic 2,020, trash 526.

This is not an exhaustive manual quality inspection of every dataset.

Evidence: `results/retraining_2026/candidate_datasets/taco_quality_excluded_proposal_2026_11_26/`.

Decision: GO as an unfrozen candidate. NO-GO for freezing.

## 3. Household conflicts

Eight exact groups, 17 files, contain two mapped classes in one frame. No repository document defines a rule named semantic dominance. The single-label rule already in use leaves no defensible dominant class, so the proposal is to drop every copy. If later approved, Household would be 5,983: cardboard 500, glass 748, metal 999, paper 994, plastic 2,742, trash 0.

Evidence: `results/retraining_2026/candidate_datasets/household_label_conflict_proposal_2026_11_26/`.

Decision: NO-GO for applying the exclusions. Waiting for a separate approval.

## 4. TACO source retrieval

All 492 validation images were compared with all 1,483 TACO sources by SIFT and a similarity check, with an explicit horizontal flip, without using the hash gate. Confirmed matches: 0. Two vote-gate pairs are different photographs. Five validation images still have fewer than six SIFT points at a 2,000-feature, 768-pixel pass, so they remain unresolved.

Evidence: `results/retraining_2026/audit/taco_source_validation_geometry_2026_11_26/`.

Decision: NEEDS VERIFICATION only for those five low-texture images. NO-GO for editing the frozen validation manifest.

## 5. Split and committee record

The frozen 2,016 / 492 split stays.

The historical 80/20 split was Keras `validation_split=0.2` with seed 42. It shuffles and cuts 20 percent. It was not stratified. Its counts were train 2,022 (cardboard 334, glass 399, metal 322, paper 471, plastic 393, trash 103) and validation 505 (69, 102, 88, 123, 89, 34).

The frozen split was not drawn by stratified sampling. Training is the deduplicated training list. Validation is the 505-line list with nine lines removed, order preserved. Frozen training counts: cardboard 323, glass 400, metal 327, paper 471, plastic 385, trash 110. Frozen validation counts: cardboard 80, glass 100, metal 78, paper 112, plastic 96, trash 26.

The independence rule in `FREEZE.md` is photograph-level: a copied frame, including rotation, reflection, resize, and recompression, does not cross the split. Same-object identity remains unresolved, including the green-bottle pair and the listed glass groups.

EXP-002, EXP-003, and EXP-004 select checkpoints with EarlyStopping and ModelCheckpoint on this same 492-image validation set, so the reported accuracy is the accuracy of a selected checkpoint. EXP-001 has no EarlyStopping and no ModelCheckpoint. It reports the fixed epoch-10 weights. For seed 42 the highest logged validation accuracy was epoch 9, and the reported score is still epoch 10.

These figures are validation accuracy. Sample standard deviation uses divisor n−1 = 2.

| Experiment | Accuracy | Macro-F1 |
| --- | --- | --- |
| EXP-001 | 0.546748 ± 0.003520 | 0.466259 ± 0.002662 |
| EXP-002 | 0.865854 ± 0.002033 | 0.856858 ± 0.003554 |
| EXP-003 | 0.905827 ± 0.006209 | 0.901293 ± 0.005920 |
| EXP-004 | 0.907182 ± 0.001173 | 0.900762 ± 0.002958 |

EXP-012 uses the historical 505-image validation split and is reported separately. It is not pooled with the 492-image results.

Decision: GO to retain the frozen split with these limitations written down. NO-GO for redrawing it.

## 6. Proposed seed-42 lineage

Seed 42 is the proposed parent for EXP-005, EXP-007, EXP-008, and EXP-011 because the historical protocol used seed 42. It is not the validation-accuracy winner. EXP-002 and EXP-004 peak at seed 123. EXP-003 peaks at seed 456. This choice is being written after the baseline results were already observed. Later experiments on this lineage will not estimate variability across seeds.

The three freeze checkpoints are preserved:

| Seed | SHA-256 of `published.keras` |
| --- | --- |
| 42 | `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` |
| 123 | `79a63b8fa317530998d0e7e01e4806fcf0d48fcc73f6c010ecdda468417d98d2` |
| 456 | `8a9e7390eaabb5d36fce321bc534d4242069df03d4da839895915b4dd67a388b` |

EXP-004 seed 42, file `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras`:

- The file hash matches `selection.json`.
- EfficientNetB0, ImageNet, 224 input, global average pooling, dense 128 ReLU, dropout 0.3, dense 6 softmax. The archive contains those head layers, the four augmentation layers, and 49 batch-normalization layers.
- Training manifest SHA-256 `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` (2,016). Validation manifest SHA-256 `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` (492).
- Selected checkpoint is phase 1, global epoch 7. Phase 2 ran and did not replace it.
- EarlyStopping monitors `val_accuracy`, patience 5, restores best weights, and is a new object each phase. ModelCheckpoint is separate per phase, mode max, save-best-only. A tie keeps phase 1.
- Saved evaluation on the 492-image validation set: accuracy 0.9065040650406504, macro-F1 0.9000140371765922.
- The head layout matches what EXP-005 checks before fine-tuning. The live EXP-005 constants do not. `PARENT_SHA256` still names the historical 501-image checkpoints, `VAL_TXT_SHA256` is still the 501-image hash, and `TACO_DIR` is still `data/comment10_corrected/taco` with 2,827 images. Those constants were not edited.

Dependency graph, from code and configs:

- EXP-001 through EXP-004 train from ImageNet on the frozen split. They stay accepted.
- EXP-005 would fine-tune the clean EXP-004 parent on TACO. The clean parent file exists. The trainer constants still point at the old parent and the old TACO directory.
- EXP-006 is inference-only background removal. It must be rerun after a new EXP-005 checkpoint exists.
- EXP-007 fine-tunes the EXP-005 checkpoint on RealWaste. Its clean parent path does not exist yet.
- EXP-008 fine-tunes the EXP-007 checkpoint on TrashNet, TACO, and Household. Its clean parent path does not exist yet.
- EXP-009 is inference-only five-view TTA of EXP-008 and must be rerun after a new EXP-008 checkpoint.
- EXP-010 is an inference-only equal-weight average of EXP-005, EXP-007, and EXP-008 and must be rerun after those three checkpoints exist. The three members are nested.
- EXP-011 has no clean-parent entry. The proposed parent is a future EXP-008 seed-42 checkpoint. The historical script loads `results/efficientnet_household/efficientnet_household.keras`.
- EXP-012 is a learning-rate and batch-size study on the 505-image split. It does not load the external datasets.

Decision: GO to record seed 42 as the proposed lineage. NO-GO for editing the trainer, overwriting any of the three freeze checkpoints, or starting fine-tuning.

## Committee requirement coverage

| Requirement | Coverage in this stage |
| --- | --- |
| Comment 10 category mapping | Already isolated. This stage adds only the 18 confirmed TACO crop exclusions. |
| Leakage against the current validation manifest | 434 Garbage copies are in the unfrozen exclusion list. TACO sources have no confirmed geometric match. |
| Training-to-training copies | 1,776 excluded in the unfrozen Garbage candidate, with the reason distinguished from leakage. |
| Single label per image | 17 Household files proposed for exclusion, not applied. |
| Split documentation | Historical and frozen splits recorded as unstratified, with exact class counts. |
| Selection bias | EarlyStopping and ModelCheckpoint use the reported validation set. EXP-001 is the fixed epoch-10 exception. |
| EXP-012 | Kept on its 505-image split and reported separately. |
| Parent lineage | Proposed, not activated. Chosen for protocol continuity after the baselines were observed. |

## Methodological risks

The 5,253 and 3,652 manifests are candidates. Class weights have not been calculated, and the training manifests are not frozen. Applying the Household proposal later changes four class counts. The TACO quality filter was not repeated on the other datasets. Five validation images cannot be cleared by SIFT. Same-object identity inside TrashNet remains unresolved. Seed 42 is not the accuracy winner, and the downstream chain will not measure seed variability. EXP-005 cannot be launched until its protocol constants are updated under a separate approval.

## Decisions

| Item | Decision |
| --- | --- |
| 5,253 Garbage candidate | GO as an unfrozen proposal |
| 3,652 TACO candidate | GO as an unfrozen proposal |
| 17 Household files | NO-GO to apply |
| Frozen 2,016 / 492 split | GO to retain; NO-GO to redraw |
| TACO-source geometry | No confirmed match; NEEDS VERIFICATION for five low-texture validation images |
| Seed-42 parent policy | GO as a proposal; NO-GO to activate or train |
| Class weights, final freeze, training, evaluation | NO-GO |

## Next action

Wait for explicit approval before applying the Household exclusions, updating EXP-005 constants, freezing any manifest, or starting training.

## Retraining impact

None. EXP-001 through EXP-004 and their three seed checkpoints are unchanged. No downstream checkpoint was created.
