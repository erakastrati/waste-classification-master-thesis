# Leakage resolution and checkpoint-policy review

Date: 2026-11-26. The completed leakage audit was not rerun. The original Garbage candidate and the frozen TrashNet manifests were not modified. No source image was deleted.

## 1. Proposed Garbage manifest

The 434 exclusion rows are 434 unique candidate paths: 432 byte-identical validation copies and 2 near-copies (`paper_518.jpg` of `paper180.jpg`, `paper_706.jpg` of `paper185.jpg`). All 434 are in the 7,463-image candidate.

The proposed manifest has 7,029 rows. No remaining row has the file hash or decoded-pixel hash of a frozen validation image.

| Class | Candidate | Excluded | Proposed |
|---|---:|---:|---:|
| cardboard | 1,411 | 79 | 1,332 |
| glass | 1,736 | 72 | 1,664 |
| metal | 930 | 75 | 855 |
| paper | 1,336 | 108 | 1,228 |
| plastic | 1,597 | 91 | 1,506 |
| trash | 453 | 9 | 444 |
| Total | 7,463 | 434 | 7,029 |

Provenance is `excluded_validation_copies.csv`. Status: proposed, not frozen.

## 2. The 1,776 training copies

Every group has size 2: one Garbage file and one frozen training file. None of these Garbage files is among the 434. Class counts use the Garbage label. The TrashNet label agrees except for `plastic_155.jpg`, which copies `glass389.jpg`.

| Class | Garbage copies of training images |
|---|---:|
| cardboard | 308 |
| glass | 289 |
| metal | 320 |
| paper | 457 |
| plastic | 360 |
| trash | 42 |
| Total | 1,776 |

These photographs are already in the frozen training set used by EXP-001 through EXP-004. A later EXP-011 parent will have seen them. Keeping the Garbage copies shows the same photograph again during fine-tuning and inflates that class. Removing them avoids the repeated exposure but also removes images the historical Garbage experiments treated as additional data. That choice is not made here.

| Class | Keep the 1,776 | Also remove the 1,776 |
|---|---:|---:|
| cardboard | 1,332 | 1,024 |
| glass | 1,664 | 1,375 |
| metal | 855 | 535 |
| paper | 1,228 | 771 |
| plastic | 1,506 | 1,146 |
| trash | 444 | 402 |
| Total | 7,029 | 5,253 |

## 3. Nine cross-class groups

Sheets: `leakage_audit_comment10_candidates_2026_11_26/contact_sheets/exact_cross_class_01.png` and `_02.png`. No image was relabelled.

| Files | Mapped labels | Reading |
|---|---|---|
| Household `aluminum_soda_cans/Image_250.png` and `plastic_soda_bottles/Image_68.png` | metal and plastic | One photograph of cans and plastic bottles together. Neither folder describes the whole frame. |
| `glass_beverage_bottles/Image_23.png` and `plastic_water_bottles/Image_60.png` | glass and plastic | One photograph of mixed bottles. |
| `glass_beverage_bottles/Image_67.png` and `plastic_soda_bottles/Image_148.png` | glass and plastic | One Coca-Cola multipack containing both glass and plastic bottles. |
| `paper_cups/Image_109.png` and `plastic_cup_lids/Image_189.png` | paper and plastic | Cups and lids in one frame. |
| `paper_cups/Image_126.png`, `paper_cups/Image_77.png`, and `plastic_cup_lids/Image_163.png` | paper, paper, and plastic | The same cup-and-lid frame three times. |
| `paper_cups/Image_180.png` and `plastic_cup_lids/Image_228.png` | paper and plastic | Cups and lids together. |
| `paper_cups/Image_198.png` and `plastic_cup_lids/Image_129.png` | paper and plastic | Cups and lids together. |
| `paper_cups/Image_235.png` and `plastic_cup_lids/Image_182.png` | paper and plastic | Cups and lids together. |
| Garbage `plastic/plastic_155.jpg` and TrashNet `glass/glass389.jpg` | plastic and glass | The object in the frame is a clear glass bottle. The TrashNet label matches that object. The Garbage folder name does not. This is a reading of this frame, not a rule that every TrashNet label is right. |

## 4. Perceptual cases

The frozen policy in `FREEZE.md` is photograph-level independence. A copied frame does not cross the split. A different photograph of the same object is not, by itself, a removal.

The similar-product pairs that still cross the split, including `plastic83.jpg` with `plastic90.jpg` and `plastic420.jpg` with `plastic411.jpg`, are different photographs of the same product type. They are not copied frames. The glass pairs `glass187`/`glass12`, `glass180`/`glass191`, `glass187`/`glass191`, `glass187`/`glass4`, `glass5`/`glass4`, and `glass183`/`glass2` remain different photographs. Whether each pair is the same physical object is still unresolved. That does not violate the photograph-level rule. It would violate a stricter one-object rule, which this study has not adopted.

The current evidence satisfies the frozen photograph-level criterion. It does not satisfy a claim that every physical object appears on only one side.

TACO crops and the 1,483 source photographs had no confirmed validation match inside the 8-orientation hash-12 gate, and every validation pair inside that gate had SIFT 0. A crop that is a small piece of a validation photograph can still miss that gate. The earlier freeze also stopped crop search at 55% of the frame. A bounded follow-up, if that claim is required, is SIFT from the 492 validation images against those 1,483 display-oriented sources only. It was not run.

## 5. TACO quality recommendation

Criterion: exclude only when the corrected crop shows background with none of the annotated object, or shows a different object and not the annotated category. Difficulty is not a reason.

Recommend for a later decision, and do not apply now:

- Exclude the 8 background crops and the 10 wrong-object crops.
- Keep the 10 unclear crops: `taco-i0296-a000896`, `taco-i0301-a000926`, `taco-i0326-a001005`, `taco-i0326-a001006`, `taco-i0326-a001017`, `taco-i0326-a001025`, `taco-i0326-a001026`, `taco-i0335-a001103`, `taco-i0362-a001224`, `taco-i0362-a001260`.

The same rule has not been applied to RealWaste, Household, or Garbage. Applying it to these 18 alone would be a TACO-only filter.

## 6. Split, checkpoints, and seeds

The historical membership is the Keras `validation_split=0.2`, `seed=42` list copied by `src/seed_study/split.py`. That call shuffles the dataset and cuts off 20%. It is not a stratified sampler. The verified historical counts are train 2,022 and validation 505.

| Class | Historical train | Share of class | Historical validation | Share of class |
|---|---:|---:|---:|---:|
| cardboard | 334 | 82.9% | 69 | 17.1% |
| glass | 399 | 79.6% | 102 | 20.4% |
| metal | 322 | 78.5% | 88 | 21.5% |
| paper | 471 | 79.3% | 123 | 20.7% |
| plastic | 393 | 81.5% | 89 | 18.5% |
| trash | 103 | 75.2% | 34 | 24.8% |

The frozen 2,016/492 split was not drawn again. Training is the deduplicated training list. Validation is the 505-image list with nine copied frames removed, order preserved. Recounted from the frozen files:

| Class | Train | Share of class | Validation | Share of class |
|---|---:|---:|---:|---:|
| cardboard | 323 | 80.1% | 80 | 19.9% |
| glass | 400 | 80.0% | 100 | 20.0% |
| metal | 327 | 80.7% | 78 | 19.3% |
| paper | 471 | 80.8% | 112 | 19.2% |
| plastic | 385 | 80.0% | 96 | 20.0% |
| trash | 110 | 80.9% | 26 | 19.1% |

EXP-001 has no EarlyStopping and no ModelCheckpoint. The saved file is the epoch-10 weights. For seed 42 the highest logged validation accuracy was epoch 9, and the reported score is still epoch 10.

EXP-002 uses one ModelCheckpoint for both phases: `val_accuracy`, mode `max`, `save_best_only`, and an equal value does not replace the file. EarlyStopping uses the same monitor, patience 5, and `restore_best_weights`. Phase 1 learning rate is 1e-3. Phase 2 is 1e-5. The selected epochs are seed 42 phase 1 epoch 5, seed 123 phase 2 global epoch 18, and seed 456 phase 1 epoch 6.

EXP-003 and EXP-004 keep a separate checkpoint for each phase and publish the higher `val_accuracy`. An equal value keeps phase 1. EarlyStopping is a new object each phase, with the same patience and restore rule. Selected epochs: EXP-003 seeds 42, 123, and 456 at global epochs 17, 4, and 13. EXP-004 at global epochs 7, 24, and 12. Each selected epoch is the first maximum in that run's history. The saved evaluation matches that checkpoint. The logged callback accuracy and the later full-pass accuracy differ only in the last digits of the float.

Class weight is null in all twelve configs.

The same 492 images choose the EXP-002, EXP-003, and EXP-004 checkpoints and are the numbers reported for them. Those numbers are validation scores under selection, not an independent test. Keeping this split preserves the comparison and the photograph-level leakage work. A new TrashNet test split would answer a different question and would require a new leakage screen. It was not created.

The twelve evaluation files reproduce the recorded means. Sample standard deviation uses divisor 2.

| Experiment | Accuracy | Macro-F1 |
|---|---|---|
| EXP-001 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 |
| EXP-002 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 |
| EXP-003 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 |
| EXP-004 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 |

## 7. Parent policy

The completed downstream configs load seed 42 only:

- EXP-005 parents: historical EXP-004 `experiments/EXP-004/runs/seed_42/published.keras`.
- EXP-007 parent: EXP-005-weighted seed 42.
- EXP-008 parent: EXP-007-corrected seed 42.
- EXP-009 parent: EXP-008-corrected seed 42.
- EXP-010 members: EXP-005-weighted, EXP-007-corrected, and EXP-008-corrected, all seed 42.
- EXP-006 reevaluates EXP-005-weighted and does not train.
- EXP-012 remains the 505-image seed study. Its scores are not scores on the 492-image split.

Seed 42 is the highest of the three frozen runs only for EXP-001. EXP-002 is highest at seed 123, EXP-003 at seed 456, and EXP-004 at seed 123. Choosing seed 42 continues the existing configs. It is not a choice of the best validation accuracy.

Three seed-matched lineages would avoid picking one validation winner and would multiply the fine-tunes. One precommitted lineage is cheaper and matches the experiments already written, with the limitation that seed differences are then unmeasured downstream. No parent is selected here.

## Decision

GO for keeping the 7,029-row Garbage manifest as an unfrozen proposal.

NO-GO for freezing it, for removing the 1,776 training copies, for relabeling the nine conflicts, for removing the 18 TACO crops, for changing the TrashNet split, for selecting a parent, and for training.
