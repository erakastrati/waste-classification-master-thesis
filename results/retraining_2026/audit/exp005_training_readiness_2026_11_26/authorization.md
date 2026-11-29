# EXP-005 training-readiness gate

Date: 2026-11-26. No training, evaluation, manifest freeze, or class-weight calculation was run. The 600-image set was not opened. The frozen TrashNet split and the historical checkpoints were not modified.

## Current state

The five low-texture validation images remain unresolved against TACO. The 5,668-image training manifest is written and verified, with status `freeze_ready_not_frozen`. Both training commands exit before creating a run directory.

## 1. Five low-texture validation images

The images are `cardboard110.jpg`, `paper294.jpg`, `plastic2.jpg`, `plastic59.jpg`, and `plastic150.jpg`. All five remain in the frozen 492-image validation list and in neither training manifest. Each file is 512×384 RGB and has no EXIF tags, so camera, clock, and orientation matching is not available.

| Check | Evidence | Result |
| --- | --- | --- |
| Exact file hash against TACO, RealWaste, Household, and the included Garbage manifest | Preflight and the new manifest builder: 0 shared SHA-256 values with the 492 validation files | No byte copy in the proposed EXP-005 training membership |
| Garbage byte copies | `excluded_validation_copies.csv` | `cardboard110`, `paper294`, `plastic2`, and `plastic59` match four Garbage files. Those four are outside the 5,253-image Garbage candidate. `plastic150` has no row there. |
| Perceptual and geometric screen | `leakage_audit_comment10_candidates_2026_11_26/audit_report.md` | No confirmed validation copy in TACO crops, TACO sources, RealWaste, or Household |
| SIFT, 2,000 features, longest side 768 | `low_keypoint_followup.json` | 0, 1, 0, 3, and 4 keypoints. None reaches the 6-vote gate |
| NCC and template matching, 1,483 sources, 8 orientations, scales 0.30–0.90 | `low_texture_validation_ncc_2026_11_26/summary.json` | 16,336 review pairs and 1,813 strong pairs. No whole-frame score reached 0.90 |
| Visual review of the highest stored score for each image | `visual_review.md` | Each peak is a different scene |

Another similarity search would not be discriminative. These frames have too little stable structure for SIFT, and NCC already assigns high scores to unrelated blank regions. Lowering a threshold adds false matches. Brute-force matching cannot succeed where the images produce fewer than six keypoints. A pass through all 1,483 TACO photographs would still miss a small or recompressed blank crop. No further automated check is proposed.

Residual uncertainty: a TACO crop could still be one of these five photographs if it is smaller than 30% of its source, warped, or reduced below the detail kept at 192 pixels. That possibility is not a confirmed leak. It is a limit of the methods. The affected set is at most these five validation identities, and only if such a crop exists. EXP-005 trains on TrashNet plus TACO, so the open question is TACO, not the four Garbage copies already excluded from the Garbage candidate. Both EXP-005 arms use one training list, so an undetected copy would enter both arms. Downstream runs that keep this validation list inherit the same limit. This is not independent-test contamination of the 600-image set, which remains unused.

Decision for the five images: **NEEDS VERIFICATION**. Accepting this residual limit is the proposed resolution. That acceptance does not relabel the finding as confirmed independence.

## 2. Freeze-ready manifest

`results/retraining_2026/manifests/exp005_proposed_5668_2026_11_26/training_manifest.csv`

| Item | Value |
| --- | --- |
| Status | `freeze_ready_not_frozen` |
| Rows | 5,668 |
| TrashNet training | 2,016, file hash `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| TACO | 3,652, manifest hash `4b98e1019a069f16a952c9bb1f5efe4a38e0479040e62173b560f551cb9b8553` |
| Validation | 492, file hash `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| Membership hash | `3fd11e9b382cddc701315a4130dccbf9d869a1c53079682c42c6ef0117f14e7f` |
| Manifest hash | `c28dce98b40b405ea0c86420884bc06ceefb44926dbc184658f3821808fb2e6c` |
| Class order | cardboard, glass, metal, paper, plastic, trash |
| Counts | 595, 566, 789, 677, 2,405, 636 |
| Validation-byte overlap | 0 |
| First-epoch shuffle hash | `6862da5e7da26ef70975aa3886946195129e60a0e13622677b7e6476a958c64d` |

The loader order is the frozen `train.txt` order followed by the TACO candidate order. Every TACO file hash matches its candidate manifest. The 18 excluded TACO crops and the confirmed Garbage exclusions remain outside this membership. The file is writable and is not a freeze.

## 3. Class-weight protocol

The two arms are `experiments/EXP-005-proposed-2026_11_26/unweighted/seed_42` and `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42`. Neither directory exists.

Both arms load `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras`, SHA-256 `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926`, with `compile=False`. Each then creates a new Adam optimizer at `1e-5`, beta1 0.9, beta2 0.999, epsilon `1e-7`, amsgrad off, starting at iteration 0. Seed 42 is set before the load. The shuffle is `random.Random(42)` over the full manifest and does not receive the arm name. Validation stays in `val.txt` order. Augmentation is the serialized parent stack. The base, including all 49 batch-normalization layers, is frozen. EarlyStopping and ModelCheckpoint both watch `val_accuracy`; patience is 5; an equal accuracy does not replace `best.keras`.

The weighted arm passes `N / (6 × n_c)` to `model.fit`. The unweighted arm passes no class weight. Validation loss and metrics stay unweighted in both. `class_weight_values()` currently raises before the division. After a freeze, the record must contain the six counts, the manifest hash, and `repr` of each Python float.

The later files are history, `val_predictions.csv` in validation order with six probabilities, accuracy, macro-precision, macro-recall, macro-F1, six-class precision, recall, and F1, both confusion matrices, absolute differences, and the trash row. `compare.py` computes an exact two-sided McNemar test on discordant predictions. It now reports that both prediction files are absent. One seed does not estimate seed variability, and these 492 images also select the checkpoints.

## 4. Downstream policy

The proposed continuation is the weighted arm. The unweighted arm is the ablation. Validation accuracy does not choose between them. The proposed file, which does not exist yet, is `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras`.

Current code, unchanged:

| Experiment | What it loads now |
| --- | --- |
| EXP-006 `evaluate.py` | Historical EXP-004 `experiments/EXP-004/runs/seed_42/published.keras` |
| EXP-006 `evaluate_weighted.py` | `experiments/EXP-005-weighted/runs/seed_42/best.keras` |
| EXP-007 | The same historical weighted checkpoint |
| EXP-008 | `experiments/EXP-007-corrected/runs/seed_42/best.keras` |
| EXP-009 | `experiments/EXP-008-corrected/runs/seed_42/best.keras`, inference on the 501-image list |
| EXP-010 | The historical EXP-005-weighted, EXP-007, and EXP-008 checkpoints |
| EXP-011 | No clean parent. The refusal path names `results/efficientnet_garbage/efficientnet_garbage.keras` |

None of those paths was retargeted.

## 5. Configuration

The isolated trainer reads the 492-image validation manifest and the 3,652-image TACO candidate. The parent load, head size of 164,742 parameters, and augmentation factors come from the passed preflight. Serialized `RandomContrast` has factor `[0, 0.2]`, value range `[0, 255]`, and seed 42. It stands before EfficientNetB0. The installed constructor `RandomContrast(0.2)` stores the same factor `(0, 0.2)`. The sampling interval in `get_random_transformation` is `[1.0 - lower, 1.0 + upper]`, here `[1.0, 1.2)`. That is 0% to +20%. The thesis sentence that says ±20% needs a text correction. The layer stays as stored. The installed docstring says a single float sets the two bounds equal; `_set_factor` in this environment sets the lower bound to 0.

The only `2827` and 501-image hash in the new package are sentinels checked against the untouched `src/exp005/protocol.py`. They are not loader inputs. The three EXP-004 seed checkpoints remain the hashes recorded in the preflight.

## 6. Cost

Historical file timestamps on this machine, including the final evaluation write:

| Run | Images | Epochs | Span |
| --- | ---: | ---: | --- |
| EXP-005-weighted | 4,843 | 6 | 24 min 48 s |
| EXP-005-corrected | 4,843 | 6 | 25 min 47 s |
| EXP-005 | 5,617 | 6 | 31 min 33 s |

The closest run used 176 steps. The proposed run uses 178. Scaled to 15 epochs, one arm is about 80 minutes and both arms, run one after the other, are about 2 hours 40 minutes. All three historical TACO runs stopped at epoch 6. If that happens again, both arms are about 65 minutes. Early stopping is not assumed.

## Commands

Not run beyond the refusal check:

```
./venv/bin/python -m src.exp005_proposed_2026_11_26.train --arm unweighted
./venv/bin/python -m src.exp005_proposed_2026_11_26.train --arm weighted
```

Both exit before fitting. The comparison command reports that the prediction files are absent:

```
./venv/bin/python -m src.exp005_proposed_2026_11_26.compare
```

## Decisions

| Requirement | Decision |
| --- | --- |
| Five low-texture images | **NEEDS VERIFICATION** |
| Freeze-ready 5,668-image manifest | **GO** as an unfrozen file |
| Freeze the manifest | **NO-GO** until the five-image limit is explicitly accepted |
| Calculate class weights | **NO-GO** until that freeze |
| Weighted arm as the later parent | Proposed. **NO-GO** to activate |
| Training and evaluation | **NO-GO** |
| Historical artifacts and the frozen split | **GO**, preserved |
| RandomContrast thesis wording | Text correction required. The layer is unchanged |

## Next action

Explicit approval to accept the residual five-image limit, freeze this manifest, and calculate the six weights. Training remains a separate authorization.

## Retraining impact

None in this step.
