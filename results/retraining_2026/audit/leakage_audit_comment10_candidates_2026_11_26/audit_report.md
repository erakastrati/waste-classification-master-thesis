# Leakage audit of the category-mapped candidates

Date: 2026-11-26. Detection and reporting only. No image was removed, no manifest was edited, no class weight was calculated, and no training or evaluation was started. The 600-image set was not opened.

Script: `src/data_audit/leakage_audit_comment10_2026_11_26.py`.

Inputs, all verified by recount, symlink target, and SHA-256:

| Set | Images |
|---|---:|
| TACO corrected crops | 3,670 |
| RealWaste | 3,587 |
| Household | 6,000 |
| Garbage v2 originals | 7,463 |
| Frozen TrashNet train | 2,016 |
| Frozen TrashNet validation | 492 |
| TACO source photographs that produced a corrected crop | 1,483 |

`prepare_taco.py` remains `f533a6f626109239…`. Frozen `train.txt` remains `bc768a67584e2be3…`. Frozen `val.txt` remains `4b82f0a68cbe0e30…`. The 18 pending quality crops are still in the TACO candidate. None of them is in an exact-duplicate group.

The frozen split has no shared path and no exact file or decoded-pixel duplicate between its 2,016 training images and its 492 validation images. That does not make it perceptually empty. The nine photographs removed from the old 501-image validation list (`paper68`, `paper89`, `paper349`, `paper53`, `paper306`, `metal394`, `metal11`, `metal141`, `trash130`) are on neither side. `trash131.jpg`, `metal149.jpg`, and `metal9.jpg` are training-only. The previously unresolved glass pairs still cross the split, with SIFT 0, so they stay unresolved as objects and rejected as the same photograph.

## Method

Exact comparison used file SHA-256 and SHA-256 of decoded RGB pixels plus shape. Every file-duplicate group has the same members as a pixel-duplicate group. There is no container-only duplicate.

Perceptual comparison used the repository’s 8-orientation pHash and dHash. Every non-source image, and every TACO source after EXIF display orientation, was compared with every candidate. A pair was retained when the best orientation had pHash or dHash distance at most 12. That search returned 2,587,766 pairs. It is a candidate gate, not a duplicate decision. A negative file hash is not evidence that two images are independent.

Each retained pair then received a best-orientation 32×32 ZNCC:

| Band | Rule | Pairs |
|---|---|---:|
| Confirm screen | distance ≤ 10 and ZNCC ≥ 0.90 | 8,430 |
| Review | distance ≤ 12 and ZNCC ≥ 0.75, outside the confirm screen | 229,780 |
| Below review | hash hit only | 2,349,556 |

SIFT used 400 features, Lowe ratio 0.75, one match per target point, and a similarity RANSAC at 3 pixels. It was run on every confirm-screen pair and every review pair that touches the frozen validation set: 22,008 pairs. Strong means at least 15 inliers. Weak means 8 to 14. The other 216,202 review pairs do not touch validation and were not geometrically verified.

Not covered, and therefore not claimed absent: all-pairs SIFT, perspective changes that are not a rotation or reflection, and a TACO crop that shares only a small region with a validation photo and also misses the hash-12 gate. ImageNet embedding retrieval was not added. The hash search here is exhaustive inside its threshold, rather than a top-5 neighbour list.

## Confirmed validation leakage

Garbage v2 contains 432 images that are byte-identical to 432 frozen validation images, one each. It also contains two paper images that are not byte-identical but are the same photograph:

| Garbage image | Validation image | ZNCC | SIFT |
|---|---|---:|---:|
| `paper_518.jpg` | `paper180.jpg` | 0.991 | 120 |
| `paper_706.jpg` | `paper185.jpg` | 0.995 | 191 |

The proposed list has 434 Garbage paths. `proposed_validation_exclusions.csv` marks every row `applied = no`. The frozen validation files stay where they are. A future EXP-011 training list would omit the 434 Garbage copies.

No exact or geometrically confirmed validation copy was found in TACO crops, TACO source photographs, RealWaste, or Household. Their hash hits against validation have SIFT 0 and are white-background collisions, not the same photograph.

## Exact overlap

| Pair | Exact groups | Meaning |
|---|---:|---|
| Garbage v2 × TrashNet validation | 432 | validation leakage |
| Garbage v2 × TrashNet train | 1,776 | training redundancy, not removed |
| Household × Household | 306 groups, 641 images | within-dataset copies |
| TrashNet train × TrashNet validation | 0 | |
| TACO, RealWaste, Household × validation | 0 | |

Eight of the Household groups, and one Garbage training copy, have two class labels. The Household conflicts are the same product photograph filed under two categories. After the approved map, paper-cup copies collide with plastic-lid copies. The Garbage conflict is `plastic_155.jpg`, byte-identical to training image `glass389.jpg`. These nine are label conflicts. They were not relabelled.

Training-to-training copies are listed and not proposed for automatic removal.

## Same photograph versus similar object

The frozen split still contains the previously rejected similar-product pairs, including `plastic83.jpg` with `plastic90.jpg` and `plastic420.jpg` with `plastic411.jpg`. Geometry fires, and the earlier review found that they are not one photograph. This audit does not convert them into confirmed leakage. The same is true of `glass367.jpg` / `glass395.jpg` and `plastic202.jpg` with `plastic379.jpg` and `plastic395.jpg`.

Five TACO crop pairs come from different image ids and are the same litter photograph: images 1081 with 1110, 1120 with 1159, 1131 with 1157, and 1173 with 1305. One further strong pair, `taco-i0460-a001631` with `taco-i0460-a001635`, is two crops of one source image. Across the 1,478 included source images, 8,769 crop pairs share a source. Only 29 of those pairs have box overlap of at least 0.5. Sharing a source image is not, by itself, a duplicate.

Household has 337 additional strong near-copy pairs beyond the exact groups, and Garbage has 59. Their treatment is a separate redundancy decision.

## Experiments

Verified from run configs, `src/seed_study/protocol.py`, and `results/retraining_2026/experiments/EXP-011/README.md`:

| Experiment | What the files show | Effect of this audit |
|---|---|---|
| EXP-001–004 frozen runs | Train from scratch on the 2,016/492 manifests | No new exact train/validation copy. No retraining follows from this audit. |
| EXP-005 corrected and weighted | Parent is historical EXP-004 `published.keras`; validation file hash is the 501-image list | Superseded if the corrected TACO candidate is adopted. Not because a TACO validation copy was found. |
| EXP-006 | Inference on EXP-005-weighted. It does not train a dataset. | Reevaluation only after a new EXP-005. |
| EXP-007 | Parent is EXP-005-weighted. It trains RealWaste. | Retrain after a new parent, or if the RealWaste candidate replaces the old set. No confirmed validation copy. |
| EXP-008 | Parent is EXP-007. Direct data are TrashNet, TACO, and Household. | Retrain after a new parent or a new Household candidate. No confirmed validation copy. Cross-class Household copies remain unresolved. |
| EXP-009 | Inference-only TTA of EXP-008. | Reevaluation after a new EXP-008. |
| EXP-010 | Equal-weight inference on EXP-005-weighted, EXP-007, and EXP-008. The config records that those three checkpoints are nested. | Reevaluation after those three change. |
| EXP-011 | No corrected run. The historical script loads the Household checkpoint. | Blocked until the 434 Garbage validation copies are removed from its future training list and a clean parent exists. |
| EXP-012 | Seed-study protocol still expects 505 validation images and does not load these four datasets. | Independent of this candidate audit. Not moved onto the 492 split by this work. |

## Decision

NO-GO for training, for freezing a manifest, and for applying the 434 exclusions.

The blocking confirmed result is the 434 Garbage images that copy the frozen validation set. TACO, RealWaste, and Household are clear of confirmed validation copies under this hash-and-geometry screen. Similar-product pairs, the five repeated TACO photographs, Household redundancy, and the nine cross-class copies stay unresolved and stay in the candidates.
