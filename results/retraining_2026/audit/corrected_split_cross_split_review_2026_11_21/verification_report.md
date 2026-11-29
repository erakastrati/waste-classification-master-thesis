# Corrected TrashNet split — cross-split perceptual review

Read-only. No manifest, image, checkpoint, prediction file, or registry entry was changed. No model was trained or run. The 600-image set was not opened. The split correction below is a proposal, not an applied change.

## Decision

**NEEDS VERIFICATION** for implementing a split correction.

The 45-pair review confirms six same-photograph groups across the corrected split. Eight glass pairs remain unresolved, and the historical hash search does not cover rotated copies. Removing the six confirmed validation images now would leave that unfinished screen in the next manifest.

## Inputs

| Input | SHA-256 |
|---|---|
| Corrected train manifest, 2,016 paths | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Corrected validation manifest, 501 paths | `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` |
| Historical candidate table | `ae3db88602d596138940d49d15ffaa46a7ab0c184a2f559bc501d92c2c9ccf1e` |
| This pair register | `9fca9ebf7e1180651cc32fcb94a7f53fc6fa6566231baed9167de25da1db219e` |

Path overlap of the corrected manifests is 0. File SHA-256 overlap is 0. None of the 45 pairs is byte-identical.

## Method

The 45 pairs are the rows in `supplementary_trashnet_candidates.csv` with `compared_with = trashnet`, automatic verdict `confirmed`, both files on the same side of the historical shuffled split, and one file in the corrected training manifest and the other in the corrected validation manifest. Regeneration returned 45.

Measurement reused `src/data_audit/check_duplicates.py`: identity and eight-orientation 32×32 ZNCC, and SIFT with 400 features, Lowe ratio 0.75, one match per target keypoint, RANSAC similarity, 3-pixel threshold, scale 0.15–6. An automatic confirm still required min(pHash, dHash) ≤ 4, ZNCC ≥ 0.98, and at least 15 SIFT inliers. A pair was rejected when the photographs were visibly different. Similar glassware with no geometric match stayed unresolved. The two paper pairs confirmed in the EXP-011 review were kept.

## Results for the 45 pairs

| Training | Class | Validation | Class | pHash | dHash | ZNCC | SIFT | Decision |
|---|---|---|---|---:|---:|---:|---:|---|
| `glass187.jpg` | glass | `cardboard2.jpg` | cardboard | 20 | 9 | 0.9084 | 0 | REJECTED |
| `glass188.jpg` | glass | `cardboard2.jpg` | cardboard | 28 | 7 | 0.9143 | 0 | REJECTED |
| `trash3.jpg` | trash | `cardboard2.jpg` | cardboard | 36 | 10 | 0.9070 | 0 | REJECTED |
| `cardboard235.jpg` | cardboard | `paper444.jpg` | paper | 32 | 8 | 0.9034 | 0 | REJECTED |
| `cardboard83.jpg` | cardboard | `paper444.jpg` | paper | 26 | 2 | 0.9519 | 0 | REJECTED |
| `glass187.jpg` | glass | `glass12.jpg` | glass | 18 | 7 | 0.9250 | 0 | UNRESOLVED |
| `glass13.jpg` | glass | `glass4.jpg` | glass | 14 | 7 | 0.9048 | 0 | UNRESOLVED |
| `glass14.jpg` | glass | `glass4.jpg` | glass | 24 | 8 | 0.9277 | 0 | UNRESOLVED |
| `glass180.jpg` | glass | `glass191.jpg` | glass | 22 | 8 | 0.9131 | 0 | UNRESOLVED |
| `glass187.jpg` | glass | `glass191.jpg` | glass | 10 | 10 | 0.9334 | 0 | UNRESOLVED |
| `glass187.jpg` | glass | `glass4.jpg` | glass | 24 | 9 | 0.9091 | 0 | UNRESOLVED |
| `glass188.jpg` | glass | `glass4.jpg` | glass | 20 | 9 | 0.9078 | 0 | UNRESOLVED |
| `glass304.jpg` | glass | `glass404.jpg` | glass | 22 | 4 | 0.9208 | 0 | REJECTED |
| `glass5.jpg` | glass | `glass4.jpg` | glass | 28 | 7 | 0.9031 | 0 | UNRESOLVED |
| `metal221.jpg` | metal | `metal11.jpg` | metal | 6 | 7 | 0.9436 | 202 | CONFIRMED |
| `metal76.jpg` | metal | `metal394.jpg` | metal | 6 | 0 | 0.9929 | 87 | CONFIRMED |
| `paper110.jpg` | paper | `paper347.jpg` | paper | 30 | 7 | 0.9526 | 0 | REJECTED |
| `paper110.jpg` | paper | `paper50.jpg` | paper | 26 | 0 | 0.9295 | 0 | REJECTED |
| `paper116.jpg` | paper | `paper220.jpg` | paper | 22 | 8 | 0.9530 | 0 | REJECTED |
| `paper118.jpg` | paper | `paper444.jpg` | paper | 30 | 7 | 0.9104 | 0 | REJECTED |
| `paper203.jpg` | paper | `paper71.jpg` | paper | 18 | 10 | 0.9037 | 0 | REJECTED |
| `paper204.jpg` | paper | `paper444.jpg` | paper | 24 | 4 | 0.9658 | 0 | REJECTED |
| `paper438.jpg` | paper | `paper220.jpg` | paper | 24 | 8 | 0.9374 | 0 | REJECTED |
| `paper498.jpg` | paper | `paper228.jpg` | paper | 28 | 10 | 0.9421 | 0 | REJECTED |
| `paper239.jpg` | paper | `paper444.jpg` | paper | 20 | 4 | 0.9711 | 0 | REJECTED |
| `paper239.jpg` | paper | `plastic2.jpg` | plastic | 28 | 6 | 0.9200 | 0 | REJECTED |
| `paper246.jpg` | paper | `paper349.jpg` | paper | 2 | 2 | 0.9939 | 193 | CONFIRMED |
| `paper54.jpg` | paper | `paper277.jpg` | paper | 28 | 0 | 0.9484 | 0 | REJECTED |
| `paper557.jpg` | paper | `paper277.jpg` | paper | 22 | 1 | 0.9140 | 0 | REJECTED |
| `paper87.jpg` | paper | `paper277.jpg` | paper | 28 | 8 | 0.9192 | 0 | REJECTED |
| `paper314.jpg` | paper | `paper53.jpg` | paper | 2 | 4 | 0.9738 | 164 | CONFIRMED |
| `paper317.jpg` | paper | `paper444.jpg` | paper | 30 | 6 | 0.9563 | 0 | REJECTED |
| `paper373.jpg` | paper | `paper444.jpg` | paper | 34 | 4 | 0.9523 | 0 | REJECTED |
| `paper385.jpg` | paper | `paper493.jpg` | paper | 34 | 2 | 0.9504 | 0 | REJECTED |
| `paper385.jpg` | paper | `paper50.jpg` | paper | 30 | 0 | 0.9018 | 0 | REJECTED |
| `paper498.jpg` | paper | `paper444.jpg` | paper | 20 | 4 | 0.9611 | 0 | REJECTED |
| `paper500.jpg` | paper | `paper444.jpg` | paper | 30 | 7 | 0.9129 | 0 | REJECTED |
| `paper456.jpg` | paper | `paper71.jpg` | paper | 22 | 8 | 0.9037 | 0 | REJECTED |
| `paper474.jpg` | paper | `paper89.jpg` | paper | 2 | 6 | 0.9537 | 239 | CONFIRMED |
| `paper477.jpg` | paper | `paper493.jpg` | paper | 34 | 8 | 0.9292 | 0 | REJECTED |
| `paper477.jpg` | paper | `paper50.jpg` | paper | 32 | 6 | 0.9486 | 0 | REJECTED |
| `plastic367.jpg` | plastic | `paper493.jpg` | paper | 28 | 6 | 0.9104 | 0 | REJECTED |
| `plastic438.jpg` | plastic | `paper50.jpg` | paper | 30 | 8 | 0.9106 | 0 | REJECTED |
| `paper74.jpg` | paper | `paper68.jpg` | paper | 4 | 6 | 0.9749 | 201 | CONFIRMED |
| `plastic102.jpg` | plastic | `plastic52.jpg` | plastic | 24 | 7 | 0.9148 | 0 | REJECTED |

Counts: **6 confirmed, 31 rejected, 8 unresolved.**

The six confirmed pairs are six disjoint photographs, 12 files:

| Group | Keep in a future training list | Omit from validation |
|---|---|---|
| Flyer | `paper74.jpg` | `paper68.jpg` |
| Menu page | `paper474.jpg` | `paper89.jpg` |
| DIRECTV flyer | `paper246.jpg` | `paper349.jpg` |
| Book page | `paper314.jpg` | `paper53.jpg` |
| Can interior | `metal76.jpg` | `metal394.jpg` |
| Chipotle lid | `metal221.jpg` | `metal11.jpg` |

`metal221.jpg` misses the strict 0.98 thumbnail bar. Confirmation uses the published hash-and-ZNCC rule, 202 SIFT inliers, and the same lid in the same frame.

The eight unresolved pairs are one connected cluster of nine glass images: `glass4`, `glass5`, `glass12`, `glass13`, `glass14`, `glass180`, `glass187`, `glass188`, and `glass191`. They are different viewpoints of similar clear glassware. They are not a confirmed same-photograph group.

## Coverage

The historical TrashNet search stored every identity-orientation pair with pHash or dHash ≤ 12 and ZNCC ≥ 0.75, not only the nearest neighbor. It did not test flips or rotations. Same-side historical pairs were excluded from the 139-pair human review. That exclusion is exactly why these 45 reached the corrected split unreviewed.

A fresh identity-orientation screen of the corrected 2,016-by-501 boundary found 48 further automatic confirmed pairs. All 48 are already in the 139-pair register as `unrelated`. The identity screen does not add an unreviewed confirmed pair beyond the 45.

An eight-orientation dHash nearest-neighbor pass is a different matter. 176 validation images have a training neighbor at distance 8 or below. Thirteen of those neighbors are not the identity orientation and have distance 4 or below. Two of the closest were inspected and are different photographs: `cardboard305.jpg` against `paper204.jpg`, and `cardboard110.jpg` against `cardboard230.jpg`. `trash130.jpg` against `trash131.jpg` has horizontal-flip dHash 3. That pair was already unresolved in the Garbage review: the same toothpaste tube at two distances, and `trash131.jpg` is byte-identical to `trash_397.jpg`. The other rotated neighbors were not measured with SIFT.

Reviewing the 45 does not prove that the corrected split has no further same-photograph leakage. The defensible next screen is every corrected train/validation pair whose minimum distance over the eight orientations is ≤ 10, scored with the same ZNCC and SIFT rule, then visual review of every pair that is not rejected by both ZNCC < 0.75 and SIFT < 8. That screen was not run here.

## Garbage v2, kept separate

The four newly confirmed validation images are already exact Garbage copies, so they are inside the existing 449 validation exclusions:

| Validation image | Exact Garbage file |
|---|---|
| `paper349.jpg` | `paper_1200.jpg` |
| `paper53.jpg` | `paper_658.jpg` |
| `metal394.jpg` | `metal_116.jpg` |
| `metal11.jpg` | `metal_154.jpg` |

`metal76.jpg` and `metal221.jpg` are exact Garbage copies on the training side and are already inside the 1,776 training-copy exclusions. `paper74.jpg` and `paper474.jpg` are the same kind of training copy. `paper246.jpg` and `paper314.jpg` are not exact Garbage copies. These relations do not add a new count on top of 449 or 1,776. The 5,238-file folder was not changed and is not frozen.

`trash130.jpg` and the three `glass2.jpg` Garbage candidates remain the unresolved Garbage-side relationships. They are not members of the 45.

## Proposed correction, not applied

For each confirmed group, omit the validation file and keep the training file. Do not move the validation file into training. Do not redraw `random.Random(42)`. Do not apply this while the glass cluster or the rotated-hash band is open.

If only these six omissions were later applied, validation would become 495 images: paper 113 instead of 117, metal 79 instead of 81. Training would stay 2,016. The six-class mapping would not change. The 20% stratification would no longer be exact for paper and metal.

| Experiment | Effect of a later omission | What would be required |
|---|---|---|
| EXP-001, EXP-002, EXP-003, all corrected seeds | Trained and selected on the 501-image list, including the six validation photographs. | Retrain if the published checkpoint must be selected without them. Otherwise document the six images and keep the official 501-image tables. |
| EXP-004 seed 42, and seeds 123 and 456 | Same direct exposure. Seed 42 is the parent of EXP-005. | Retrain seed 42 before any descendant that must inherit clean weights. |
| EXP-005-corrected, EXP-005-weighted, EXP-005-control | Direct TrashNet exposure plus inherited EXP-004 weights. Checkpoint selected on the 501. | Retrain the accepted arm, EXP-005-weighted, after EXP-004. |
| EXP-006 | No training. Scores the same 501. | Rescore only after a replaced parent. |
| EXP-007 | Trained on the 2,016 plus RealWaste. Parent is EXP-005-weighted. | Retrain after the new EXP-005-weighted checkpoint. |
| EXP-008 | Trained on the 2,016 plus Household. Parent is EXP-007. | Retrain after the new EXP-007 checkpoint. |
| EXP-009 and EXP-010 | No training. | Rescore only after EXP-008 is replaced. |
| EXP-011 | Would replay the 2,016, including all six training photographs, and validate on the six matching photographs. | Do not freeze or train. The Garbage folder already excludes the exact copies named above. |
| Table 19 | Official cells stay the record of the 501-image runs. | A 495-image number is a different evaluation and does not replace those cells. |

A diagnostic drop of only the two previously confirmed paper images was already computed. Dropping all six would again change the denominator. It would not show whether EarlyStopping would have chosen another epoch. Paired tests change only where a model disagrees on one of the six images. That disagreement was not recomputed in this review.

## Protocol record

- Current state: six confirmed same-photograph groups cross the pinned 2,016/501 split. Thirty-one of the 45 pairs are different photographs. Eight glass pairs and the rotated-hash band remain open.
- Relevant requirements: protocol sections 2.A, 2.B, and 8. Identity is the photograph, not the filename or the file hash. Confirmed leakage blocks the next training run. Unresolved pairs stay unresolved.
- Risk: applying a six-file omission now would create another manifest that still has an unfinished near-duplicate screen. Starting EXP-011 on the current manifests would train and validate on the six photographs.
- Evidence: `pair_register.json` and the contact sheets in this directory. The EXP-004 register and the EXP-011 candidate report were not overwritten.
- Decision: **NEEDS VERIFICATION**.
- Next action: stop. The next authorized step is the eight-orientation screen of the corrected boundary, together with a decision on the nine-image glass cluster.
- Retraining impact: not determined. The six groups define who would have to be retrained if a clean checkpoint is required. They do not, by themselves, authorize that retraining while the remaining screen is open.
