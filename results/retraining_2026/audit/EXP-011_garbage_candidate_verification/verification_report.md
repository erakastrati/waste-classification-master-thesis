# EXP-011 verification of 40 Garbage v2 candidates

No source image, manifest, exclusion decision, or provisional file was modified. No model was trained or run. The 600-image set was not opened. No training manifest was frozen.

## Decision

**NEEDS VERIFICATION** for dataset preparation.

Two of the 40 nearest pairs are the same photograph, and both Garbage files are byte-identical to images that remain in the approved TrashNet training manifest. One nearest pair, and three additional pairs for the same validation image, stay unresolved. Reviewing the nearest Garbage file does not finish the leakage audit.

## Frozen inputs

| Input | Identity |
|---|---|
| Train manifest, 2,016 paths | SHA-256 `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Validation manifest, 501 paths | SHA-256 `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` |
| Manifest overlap | 0 |
| Garbage v2 original | 12,259 files, inventory SHA-256 `49b645b5b042c2aef0848010dd8f49aaeedeab29247b187c140a42e9c5c7bf89` |
| Provisional folder `data/comment10_corrected/garbage_v2` | 5,238 files, inventory SHA-256 `8963c0e1aab64ce5bb52182b7be848dbd36f2b32d371274ea4e445e0f20174ac` |
| Historical 11-pair measurements | SHA-256 `c0a38217905a21a0e82a657f66e3a4c6e66555eb9dbf7197acbe69762cc36b6b` |
| Historical 11-pair report | SHA-256 `073d5da1d1c8da981ae066790b8db855a15238709cd7d749b781f0933533d2de` |
| This measurement file | SHA-256 `341f35494766ee9189c95fc9868949b07c00d7dd19a2bae745b0dad78c476e0f` |

The 438 exact validation copies, 11 previously confirmed same-source pairs, and 1,776 exact training copies were recomputed from file SHA-256. The only class-label conflict remains `data/trashNet-dataset/glass/glass389.jpg` and `data/garbage-v2/original/plastic/plastic_155.jpg`. No Garbage file matches both manifests. The 5,238-file folder contains no exact copy of either manifest, and it does not contain the 11 previously confirmed same-source files. Its class counts remain cardboard 1,024, glass 1,367, metal 532, paper 767, plastic 1,146, trash 402.

## Method

The 40 images are the non-exact validation images whose nearest untransformed Garbage file has bilinear 9×8 dHash distance 3 through 8, after testing eight orientations of the validation image. That regeneration returned 40 images, with class counts cardboard 1, glass 17, metal 2, paper 5, plastic 3, trash 12.

Measurement used the published functions in `src/data_audit/check_duplicates.py`:

- 32×32 Lanczos thumbnail ZNCC, best of eight Garbage orientations.
- pHash and dHash on that same orientation.
- SIFT with 400 features, Lowe ratio 0.75, one match per target keypoint, RANSAC similarity, 3-pixel threshold, scale restricted to 0.15–6.
- A Lanczos resize of the aligned Garbage image to the validation size, recorded as evidence and not used as a new cutoff.

The numeric rule was fixed from the published constants before the pairs were scored:

- Confirm only a byte-identical pair, or a pair with min(pHash, dHash) ≤ 4, 32×32 ZNCC ≥ 0.98, and at least 15 SIFT inliers.
- Reject only when 32×32 ZNCC is below 0.75 and SIFT inliers are below 8.
- Every other numeric result stays unresolved.

Those cutoffs were not changed after the measurements. A dHash distance alone did not decide any pair. A SIFT count of 0 can also mean fewer than six ratio-test matches, so it is not by itself evidence that two images differ.

Visual inspection was then applied to every pair the numeric rule left unresolved, and to the nearest rejected pair whose thumbnail ZNCC was just below 0.75. Confirmation after that inspection required the published hash-and-ZNCC verdict (`min(pHash, dHash) ≤ 10` and ZNCC ≥ 0.90), at least 15 SIFT inliers, and the same photograph. A visually different object was rejected. A same object in a different capture stayed unresolved.

## The 40 nearest decisions

Final nearest counts: 2 confirmed, 37 rejected, 1 unresolved.

| Validation | Class | Garbage | Class | Selection dHash | pHash | dHash | ZNCC 32 | Full ZNCC | SIFT | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `cardboard206.jpg` | cardboard | `clothes_1153.jpg` | clothes | 6 | 26 | 14 | 0.5717 | 0.4994 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass112.jpg` | glass | `paper_833.jpg` | paper | 7 | 30 | 24 | 0.4935 | 0.4026 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass131.jpg` | glass | `clothes_1394.jpg` | clothes | 8 | 28 | 27 | 0.4938 | 0.4375 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass2.jpg` | glass | `glass_212.jpg` | glass | 4 | 34 | 17 | 0.4770 | 0.4392 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass212.jpg` | glass | `glass_212.jpg` | glass | 3 | 28 | 27 | 0.6228 | 0.5703 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass221.jpg` | glass | `metal_113.jpg` | metal | 8 | 28 | 25 | 0.3439 | 0.3086 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass233.jpg` | glass | `glass_530.jpg` | glass | 3 | 28 | 33 | 0.3560 | 0.3358 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass235.jpg` | glass | `clothes_967.jpg` | clothes | 6 | 26 | 20 | 0.2562 | 0.2369 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass270.jpg` | glass | `biological_507.jpg` | biological | 4 | 24 | 15 | 0.5711 | 0.5001 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass306.jpg` | glass | `glass_1083.jpg` | glass | 7 | 20 | 22 | 0.5875 | 0.5747 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass371.jpg` | glass | `clothes_1192.jpg` | clothes | 5 | 18 | 13 | 0.5709 | 0.5414 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass411.jpg` | glass | `battery_538.jpg` | battery | 5 | 18 | 17 | 0.5694 | 0.5359 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass424.jpg` | glass | `paper_1042.jpg` | paper | 6 | 26 | 9 | 0.6032 | 0.5521 | 2 | REJECTED_DIFFERENT_IMAGE |
| `glass43.jpg` | glass | `battery_488.jpg` | battery | 5 | 32 | 19 | 0.5117 | 0.4671 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass44.jpg` | glass | `paper_1042.jpg` | paper | 7 | 30 | 27 | 0.6239 | 0.5683 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass441.jpg` | glass | `clothes_511.jpg` | clothes | 6 | 32 | 24 | 0.0622 | 0.0552 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass45.jpg` | glass | `battery_302.jpg` | battery | 5 | 32 | 31 | 0.4973 | 0.4740 | 0 | REJECTED_DIFFERENT_IMAGE |
| `glass58.jpg` | glass | `cardboard_159.jpg` | cardboard | 6 | 28 | 14 | 0.4049 | 0.3470 | 0 | REJECTED_DIFFERENT_IMAGE |
| `metal410.jpg` | metal | `cardboard_1164.jpg` | cardboard | 8 | 32 | 12 | 0.3476 | 0.3120 | 0 | REJECTED_DIFFERENT_IMAGE |
| `metal79.jpg` | metal | `plastic_111.jpg` | plastic | 7 | 36 | 38 | 0.5702 | 0.5512 | 0 | REJECTED_DIFFERENT_IMAGE |
| `paper122.jpg` | paper | `battery_427.jpg` | battery | 3 | 22 | 29 | 0.4351 | 0.3883 | 0 | REJECTED_DIFFERENT_IMAGE |
| `paper590.jpg` | paper | `glass_142.jpg` | glass | 8 | 18 | 15 | 0.3889 | 0.3277 | 0 | REJECTED_DIFFERENT_IMAGE |
| `paper591.jpg` | paper | `cardboard_201.jpg` | cardboard | 8 | 26 | 21 | 0.3139 | 0.2669 | 2 | REJECTED_DIFFERENT_IMAGE |
| `paper68.jpg` | paper | `paper_244.jpg` | paper | 5 | 4 | 6 | 0.9749 | 0.8218 | 201 | CONFIRMED_SAME_SOURCE |
| `paper89.jpg` | paper | `paper_1128.jpg` | paper | 7 | 2 | 6 | 0.9537 | 0.8641 | 239 | CONFIRMED_SAME_SOURCE |
| `plastic150.jpg` | plastic | `glass_985.jpg` | glass | 3 | 28 | 11 | 0.5739 | 0.5429 | 0 | REJECTED_DIFFERENT_IMAGE |
| `plastic273.jpg` | plastic | `paper_157.jpg` | paper | 6 | 28 | 12 | 0.4187 | 0.3797 | 0 | REJECTED_DIFFERENT_IMAGE |
| `plastic456.jpg` | plastic | `metal_325.jpg` | metal | 6 | 28 | 13 | 0.5364 | 0.4839 | 2 | REJECTED_DIFFERENT_IMAGE |
| `trash104.jpg` | trash | `metal_592.jpg` | metal | 5 | 30 | 27 | 0.7336 | 0.7158 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash106.jpg` | trash | `metal_648.jpg` | metal | 4 | 30 | 24 | 0.6935 | 0.6669 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash109.jpg` | trash | `cardboard_670.jpg` | cardboard | 4 | 22 | 32 | 0.7512 | 0.6585 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash121.jpg` | trash | `paper_105.jpg` | paper | 7 | 24 | 15 | 0.3933 | 0.3248 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash122.jpg` | trash | `clothes_600.jpg` | clothes | 8 | 30 | 15 | 0.2740 | 0.2387 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash130.jpg` | trash | `trash_397.jpg` | trash | 5 | 22 | 10 | 0.6841 | 0.5914 | 10 | UNRESOLVED_REQUIRES_MANUAL_REVIEW |
| `trash23.jpg` | trash | `paper_123.jpg` | paper | 8 | 24 | 32 | 0.5290 | 0.4921 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash4.jpg` | trash | `cardboard_51.jpg` | cardboard | 6 | 32 | 35 | 0.4861 | 0.4696 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash56.jpg` | trash | `metal_644.jpg` | metal | 5 | 28 | 22 | 0.6466 | 0.6149 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash58.jpg` | trash | `cardboard_159.jpg` | cardboard | 8 | 26 | 14 | 0.3588 | 0.3001 | 2 | REJECTED_DIFFERENT_IMAGE |
| `trash73.jpg` | trash | `cardboard_1076.jpg` | cardboard | 7 | 24 | 16 | 0.2912 | 0.2201 | 0 | REJECTED_DIFFERENT_IMAGE |
| `trash99.jpg` | trash | `glass_439.jpg` | glass | 5 | 30 | 19 | 0.5770 | 0.5331 | 2 | REJECTED_DIFFERENT_IMAGE |

Pair-level SHA-256 values, sizes, orientations, keypoint counts, and resize differences are in `pair_measurements.json`.

`paper68.jpg` and `paper_244.jpg` are the same flyer. `paper89.jpg` and `paper_1128.jpg` are the same menu page. Both miss the stricter 0.98 thumbnail bar, at 0.9749 and 0.9537, and their full-resolution ZNCC values are 0.8218 and 0.8641. Confirmation uses the published confirm verdict, SIFT counts of 201 and 239, and visual identity. The numeric rule alone had left both unresolved.

`trash109.jpg` is a snack bag and `cardboard_670.jpg` is a cardboard scrap. The thumbnail score of 0.7512 had kept the numeric result unresolved. Visual review rejects it.

`trash130.jpg` and `trash_397.jpg` show the same toothpaste tube from two distances. SIFT has 10 inliers. That pair stays unresolved.

## Train/validation photographs found through these pairs

| Validation image | Garbage file | Byte-identical training image | Status |
|---|---|---|---|
| `paper/paper68.jpg` | `paper/paper_244.jpg` | `paper/paper74.jpg` | CONFIRMED_SAME_SOURCE |
| `paper/paper89.jpg` | `paper/paper_1128.jpg` | `paper/paper474.jpg` | CONFIRMED_SAME_SOURCE |
| `trash/trash130.jpg` | `trash/trash_397.jpg` | `trash/trash131.jpg` | UNRESOLVED |
| `glass/glass2.jpg` | `glass/glass_1343.jpg` | `glass/glass183.jpg` | UNRESOLVED, additional candidate |
| `trash/trash109.jpg` | `cardboard/cardboard_670.jpg` | `cardboard/cardboard152.jpg` | REJECTED, different object |

The two confirmed Garbage files are already absent from the 5,238-file folder because they are exact training duplicates. Confirming them adds no further Garbage exclusion. It does show that the approved 2,016/501 split still contains two pairs of the same photograph. The manifests were not changed.

## Additional candidates

Nearest-file review is not sufficient. All 40 validation images have at least one other Garbage file at bilinear dHash 12 or below. The largest such neighborhood has 1,035 files. The top five files in each neighborhood were measured: 160 additional pairs. Across all 200 measured pairs, the final counts are 2 confirmed, 194 rejected, and 4 unresolved.

The three unresolved additional pairs are `glass2.jpg` against `glass_1013.jpg`, `glass_1343.jpg`, and `glass_1557.jpg`. They are similar glassware from other viewpoints. `glass_1343.jpg` meets the published thumbnail confirm screen, has 0 SIFT inliers, and is byte-identical to training image `glass183.jpg`. It was not accepted as the same photograph.

`plastic150.jpg` has only 4 SIFT keypoints, so geometry could not be estimated for its additional candidates. Visual review shows different objects. Other visually checked additional pairs, including `glass58.jpg` against `glass_1696.jpg` and `trash121.jpg` against `paper_68.jpg`, are different objects.

Embedding search and exhaustive SIFT against all 12,259 Garbage files were not run. This review does not complete the validation leakage audit.

## Provisional dataset

The documented exclusion policy is the six named classes, minus 449 confirmed validation exclusions, minus 1,776 exact training duplicates: 7,463 − 449 − 1,776 = 5,238. The folder agrees with that policy and with the class counts above. The 449 and 1,776 sets do not share a manifest path.

Additional Garbage exclusions implied by the two new confirmations: 0. Both files are already outside the folder. Provisional counts therefore stay:

| Class | Count |
|---|---:|
| cardboard | 1,024 |
| glass | 1,367 |
| metal | 532 |
| paper | 767 |
| plastic | 1,146 |
| trash | 402 |
| Total | 5,238 |

No combined training manifest or class weights are frozen.

## Requirements still open

| Requirement | State |
|---|---|
| Train/validation separation | Open. Two confirmed same-photograph pairs cross the approved split, and two further train-linked pairs are unresolved. |
| Cross-dataset leakage | Open. The 449 exclusions stand. The 40-candidate review is not a complete Garbage screen. |
| Near-duplicate uncertainty | Open. One nearest pair and three additional pairs remain unresolved. |
| Dataset provenance | Open. The 5,238-file folder matches the recorded exact-hash policy and was not modified. |
| Class mapping | Open. The one conflict remains `glass389.jpg` with `plastic_155.jpg`. The TrashNet label was not changed. |
| Training-to-training duplicates | Open. The 1,776 exact copies were reconciled and were not re-audited perceptually. |
| Class imbalance and weighting | Open. Weights were not calculated for a new manifest. |
| Final 600-image independence | Open. That directory was not opened. |
| Comment 10 | Open. |
| Comment 24 | Open. |

## Limitations

The candidate list uses bilinear dHash of the validation image against the original Garbage orientation. The recorded pHash and dHash use Lanczos thumbnails on the best ZNCC orientation, so the two distances can differ. The screen does not prove the absence of a rotated, cropped, or semantic duplicate outside the measured top five. Thumbnail correlation can be high for different objects with a similar layout, as with `trash109.jpg`. Full-resolution correlation can be lower than the thumbnail score for the same photograph, as with the two confirmed paper pairs.

## Protocol record

- Current state: 40 nearest pairs measured. Two confirmed same-source pairs link validation images to training images. One nearest pair remains unresolved. The 5,238-file folder is unchanged.
- Relevant requirements: protocol sections 2.A, 2.B, and 8. A near-duplicate that cannot be resolved stays flagged. Confirmed validation leakage must stay out of fine-tuning data. Zero confirmed train/validation leakage is required before training.
- Risk: training on the current 2,016-image manifest would train on `paper74.jpg` and `paper474.jpg` while validating on the same photographs. Removing files now would change an approved manifest without a separate decision.
- Evidence: `pair_measurements.json` and this report. Historical 11-pair evidence was not overwritten.
- Decision: **NEEDS VERIFICATION**.
- Next action: stop. A later authorization is required before any manifest edit, any broader candidate screen, or training.
- Retraining impact: none. No checkpoint, dataset, or result was changed.
