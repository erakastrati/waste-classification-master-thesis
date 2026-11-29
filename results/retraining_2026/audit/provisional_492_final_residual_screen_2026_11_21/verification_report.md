# Final residual leakage screen — provisional 2,016 / 492

Status: **read-only screen complete. The split is not frozen. The manifests were not modified.**

No image, checkpoint, prediction, registry entry, or historical audit file was changed. No model was trained or run. No neural embedding was computed. The 600-image set was not opened. EXP-011 was not frozen.

## Decision

**NEEDS VERIFICATION.**

No newly confirmed same-photograph pair crosses the provisional split, and no previously confirmed same-object group crosses it. That is not a freeze. Coverage of transformed and cropped copies is not exhaustive, and several same-object questions remain unresolved. Freezing still requires written acceptance of those limits.

---

## Current state

Provisional manifests, re-hashed after this screen:

| File | Count | SHA-256 |
|---|---:|---|
| `train.txt` | 2,016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| `val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |

Path overlap is 0. `trash130.jpg`, `paper68.jpg`, and `metal141.jpg` are on neither side. `trash131.jpg` is in training only. P038 `metal149.jpg` and `metal9.jpg` are both in training only.

## Task 1 — the 124 unmeasured pairs

Definition, matching the earlier 492-boundary screen: eight-orientation minimum hash distance exactly 8, and 32×32 correlation below 0.50 at the best orientation inside the hash-12 gate.

All 124 were measured with the published SIFT settings (400 features, Lowe ratio 0.75, one match per target keypoint, similarity RANSAC, 3 px, scale 0.15–6). All 124 were then viewed on contact sheets (`exact124_page_01.png` through `exact124_page_16.png`). The six pairs where one image has fewer than 10 keypoints, so the geometric test cannot run, were viewed again at larger size (`low_keypoint_six.png`).

| Outcome | Count | Rule |
|---|---:|---|
| Confirmed same photograph | 0 | — |
| Rejected | 107 | Hash 8, correlation below 0.50, at least 10 keypoints on both sides, 0 geometric inliers, and the photographs show different objects |
| Rejected | 11 | Same hash and correlation bounds, SIFT inliers = 2, which is below the calibrated noise floor of 8, and the photographs show different objects |
| Rejected | 6 | SIFT returned 0 because a side had fewer than 10 keypoints. These were rejected from the pictures, not from the zero |
| Unresolved photograph | 0 | — |

Maximum geometric score in this band: 2. Highest thumbnail correlation: 0.499 (`glass132.jpg` / `paper277.jpg`), a bottle mouth against a sheet of paper.

A zero from SIFT was never used as the only reason a pair was called different.

## Task 2 — complementary local-feature search

Method: SIFT descriptors of all 2,016 training images, both the original and a horizontal flip. Vertical flips and rotations are left to SIFT's orientation assignment. Descriptors were indexed with FLANN (1,115,912 descriptors). Each validation image with at least 10 keypoints was queried. A training image entered geometric verification only if it was among the top 5 vote-getters and had at least 6 Lowe ratio votes. The published RANSAC counter was then run. This is not an all-pairs search.

| Item | Value |
|---|---:|
| Validation images queried | 483 |
| Validation images with fewer than 10 keypoints, not queried | 9 |
| Pairs geometrically checked | 160 |
| Pairs with SIFT ≥ 8 | 150 |
| Pairs with SIFT ≥ 15 | 113 |
| Maximum SIFT | 101 |

High inlier counts on cardboard, printed paper, and repeated packaging are not confirmations. For every pair with SIFT ≥ 8, the estimated similarity was applied and the correlation was computed only on the overlapping region. The highest raw scores do not align the photographs:

| Pair | SIFT | Overlap correlation | Reading |
|---|---:|---:|---|
| `glass438` / `glass255` | 101 | −0.21 | Different glassware. Texture lock |
| `paper112` / `paper527` | 87 | 0.18 | Does not overlay |
| `plastic62` / `plastic234` | 83 | 0.25 | Different bottles |
| `paper337` / `paper299` | 82 | 0.34 | Two Citi mailers. One flap is torn, the other is intact |

Fourteen pairs with overlap correlation at or above 0.45 were opened, as were the extreme inlier counts above. Confirmed same photograph: 0.

Four of the 150 were already inside the old hash-12 gate. Two were already rejected in the earlier review (`plastic420` / `plastic411`, `plastic83` / `plastic90`). `plastic105` / `plastic274` is a capped bottle against an uncapped bottle. `paper337` / `paper299` is the mailer pair above.

Unresolved object identity, not unresolved photographs:

- `plastic360.jpg` and `plastic313.jpg` (training) and `plastic421.jpg` (validation) are different frames of a crushed green bottle. The bottle is turned between the frames, so the label that faces the camera changes. They were not confirmed as one physical bottle, and they were not confirmed as the same photograph.
- `glass382.jpg` / `glass87.jpg` are the same preserves product, one upright and one on its side.
- `trash111.jpg` / `trash109.jpg` are Funyuns bags, one crushed and one intact.
- Shared commercial carton printing (Unisource 22×17×13, First Quality `BOX00112`) is a product type, not a confirmed instance.

## Task 3 — off-center crops

Validation crops and the inverse, training crops against the full validation image. Scales 0.55 and 0.70. Positions: four corners and the center. Hashes were compared with the other side's eight-orientation full-image hashes. An earlier screen had already tested center crops at 0.80 and 0.60.

| Search | Candidates geometrically checked | Maximum published SIFT | Confirmed |
|---|---:|---:|---:|
| Validation crop against training, full-image SIFT | 4,684 | 68 | 0 |
| Tightest validation-crop hits, SIFT on the crop itself | 80 | 0 | 0 |
| Training crop against validation, SIFT on the crop | 3,515 | 2 | 0 |

The three full-image scores of 68, 30, and 29 are `cardboard246` / `cardboard78`, `cardboard311` / `cardboard27`, and `cardboard311` / `cardboard82`. After warping, overlap correlation was −0.34, −0.04, and 0.20. The printed marks do not overlay. They are different frames. The high scores come from repeated cardboard texture. Full-image hash distances were 14, 22, and 16, which is why the hash-12 gate did not select them.

The highest crop thumbnail correlations, near 0.98, are smooth paper and cardboard regions (`paper50`, `paper444`, `paper277`). Crop-region SIFT on those hits is 0. That is the known blank-surface false positive.

Not searched: crops smaller than 55% of the frame, perspective or non-uniform warps, heavy blur, and crop hashes worse than distance 6 unless the thumbnail correlation was already high.

## Task 4 — manifest

The provisional files still match the counts and SHA-256 values above. No confirmed photograph-level pair remains among the pairs reviewed in this screen. No previously confirmed same-object group crosses the split. Nothing in the manifest was edited.

## Remaining limitations

1. Local-feature retrieval kept only the top 5 training images per validation image. A copy that loses the vote is not in the 160.
2. Nine validation images have too few keypoints to query: `cardboard110`, `glass212`, `metal12`, `paper294`, `paper95`, `plastic12`, `plastic150`, `plastic2`, `plastic59`.
3. SIFT inlier counts above 8 are common on repeated texture and are not, by themselves, evidence of a copied frame. Alignment correlation was required before a pair was treated as plausible.
4. Crops below 55%, and transforms that are not a similarity, were not searched.
5. Same physical object, photographed again from another angle, is a different question from a copied photograph. The green-bottle trio is the strongest open object question. It is not a confirmed group.

These limits are small relative to the copies already removed, and they are large enough that the split cannot be called fully searched.

## Stratification, class mapping, experiments

No list changed, so class shares, class order, and training class weights are unchanged. Cardboard, glass, and plastic validation counts stay as in the provisional manifest. Metal remains 78, paper 112, and trash 26.

No downstream experiment, checkpoint selection, or EXP-011 freeze follows from this screen. Historical checkpoints selected on the contaminated validation split remain historical.

## Evidence required before a freeze

1. Written acceptance that the claim being frozen is photograph-level independence, including rotation, reflection, resize, and recompression.
2. Written acceptance of the coverage limits above, including the nine low-keypoint validation images and crops below 55%.
3. A decision on the unresolved green-bottle views. Leaving them in place is consistent with photograph-level independence. Removing them would be a new manifest and would reopen this screen.
4. An explicit instruction to freeze `train.txt` and `val.txt` at the hashes above.

## Retraining impact

Retraining is not authorized and is not required by anything found here. A freeze, if later authorized, is a manifest version step. It does not repair historical checkpoints.
