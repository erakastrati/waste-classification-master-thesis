# Author adjudication of 10 priority held-out candidates

- Created: 2026-11-27T18:00:46.867908+00:00
- Reviewer: thesis author
- Source: exported `priority_review_sheets/` only
- Held-out gate: closed
- Original 600 photographs: not reopened
- Audit rerun: no
- EXP-011 freeze / training / scoring: not performed

This file is the post-adjudication summary of record. The execution report `report.json` is preserved unchanged (SHA-256 `99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50`).

## Pair-ID verification

All 10 author pair IDs match `priority_visual_review.csv` and `priority_visual_review.json` exactly.

## Recorded verdicts

All 10: `DIFFERENT_PHOTOGRAPHS`. Confirmed same photograph: 0. Uncertain: 0. Auto-confirmed: 0.

### Exact duplicates

0 file or pixel SHA-256 identities (unchanged from execution).

### Four visually rejected SIFT candidates

| Pair | Band | Inliers | Author rationale |
|---|---|---|---|
| Q122_G16903 | strong | 23 | Nescafé glass jar versus Nescafé sachet. Shared branding, different objects and photographs. |
| Q205_G14445 | strong | 20 | Different Coca-Cola cans, packaging details, positioning and backgrounds. |
| Q205_G3404 | weak | 8 | Intact Coca-Cola can versus crushed Coca-Cola can. |
| Q212_G14224 | weak | 9 | Coca-Cola cans with different packaging designs and photographic environments. |

### Six visually rejected confirm-screen candidates

Hash ≤10 and ZNCC ≥0.90, SIFT below:

| Pair | Author rationale |
|---|---|
| Q106_G16609 | glass jar versus plastic water bottle |
| Q184_G309 | drinking glass versus cardboard |
| Q184_G1377 | drinking glass versus paper |
| Q184_G16161 | drinking glass versus plastic bottle |
| Q184_G16609 | drinking glass versus plastic water bottle |
| Q184_G21746 | drinking glass versus outdoor water and litter scene |

### Ten reviewed false positives

The 10 pairs above. Detector columns (hash, ZNCC, SIFT inliers, crop NCC) are unchanged.

### Remaining unreviewed candidates

**45,974** rows in `adjudication.csv` with empty verdict. Remaining SIFT strong/weak: 0. Remaining hash≤10 ∧ ZNCC≥0.90: 0.

Pending by overlap kind: training_pixels 37,623; inherited RealWaste 5,212; source_only 1,742; validation_pixels 1,397.

## False-positive mechanisms

SIFT inlier counts are RANSAC consensus sizes. This audit did not export matched keypoint coordinates or overlay plots. Shared branding is a plausible explanation for logo-like SIFT on Nescafé and Coca-Cola pairs; it is not a verification of which keypoints matched.

Confirm-screen false positives are consistent with independent controls: 0 SIFT weak/strong and 0 hash-confirm-screen hits on unrelated TrashNet pairs, versus frequent low-texture NCC review cues (33/64 and 23/64). Q184_G1377 (glass vs paper477, Hamming 4, ZNCC 0.90, crop NCC 0.97, SIFT 0, low-texture true) matches that pattern.

## Proposed residual review policy (not implemented)

Await author approval before any sampling or further sheets.

1. Do not mark unreviewed rows as `DIFFERENT_PHOTOGRAPHS`.
2. Do not rerun the 600-image audit or reopen the gate.
3. Census first, because it is small: the 126 remaining same-class training-pixel pairs with hash ≤12 and ZNCC ≥0.75 and not low-texture.
4. Then census the remainder of the 238 same-class hash≤12 ∧ ZNCC≥0.75 pairs (112 more, including low-texture or non-training overlap).
5. Then census the 541 crop-NCC ≥0.85 pairs that are not low-texture.
6. Validation-pixel pending (1,397) and inherited RealWaste (5,212) are overlap-risk strata, not detector-agreement strata. After steps 3–5, take a documented stratified random sample (proposed seed 20261127) rather than a silent skip.
7. Hash≤12 without ZNCC (26,154) and exhaustive-TACO low-texture listings (15,615) remain candidate volume, not confirmed copies. Independent controls predict high low-texture NCC false positives. Sample; do not census unless a confirmed same-photograph appears in a higher stratum.
8. Stop and escalate if any later verdict is `CONFIRMED_SAME_PHOTOGRAPH`.

## Coverage versus provenance

- 461 historically unbound TACO crops: historical hash-index provenance (EXIF / display-coordinate crop change). This audit still compared all 3,652 TACO crops with exhaustive SIFT.
- 0 TACO-source pyramid NCC pairs: the pyramid rescue applies only to queries with max side ≤400 after a SIFT miss. Held-out photographs exceeded that. Exhaustive SIFT versus all 1,483 TACO sources still ran (part of 3,081,000 TACO geometry pairs).

## Qualified independence

Supported: no exact identity of the 600 versus the 22,100; no author-confirmed same photograph among all SIFT and confirm-screen candidates.

Not supported: photograph-level independence of every held-out image versus every gallery record at transformed-copy level, because 45,974 candidates remain unreviewed and non-TACO SIFT was candidate-based.

Residual uncertainty: missed non-TACO copies far from hash, ZNCC and mean-SIFT together; low-texture coincidences; unreviewed volume.
