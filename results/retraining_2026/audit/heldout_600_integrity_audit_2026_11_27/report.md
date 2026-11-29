# Held-out integrity audit report

- Created: 2026-11-27T17:49:31.550319+00:00
- Held-out authorized: True
- Classifier evaluation: False
- Manifest frozen: False
- Exact identity hits: 0
- Perceptual union pairs: 424151
- Geometry verified pairs: 3429353
- SIFT strong: 2
- SIFT weak: 2
- Visual review rows: 45984

## Coverage
- **exact_sha_pixel**: exhaustive dict lookup, class-agnostic
- **phash_dhash_hamming**: exhaustive vectorized 8-dihedral Hamming versus all gallery records
- **zncc_32x32**: exhaustive vectorized identity-thumb ZNCC versus all gallery dihedrals
- **mean_sift_descriptor_topk**: class-agnostic cosine top-50; independent of pHash; not embedding-top-5 of a CNN. Used only to select SIFT pairs.
- **sift_vs_taco_crops_and_sources**: exhaustive geometric verification of every query versus every TACO crop and EXIF source
- **sift_vs_other_galleries**: candidate-based: union of Hamming<=12, Hamming<=16, ZNCC>=0.75, low-texture ZNCC, and mean-descriptor top-k; not same-class-only
- **crop_ncc**: targeted on kept geometry/hash/low-texture pairs, plus pyramid NCC for small queries (max side <= 400) versus TACO EXIF sources after SIFT miss; crop NCC is a cue; confirmation requires visual review
- **limitations**: Candidate SIFT can miss a transformed copy that is far in Hamming, ZNCC, and mean-descriptor space simultaneously, except on TACO where SIFT is exhaustive. Low-texture photographs can yield few keypoints; they are never treated as unique. Mean-descriptor top-k without a hash/ZNCC/SIFT/low-texture signal is not listed for review.

## Remediation
Training-pixel, validation-pixel, source-only, and inherited RealWaste overlap are distinguished.
EXP-009 and EXP-010 inherit parent exposures. Strong SIFT is not confirmation.
The audit does not delete test images, retrain, or select checkpoints.

## Adjudication
All non-exact candidates have empty verdicts for the thesis author.
