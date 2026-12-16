# Supplementary visual review — 948 pending review-band pairs

Prepared 3 December 2026. This pack does not adjudicate any pair.

## What this is

These 948 pairs are the unread rows in `adjudication.csv` with Hamming distance ≤ 12 and 32×32 ZNCC ≥ 0.75. Those are the original review-band thresholds (`HASH_T = 12`, `REVIEW_ZNCC = 0.75`). The confirm screen (Hamming ≤ 10 and ZNCC ≥ 0.90) and SIFT ≥ 8 have no pairs left in this pack.

Fifty review-band pairs were already judged `DIFFERENT_PHOTOGRAPHS` in the 27 November 2026 audit. They are not repeated here.

## How to review

1. Open `adjudication_register.csv`. Follow `review_order` from 1 to 948.
2. Priority order is already the row order:
   - 1–111: P1, G126. Same class, training pixels, not low-texture.
   - 112–154: P2. The other same-class review-band pairs.
   - 155–184: P3, T2. Cross-class, ZNCC ≥ 0.85, not low-texture.
   - 185–948: P4. The remaining review-band pairs.
3. Within a priority, rows are ordered by higher ZNCC, then lower Hamming, then `pair_id`. That order is only a reading order.
4. Each sheet is one pair. The Real World Dataset photograph is on the left. The gallery reference is on the right. The header repeats the pair id.
5. Sheets for one photograph sit together under that query-group folder. `by_query_index.csv` lists every pair of each of the 65 photographs. A photograph can appear in more than one priority folder.
6. Write the verdict only in this register. Allowed values are `CONFIRMED_SAME_PHOTOGRAPH`, `DIFFERENT_PHOTOGRAPHS`, and `UNCERTAIN`. Leave `notes` for the visual reason.

## Do not

- Fill a verdict from the Hamming, ZNCC, SIFT, or crop-NCC number.
- Edit `adjudication.csv`, `candidates.csv`, `report.json`, the photographs, the manifests, the checkpoints, or the 600-image evaluation files.
- Continue the review in order to soften a confirmed duplicate.

## If a pair is the same photograph

Stop. Record that one verdict and do not mark the unread rows as different.

The overlap kind on the sheet decides the consequence:

- Training pixels mean that test photograph is in the training history of the models that saw that gallery source. TrashNet affects EXP-001 through EXP-011. A TACO crop affects EXP-005 through EXP-011. Household affects EXP-008 through EXP-011. Garbage v2 affects EXP-011. Inherited RealWaste affects EXP-007 through EXP-011.
- Validation pixels mean that test photograph is not independent of checkpoint selection on the shared 492-image split.
- A TACO source photograph is not automatically a trained crop. The overlapping region has to be reviewed before any exclusion.

The official model stays EXP-011. This finding does not authorize retraining, rescoring, or a new model choice. A later sensitivity count may drop that one test image from the saved prediction tables. That count is a reporting correction, and it waits until the verdict is confirmed.
