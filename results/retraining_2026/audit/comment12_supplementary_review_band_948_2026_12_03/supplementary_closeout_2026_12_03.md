# Supplementary close-out — review band of 948 pairs

Recorded 3 December 2026 from the thesis author's explicit confirmation. This file does not replace the 27 November 2026 held-out integrity audit.

## Decision

GO to record the author's 948 verdicts in this supplementary register and to describe the result with the wording below.

NO-GO for a claim of photograph-level independence, for marking the remaining 44,903 pairs as different photographs, for editing the original audit, and for retraining or rescoring.

Retraining impact: none.

## What was verified before the verdicts were written

The supplementary register contained 948 unique `pair_id` values, all with a blank verdict. Each identifier is present in `adjudication.csv` and `candidates.csv`, with the same paths, Hamming distance, and ZNCC. None of the 948 already had a verdict in the original audit.

Every pair meets the original review rule: minimum 64-bit pHash/dHash Hamming distance ≤ 12 and 32×32 ZNCC ≥ 0.75. The four priority groups are unchanged: P1 111, P2 43, P3 30, P4 764. They cover 65 Real World Dataset photographs.

The comparison sheets are still on disk, 948 JPEG files and no duplicate filenames. The author renamed the four priority folders with a leading check mark (U+2705). The JPEG counts in those folders are 111, 43, 30, and 764. Every filename still matches its register row. `sheet_path` in the register now points at those renamed folders.

The original review band in `adjudication.csv` is 998 pairs: 50 already judged `DIFFERENT_PHOTOGRAPHS` on 27 November 2026, and these 948 previously unread pairs. The two sets do not overlap.

Original hashes before and after this recording:

| File | SHA-256 |
|---|---|
| `adjudication.csv` | `366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b` |
| `candidates.csv` | `9bcf0a36ec4fcea2276c998e2dbfcb64f22121c4ce17b940d31dd2fb4dc8495e` |
| `report.json` | `99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50` |

The blank supplementary register hashed to `269c470b085b858da28d075cbe5002757e039ccba9cc5a4a7122b6ca56acbd2e`. After the verdicts were written it hashed to `a9f6a304e50c5dbd875854bbcf7d30718ab93b2c43a65ca90a64be476854c14b`.

## Author confirmation

On 3 December 2026 the thesis author stated that all 948 sheets had been inspected, that every pair consists of different photographs, that no pair is the same photograph, and that no pair remains uncertain.

Those verdicts are recorded only in `adjudication_register.csv`. The reviewer field is `thesis author`. The confirmation time recorded on each row is `2026-12-03T21:11:00+01:00`. The note states that this was a batch confirmation. No pair-specific written rationale was supplied.

`adjudication.csv` was not updated. It still contains 133 `DIFFERENT_PHOTOGRAPHS` and 45,851 empty verdicts. The consolidated totals below count a pair once, using the supplementary register for the 948 pairs that remain empty in the original file.

## Consolidated totals

| Quantity | Count |
|---|---:|
| Original candidate pairs | 45,984 |
| Manually reviewed pairs | 1,081 |
| `DIFFERENT_PHOTOGRAPHS` | 1,081 |
| Confirmed same photograph | 0 |
| Uncertain | 0 |
| Unreviewed pairs | 44,903 |
| Unreviewed pairs with Hamming ≤ 12 and ZNCC ≥ 0.75 | 0 |

The 1,081 reviewed pairs are the original 133 plus these 948, with no shared identifier. All 998 pairs in the original review band now have a manual verdict of `DIFFERENT_PHOTOGRAPHS`: 50 in the 27 November audit and 948 in this register. The other 83 of the original 133 reviews were outside that band.

Of these 948 pairs, 154 have the same non-empty class on both sides, 738 are cross-class, and 56 are TACO source photographs whose gallery class is empty. Overlap kinds: training pixels 641, inherited RealWaste pixels 171, validation pixels 80, TACO source only 56.

## Remaining limitations

The 44,903 unreviewed pairs stay pending. They are not evidence of a duplicate and not evidence that the photographs differ. None of them meet both review-band thresholds. Their retrieval cues divide as follows:

- 26,115 have Hamming distance ≤ 12 and ZNCC below 0.75.
- 7,429 have ZNCC ≥ 0.75 and Hamming distance above 12, including 4 with ZNCC ≥ 0.90.
- 11,001 were retained by the TACO low-keypoint listing without either of those two gates.
- 358 were retained by another listed cue.

A transformed copy that missed the hash, ZNCC, and geometry rules is still outside this review. Re-encoded duplicates among the 600 Real World Dataset photographs were not part of this pack. Low-keypoint SIFT silence is not a demonstration that two photographs differ. Clearing the review band supports only this statement: every retrieved pair that met both original review thresholds was visually judged, and the author classified each of them as different photographs.

No confirmed same photograph was recorded, so no training-membership change, retraining, or rescoring follows. The official model remains EXP-011. The locked 600-image evaluation was not modified.
