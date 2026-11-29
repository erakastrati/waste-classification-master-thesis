# Proposed final residual review plan (not implemented)

Awaiting author approval. No sheets generated. Held-out gate remains closed.

## Deduplicated pair counts

| Group | Pairs |
|---|---:|
| G126 same-class training, hash≤12, ZNCC≥0.75, not low-texture | 126 |
| G238 same-class hash≤12, ZNCC≥0.75 | 238 |
| G541 crop NCC≥0.85, not low-texture | 541 |
| G126 ⊂ G238 | yes |
| G126 ∩ G541 | 0 |
| G238 ∩ G541 | 17 |
| **Unique union** | **762** |
| Naive 126+238+541 | 905 |
| Redundant without dedup | 143 |

G541 is TACO-only (262 crops + 279 EXIF sources). Exhaustive TACO SIFT already ran on those files.

## Cross-class

Class labels do not establish photograph independence. Seven of the ten author-rejected priority pairs were cross-class, at a stricter confirm-screen threshold that now has **0** remaining pairs.

Remaining cross-class hash≤12 and ZNCC≥0.75 and not low-texture: **687** pairs, **59** queries; the top five queries hold 318 pairs. That band is not a census stratum.

Additional priority stratum T2: cross-class hash≤12 and ZNCC≥0.85 and not low-texture = **46** pairs, **16** queries (all 16 already among the 108 T1 queries), **45** pairs not in the 762.

## Required review (targeted, not a sample)

Deterministic rule: per query, max ZNCC, then min Hamming, then max crop NCC, then `pair_id`. No random seed.

| Stratum | Type | Population | Required n | Method |
|---|---|---:|---:|---|
| T1 query-cluster | targeted | 762 pairs / 108 queries | **108** | one strongest pair per T1 query |
| T2 query-cluster | targeted | 46 pairs / 16 queries | **15** | T2 strongest pair minus 1 already in T1 |
| **Required unique pairs** | targeted | | **123** | |
| Escalation cap T1∪T2 | targeted | **807** | 0 unless UNCERTAIN | remaining T1/T2 pairs of that query only |
| Leftover L | residual | 45,167 | **0** | not sampled to close |
| Optional P | probability | 45,167 / 492 queries | **0** required; optional 30 | seed 20261127; not for closure |

Existing index sheets cover **6 / 762** T1 pairs. Implementation after approval needs a bounded sheet export of at most 123 (hard cap 807), not a scoring rerun and not opening the 600 for globbing beyond that export.

## What targeted review is not

Findings on the 123 (or 807) must not be treated as a contamination rate for the 45,974. Pair sampling is not photograph-level independence: many pairs share a query (T1 max 61 pairs/query; T2/Xnl max 92).

## Completion (one cycle)

1. Review the 123. If 0 `CONFIRMED_SAME_PHOTOGRAPH`, **close** the held-out integrity audit with a qualified independence statement.
2. If `UNCERTAIN`, review only that query’s remaining T1∪T2 pairs (cap 807 overall), then close with those UNCERTAIN listed.
3. If `CONFIRMED_SAME_PHOTOGRAPH`, stop residual review, apply overlap-kind remediation, do not freeze or train.
4. Do not mark leftover rows as `DIFFERENT_PHOTOGRAPHS`.
5. Do not start a second sampling cycle.

Alternative close-out with **0** further reviews: the author accepts the qualified statement on completed exact/SIFT/confirm-screen/control evidence alone.

## Qualified independence without a 45,974 census

Supported: no exact identity; no author-confirmed same photograph in all SIFT and confirm-screen pairs; exhaustive TACO SIFT ran; independent controls showed 0 unrelated SIFT and 0 unrelated hash-confirm-screen hits.

Not supported: independence of every held-out photograph versus every gallery record at transformed-copy level.
