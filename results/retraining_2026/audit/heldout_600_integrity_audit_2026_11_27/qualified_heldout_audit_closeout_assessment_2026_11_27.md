# Qualified held-out audit close-out assessment

This assessment does not freeze EXP-011, score the 600-image set, or mark leftover candidates as different photographs. Execution `report.json` is unchanged.

## Verified findings

- Exact file/pixel SHA-256 overlap of the 600 versus the 22,100-record universe: **0**.
- Exhaustive class-agnostic Hamming and ZNCC versus the full gallery; exhaustive SIFT versus all TACO crops and EXIF sources; candidate SIFT elsewhere.
- Independent controls (non-held-out): 0 unrelated SIFT weak/strong; 0 unrelated hash-confirm-screen hits; frequent low-texture NCC review cues.
- Author visual review of **all** remaining SIFT strong/weak pairs (4) and hash≤10 ∧ ZNCC≥0.90 confirm-screen pairs (6): `DIFFERENT_PHOTOGRAPHS`.
- Author visual review of the targeted Path B set (**123** unique high-agreement cluster representatives): `DIFFERENT_PHOTOGRAPHS`.
- Combined manual adjudications: **133** `DIFFERENT_PHOTOGRAPHS`, **0** confirmed same photograph, **0** uncertain among reviewed pairs.
- No confirmed training-pixel, validation-pixel, source-only, or inherited overlap from the 600.

## Residual uncertainty

- **45,851** candidate pairs remain pending and unreviewed.
- Path B reviewed **108** unique queries as cluster representatives, not every pending pair of those queries, and not the other **492** queries’ leftover hash/ZNCC volume.
- Pair-level review is not photograph-level independence of all 600 versus all 22,100.
- Path B is **targeted**, not a probability sample. Findings must not be generalized to a contamination rate for the leftover 45,851.

## Detector limitations

- Non-TACO SIFT is candidate-based. A transformed copy far from hash, ZNCC, and mean-SIFT together can be missed.
- Low-texture photographs are not unique; independent controls and the 10 priority false positives show hash/ZNCC/NCC cues on different objects.
- 461 historically unbound TACO crops are a **historical hash-index** gap. This audit still ran exhaustive SIFT on all 3,652 TACO crops.
- Zero TACO pyramid NCC pairs means the small-query rescue never fired. TACO sources were still compared by exhaustive SIFT.

## Author-declared versus independently verified provenance

Independently verified here: identities from file/pixel SHA-256; geometry and hash/ZNCC **candidates**; author visual identity on 133 exported pairs.

Not independently verified: a complete visual census; the author’s collection narrative for every Real World photograph beyond the absence of exact copies and the rejection of detector-priority / Path B pairs.

## Remaining research-integrity risks

- Using the 600 as a scored independent test set would still rest on a **qualified** claim, not an exhaustive one.
- Unreviewed leftover pairs include hash-only and low-texture TACO listings that independent controls predict as false-positive volume, plus a residual miss risk outside the retrieval union.
- EXP-011 membership freeze and training are separate from this held-out audit and remain unauthorized.

## Is qualified close-out scientifically defensible?

**Yes, as a qualified statement**, if and only if the author explicitly accepts the residual risk in writing:

the 600 have no exact identity in the 22,100; every SIFT, confirm-screen, and Path B high-agreement pair inspected was a different photograph; leftover candidates are not confirmed copies and are not proof of absence; the 600 are not a statistically certified independent sample of the training universe.

**Written author acceptance of that residual risk is required** before:

1. declaring the held-out integrity audit officially closed, and
2. using the 600 as the scored test set in any experiment.

Without that acceptance, the scientific record is: 133 reviewed different-photograph pairs, 0 confirmed leaks, 45,851 pending, freeze/training/scoring still NO-GO.

## What this assessment does not authorize

EXP-011 freeze; training; scoring or evaluating the 600; checkpoint selection; assigning verdicts to leftover rows; another review cycle; Table 19 or historical result changes.
