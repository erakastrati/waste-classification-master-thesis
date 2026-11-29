# Author acceptance of residual uncertainty — held-out 600-image integrity audit

**Date:** 27 November 2026  
**Recorded at:** 2026-11-27T19:31:12.958518+00:00  
**Role:** thesis author  
**Audit:** `heldout_600_integrity_audit_2026_11_27`

This record is the author’s explicit written acceptance of the documented residual uncertainty of the held-out 600-image integrity audit, and the authorization of a **qualified close-out**. It is not an independence certificate. It does not authorize test-set scoring, EXP-011 freeze, training, checkpoint selection, evaluation, dataset modification, detector reruns, or edits to Table 19.

## Author-declared provenance

The thesis author confirms that all 600 Real World Dataset photographs were personally captured by the author. That statement is **author-declared provenance**. It is not independently verified photographic evidence and must remain distinguishable from SHA-256 identity matches and from author visual adjudication of detector-ranked pairs.

## Findings accepted by the author

The author acknowledges and accepts the following findings, as verified against the live adjudication file and the frozen detector outputs at the time of this record:

- Zero exact SHA-256 duplicates of the 600 query files against the 22,100 gallery references.
- All 133 manually reviewed candidate pairs were adjudicated as `DIFFERENT_PHOTOGRAPHS` (10 priority pairs plus 123 Path B pairs).
- Zero confirmed same-photograph overlaps among the reviewed pairs.
- The remaining 45,851 candidate pairs have not been manually adjudicated and remain pending.
- Path B was a targeted review, not a representative statistical sample and not an exhaustive census.
- Detector coverage and transformed-copy detection have documented limitations.
- The audit does not establish absolute photograph-level independence.
- Author-declared provenance must remain distinguishable from independently verified evidence.

## Live file hashes at acceptance

| File | SHA-256 |
|---|---|
| `adjudication.csv` | `366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b` |
| `candidates.csv` | `9bcf0a36ec4fcea2276c998e2dbfcb64f22121c4ce17b940d31dd2fb4dc8495e` |
| `report.json` | `99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50` |

Live counts in `adjudication.csv`: 45,984 rows; 133 `DIFFERENT_PHOTOGRAPHS`; 0 `CONFIRMED_SAME_PHOTOGRAPH`; 0 `UNCERTAIN`; 45,851 empty pending. `exact_matches.csv` has 0 rows.

## Consequences accepted by the author

- The held-out integrity audit requirement is **qualified-closed**, subject to the documented limitations.
- The 45,851 unreviewed rows remain pending and must not be auto-marked.
- No confirmed held-out overlap currently requires dataset remediation or retraining.
- Actual scoring of the 600-image set remains subject to a separate final-evaluation authorization and to every experiment-level integrity requirement.

Machine-readable companion: `author_residual_uncertainty_acceptance_2026_11_27.json`.
