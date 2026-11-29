# Qualified close-out of the held-out 600-image integrity audit

**Date:** 27 November 2026  
**Recorded at:** 2026-11-27T19:31:12.958518+00:00  
**Status:** qualified-closed  
**Audit package:** `src/data_audit/heldout_600_integrity_audit_2026_11_27/`  
**Evidence directory:** `results/retraining_2026/audit/heldout_600_integrity_audit_2026_11_27/`

This report is the official qualified close-out of the held-out 600-image integrity audit. It is written for MSc thesis and committee review. It does not replace the frozen detector outputs (`report.json`, `candidates.csv`). It does not score a classifier. It does not freeze EXP-011. It does not authorize evaluation of the 600-image set.

The predecessor assessment `qualified_heldout_audit_closeout_assessment_2026_11_27.json` recorded that official close-out required written author acceptance of residual risk. That acceptance now exists in `author_residual_uncertainty_acceptance_2026_11_27.json` and `.md`. This report is the successor record.

## 1. Purpose and scope

The audit asked whether any of the 600 Real World Dataset photographs is the same photograph as a reference in a 22,100-record gallery drawn from the thesis training universe (TrashNet frozen train and validation, TACO crops and EXIF sources, Household, Garbage v2, and inherited RealWaste pixels). The task was integrity-only duplicate detection.

The audit did not:

- train or fine-tune a model;
- score the 600 images with any classifier;
- select a checkpoint;
- modify dataset membership or remediation maps;
- reopen Garbage v2 audits already completed;
- claim that every possible transformed copy was found.

## 2. Methodology

### 2.1 Query set and gallery

Queries: 600 files under `data/real_test_dataset`, class-balanced (100 per class). Gallery: 22,100 records (TrashNet train 2,016 + validation 492; TACO crops 3,652 + TACO EXIF sources 1,483; Household 5,657; Garbage v2 5,213; RealWaste inherited 3,587). Execution recorded `query_n = 600` and `gallery_n = 22100` in `execution_complete.json`.

The original 600 files were opened only while the full-audit gate was open. That gate is closed. This close-out does not reopen them.

### 2.2 Detectors

Exact identity used file SHA-256. Perceptual retrieval used 8-dihedral pHash/dHash with Hamming ≤ 12 as the candidate band and Hamming ≤ 16 as a wide-retrieval band. A confirm-screen required Hamming ≤ 10 and zero-mean normalized cross-correlation (ZNCC) ≥ 0.90. Geometry used SIFT (400 keypoints, Lowe ratio 0.75, RANSAC similarity, 3 px, scale 0.15–6) with a strong-inlier screen at ≥ 15 and a weak screen at 8–14. Crop-NCC was a cue, not a confirmation rule. Low-keypoint images (< 10 SIFT keypoints) were not treated as unique. Query decode for detection used `apply_exif=False`, matching the training decoder (`tf.image.decode_image` without EXIF transpose). Path B display sheets later used `ImageOps.exif_transpose` for human viewing only.

Coverage recorded in the frozen execution:

- exact SHA comparison of every query against every gallery file;
- exhaustive TACO-crop SIFT (3,081,000 pairs);
- candidate-band SIFT, class-agnostic (3,429,353 verified);
- perceptual union 424,151 pairs at the wide band, of which 27,153 at Hamming ≤ 12;
- pyramid NCC rescue: 0 pairs (the small-query rescue was unused; this is not a TACO-source skip).

The frozen detector outputs were not overwritten. `report.json` SHA-256 is `99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50`. `candidates.csv` SHA-256 is `9bcf0a36ec4fcea2276c998e2dbfcb64f22121c4ce17b940d31dd2fb4dc8495e`.

### 2.3 Manual adjudication

Strong SIFT, weak SIFT, and confirm-screen pairs were exported as contact sheets before the full-audit gate closed (10 unique pairs). The author inspected those sheets on 27 November 2026 and recorded `DIFFERENT_PHOTOGRAPHS` for all 10.

Path B was then authorized as a targeted, finite review: one strongest pair per query in a T1 union (same-class Hamming ≤ 12 with review-level ZNCC or crop-NCC ≥ 0.85, excluding low-texture) plus a T2 stratum (cross-class Hamming ≤ 12, ZNCC ≥ 0.85, not low-texture). The unique pair count was 123 (108 + 16 − 1). Path B is not a probability sample of the 45,984-row candidate list and not a census of leftover pairs. A separate allowlist sheet-export authorization produced 123 sheets (6 reused, 117 generated) without reopening the full-audit flags. That narrow authorization is closed.

The author inspected all 123 Path B sheets and recorded `DIFFERENT_PHOTOGRAPHS` for 123/123. Those 123 pair identifiers do not overlap the priority 10.

### 2.4 What was not done

The remaining 45,851 candidate rows were not sampled and were not marked `DIFFERENT_PHOTOGRAPHS`. No additional sheets were generated after Path B. Detectors were not rerun. Membership lists were not edited.

## 3. Verified findings

Live `adjudication.csv` SHA-256 `366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b`:

| Quantity | Count |
|---|---:|
| Candidate rows | 45,984 |
| Exact SHA-256 matches | 0 |
| Reviewed pairs | 133 |
| `DIFFERENT_PHOTOGRAPHS` | 133 |
| `CONFIRMED_SAME_PHOTOGRAPH` | 0 |
| `UNCERTAIN` | 0 |
| Empty pending | 45,851 |

Among the 133 reviewed pairs there is no author-confirmed same-photograph overlap with the gallery. Exact byte identity against the 22,100 gallery files is absent.

Authorization history:

| Gate | As-executed SHA-256 / time | Live state |
|---|---|---|
| Full held-out audit | `authorization_as_executed.json` `a45de320725e80861cb13fc8bcd81fcb45dd28ddfa5eabce6111686fc5071228`; authorized 2026-11-27T13:58:36.549904+00:00 | `HELD_OUT_600_AUTHORIZED = False`; `EXECUTE_HELD_OUT_GLOB = False`; `gate_closed: true`; `held_out_access_permitted()` false |
| Path B sheet export | authorized 2026-11-27T18:39:45.500099+00:00; closed 2026-11-27T18:40:10.750468+00:00 | `gate_closed: true`; 102 unique held-out photos accessed for display sheets |

Runtime: 3.847 hours; TensorFlow was not loaded. Execution complete SHA-256 `a496b95f6f404eb715fe7ee1ab33df59362dcd2225065c9bb6614fd2e5e5e673`.

## 4. Limitations and residual uncertainty

The following limitations are part of the official result, not footnotes to be dropped in the thesis.

1. **Pending pairs.** 45,851 candidate pairs remain unreviewed. They are preserved as pending. They are not evidence of overlap and not evidence of independence.

2. **Path B is targeted.** The 123 Path B pairs were chosen by deterministic detector ranks (maximum ZNCC, then minimum Hamming, then maximum crop NCC, then pair identifier) inside two risk strata. That design concentrates review on the pairs the detectors treated as most similar. It does not estimate the prevalence of same-photograph copies in the unreviewed remainder, and it does not inspect every remainder pair.

3. **Detector coverage is incomplete.** Perceptual hashes miss some geometric and photometric transforms. ZNCC after alignment is sensitive to crop, occlusion, and compression. SIFT inlier counts are RANSAC counts; correspondences were not exported. Low-keypoint images are not unique by silence of SIFT. Hamming ≤ 16 inflated geometry volume; the candidate list is a retrieval list, not a confirmed-duplicate list. Pyramid NCC contributed zero pairs, so small-query template rescue was unused. A historical hash-index gap of 461 unbound TACO crops existed in an earlier index; this audit still ran exhaustive SIFT on all 3,652 TACO crops.

4. **Decoder and display.** Detection used non-transposed pixels. Human Path B sheets used EXIF-transposed display. A copy that is identical only after a transform outside the detector suite can remain unflagged.

5. **Independence is not proved.** Zero exact SHA matches and zero confirmed same-photograph pairs among 133 reviewed candidates are consistent with no copied held-out frame in the reviewed set. They do not prove photograph-level independence of all 600 queries from all 22,100 gallery records.

6. **Provenance is not verification.** The author’s confirmation that the 600 photographs were personally captured is a provenance declaration. It is relevant to how the set was collected. It is not a substitute for independent duplicate detection.

## 5. Qualified independence statement (thesis-ready)

A defensible statement for the thesis is:

> The 600 Real World Dataset images were compared, as an integrity-only audit, against 22,100 training-universe references. No query file shared a SHA-256 identity with a gallery file. The author inspected all 133 detector-priority and Path B contact sheets and judged every pair to be different photographs. No confirmed same-photograph overlap was recorded. The remaining 45,851 candidate pairs were not adjudicated. Path B was a targeted review, not a sample and not a census. Detector coverage for transformed copies is incomplete. The audit therefore does not establish absolute photograph-level independence. The author captured the 600 photographs; that provenance declaration is separate from the detector and adjudication evidence. No confirmed held-out overlap currently requires a change to training membership or a retraining of completed frozen-split runs. Scoring of the 600 images as a test set is a separate authorization.

A statement that the 600 images are independent of the training data, or that leakage is impossible, is not supported.

## 6. Consequences for remediation, retraining, and evaluation

- **Dataset membership.** No confirmed held-out same-photograph overlap. No membership change and no remediation-map edit is required by this audit.
- **Retraining.** No confirmed held-out overlap currently requires retraining of EXP-001–EXP-010 or a change to the proposed EXP-011 membership on held-out grounds.
- **Held-out integrity requirement.** Qualified-closed, subject to Section 4.
- **Test-set scoring.** The 600-image set remains held out. Actual scoring requires a separate final-evaluation authorization and must still satisfy every experiment-level integrity requirement (frozen split, checkpoint lineage, class maps, and no use of the 600 images for training or model selection).

## 7. Protocol decision

- **Current state.** Full-audit and Path B gates closed. Frozen detector evidence intact. Adjudication: 133 different, 0 confirmed, 45,851 pending. Author residual-uncertainty acceptance recorded.
- **Relevant requirements.** Research Integrity Protocol: photograph-level independence cannot be assumed from SHA silence; author visual confirmation is required for near-duplicates; leftover candidates must not be auto-cleared; test evaluation is separate from integrity audit.
- **Risk assessment.** Residual risk is the unreviewed 45,851 pairs and the documented detector gaps. That risk is accepted in writing by the author and is disclosed, not eliminated.
- **Evidence.** Hashes and counts in this report; `author_residual_uncertainty_acceptance_2026_11_27.json`; frozen `report.json` and `candidates.csv`; `adjudication.csv`; Path B and priority adjudication JSON.
- **Decision.** **GO** for qualified close-out of the held-out integrity audit. **NO-GO** for exhaustive-independence claims, membership edits, detector reruns, EXP-011 freeze, training, checkpoint selection, and 600-image scoring.
- **Retraining impact.** None from confirmed held-out overlap. Retraining impact from other integrity items (EXP-011 contamination, unfrozen 16,538 membership, single-seed proposed chain) is unchanged and is recorded separately.
