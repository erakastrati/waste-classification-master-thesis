# Corrected TrashNet — eight-orientation cross-split audit

Read-only. No source image, manifest, exclusion decision, checkpoint, prediction file, registry entry, or Table 19 cell was modified. No model was trained or run. The 600-image Real World Dataset was not opened. Remediation below is a proposal. It is not applied.

## Decision

**NO-GO** for freezing the current 2,016/501 split, and **NO-GO** for freezing a new split until a remediation is authorized.

Eight same-photograph groups now cross the pinned boundary. The eight-orientation screen is complete for the specified dihedral group. Five glass-cluster pairs remain unresolved at object identity. Same-object different photographs remain on opposite sides.

## Preserved evidence

| Artifact | SHA-256 |
|---|---|
| Corrected train manifest, 2,016 paths | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Corrected validation manifest, 501 paths | `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` |
| Previous pair-review register (45 pairs, six confirmed groups) | `9fca9ebf7e1180651cc32fcb94a7f53fc6fa6566231baed9167de25da1db219e` |
| This screen, `candidates.json` | `6a3252d97a3b8e7f26a32aea68c3632024364dd03692d7e51409c8f0374ea606` |
| This decision register | `f1843b4fce9b4d103a51c9399507fbc8617cbc43841cddafae7cca2f2aada336` |

Path overlap of the manifests is 0. File SHA-256 overlap is 0. Decoded-pixel SHA-256 overlap among the 3,001 review-band pairs is 0.

File SHA-256 of the six previously confirmed groups, re-verified:

| File | Split | SHA-256 |
|---|---|---|
| `paper74.jpg` | train | `c09f59b8068c9177a2b014d946b326f4d28855c6b93276078d4cb9d7593910ac` |
| `paper68.jpg` | val | `6fc4f8109ca48036e6bca958b629c3e35c6484e3403b0b6410be3814d0b13395` |
| `paper474.jpg` | train | `b25471c824a5539c5168ea97eb25bf652ab63e9bc1a930c96670c20a4d68fc70` |
| `paper89.jpg` | val | `04ae1ef1fa24fe00ce75eb46612e3858b38992218613a17e1fdb42072ffd227d` |
| `paper246.jpg` | train | `6bd5a5ce18fa7899712edc9303e7995ff2163c4e9bda9f1570fa398856f70b2d` |
| `paper349.jpg` | val | `adca32db9071efb83f74dc67072f3177ffcf098ddc8785c6ccb37ae226ceb287` |
| `paper314.jpg` | train | `50159a96a425c7a70f3c81b1b1f8af5ed55ca967fab1774b487be5a28d1f12ef` |
| `paper53.jpg` | val | `660cb3a69fb9662a5d5d7b5270290e542a5dfc225e520d24cd9e85181e9be01f` |
| `metal76.jpg` | train | `a5837271a1ad74b66d6bb9ff679491efd25a4edc497ddbc8474f2f1e90ad8237` |
| `metal394.jpg` | val | `faa78494494831097ab686e7de6e1db569390fb1d5976a5f12cc3fa9bcd5cf56` |
| `metal221.jpg` | train | `76bdacd674abfe0819c0a1d1a173bfc99e1642aab0338ee612e021eb06d2fea3` |
| `metal11.jpg` | val | `947288224d612f8c7dced73d0ac17ab9608caa6627ef8d5da5628fce3a7a3579` |

---

## 1. Eight-orientation screening coverage and counts

Every training image was hashed at all eight dihedral orientations: identity, `FLIP_LEFT_RIGHT`, `FLIP_TOP_BOTTOM`, `ROTATE_90`, `ROTATE_180`, `ROTATE_270`, `TRANSPOSE`, `TRANSVERSE`. Every validation image stayed in its original orientation. That covers the full relative dihedral group.

| Quantity | Value |
|---|---:|
| Oriented hash comparisons | 8,080,128 (2,016 × 501 × 8) |
| Hash-candidate pairs (any orientation pHash ≤ 12 or dHash ≤ 12) | 17,992 |
| Review-band pairs (best passing-orientation 32×32 ZNCC ≥ 0.75), all SIFT-measured | 3,001 |
| Hash-only pairs below ZNCC 0.75, counted and not SIFT-measured | 14,991 |
| Nearest-neighbor cutoff | none |
| Review-band SIFT ≥ 15 | 10 |
| Review-band SIFT 8–14 | 3 |
| Review-band SIFT 1–7 | 165 |
| Review-band SIFT 0 | 2,823 |
| Unique validation images in the review band | 174 |
| Unique training images in the review band | 550 |
| Prior 45 pairs recovered in the review band | 45 / 45 |
| Prior six confirmed groups recovered | 6 / 6 |

Best orientation among the 3,001 review-band pairs: identity 1,219; `FLIP_TOP_BOTTOM` 1,013; `TRANSPOSE` 224; `ROTATE_90` 204; `TRANSVERSE` 162; `ROTATE_270` 130; `ROTATE_180` 32; `FLIP_LEFT_RIGHT` 17.

All ten pairs with SIFT ≥ 15 matched in the **identity** orientation. dHash similarity alone was never used as proof of duplication.

The screen covers the specified eight orientations of uncropped, unwarped copies. Cropping, perspective change, and recompression remain outside that coverage (section 7).

---

## 2. Newly confirmed same-photograph pairs

Two groups are new. They were absent from the 45-pair register.

| Group | Train (keep under option A) | Val (omit under option A) | Orientation | pHash | dHash | ZNCC | SIFT | Train SHA-256 | Val SHA-256 |
|---|---|---|---|---:|---:|---:|---:|---|---|
| Foil ball | `metal390.jpg` | `metal141.jpg` | identity | 8 | 3 | 0.8749 | 189 | `b3fd958d…cc92` | `86a37aa4…58c4` |
| PRE-SORTED envelope | `paper240.jpg` | `paper306.jpg` | identity | 6 | 12 | 0.8454 | 29 | `f7643248…8ccf` | `73363a36…d613` |

Full hashes:

- `metal390.jpg` `b3fd958da7033b2ea056bd917fc0eebb19874c238ee3873e3c131e3c7890cc92`
- `metal141.jpg` `86a37aa48d59b282eacbc926500172c55c7836b4ad45517423c23cc99f7058c4`
- `paper240.jpg` `f76432486a955c1b7cc87e2eb2cb93c50e099b6edcd88ec50d74710958f18ccf`
- `paper306.jpg` `73363a36ae033a534e62c2150c2ae4285453d880a16f2fac628aa7059589d613`

Both miss the 0.98 thumbnail bar. Confirmation uses the same rule applied to `metal221.jpg` / `metal11.jpg`: visual identity of the same frame plus strong SIFT. `metal141.jpg` is a tighter crop of the foil in `metal390.jpg`, with matching rust spots and crease geometry. `paper306.jpg` is the same PRE-SORTED envelope as `paper240.jpg`, with matching tear and table marks.

These two validation files are already exact Garbage v2 copies (`metal_531.jpg`, `paper_444.jpg`) and sit inside the existing 449 validation exclusions. The two training files are already exact Garbage training copies (`metal_572.jpg`, `paper_307.jpg`) and sit inside the 1,776. Additional Garbage exclusions from these two groups: **0**.

Contact sheet: `contact_sheets/new_confirmed.png`.

---

## 3. Final decisions for the eight glass pairs

The nine images were not merged as one photograph. Three pairs are different objects. Five pairs remain different photographs with uncertain object identity.

| Train | Val | pHash | dHash | ZNCC | SIFT | Decision |
|---|---|---:|---:|---:|---:|---|
| `glass187.jpg` | `glass12.jpg` | 18 | 7 | 0.9250 | 0 | **Unresolved** — two wine-glass side views; red mark on `glass187.jpg` is not clearly present on `glass12.jpg` |
| `glass13.jpg` | `glass4.jpg` | 14 | 7 | 0.9048 | 0 | **Different objects** — etched decorative band on `glass13.jpg`; plain goblet on `glass4.jpg` |
| `glass14.jpg` | `glass4.jpg` | 24 | 8 | 0.9277 | 0 | **Different objects** — stemless tumbler versus stemmed goblet |
| `glass180.jpg` | `glass191.jpg` | 22 | 8 | 0.9131 | 0 | **Unresolved** — profile versus a view into a bowl; no shared distinctive mark |
| `glass187.jpg` | `glass191.jpg` | 10 | 10 | 0.9334 | 0 | **Unresolved** — published thumbnail confirm screen fires; viewpoints differ; SIFT 0 |
| `glass187.jpg` | `glass4.jpg` | 24 | 9 | 0.9091 | 0 | **Unresolved** — profile versus three-quarter goblet |
| `glass188.jpg` | `glass4.jpg` | 20 | 9 | 0.9078 | 0 | **Different objects** — wide shallow coupe versus deeper goblet |
| `glass5.jpg` | `glass4.jpg` | 28 | 7 | 0.9031 | 0 | **Unresolved** — circular foot from above versus three-quarter goblet |

`glass187.jpg` / `glass191.jpg` meets min(hash) ≤ 10 and ZNCC ≥ 0.90. It is still a different photograph. Thumbnail confirmation on clear glassware against a white background is insufficient without geometric or visual frame identity.

Additional review-band links to `glass4.jpg` (`glass3.jpg`, `glass15.jpg`, `glass183.jpg`) are similar-glassware hash hits. `glass183.jpg` is the fluted sherbet already tied to `glass2.jpg`. Those links were not added to the nine-image cluster.

Contact sheet: `contact_sheets/glass_cluster.png`.

Remaining unresolved validation files in this cluster: `glass4.jpg`, `glass12.jpg`, `glass191.jpg`. Remaining unresolved training files: `glass5.jpg`, `glass180.jpg`, `glass187.jpg`.

---

## 4. Decisions for trash130 and glass2

These cases stay outside the nine-image glass cluster.

### `trash131.jpg` (train) ↔ `trash130.jpg` (val)

**Same object, different photograph.** The same toothpaste tube at two distances.

This pair is **below** the ZNCC 0.75 review floor, so the main screen counted it among the 14,991 hash-only pairs and did not run SIFT. A targeted eight-orientation measurement was run because the pair was already flagged.

| Orientation | pHash | dHash | ZNCC |
|---|---:|---:|---:|
| identity | 22 | 10 | 0.6841 |
| FLIP_LEFT_RIGHT | 12 | 4 | 0.6023 |
| ROTATE_180 | 30 | 4 | 0.2409 |
| other four | ≥ 30 | ≥ 12 | ≤ 0.01 |

Best ZNCC 0.6841, SIFT 10 on identity. File hashes differ (`abebda9f…574ae` vs `2fc5aaf1…3265f`). Pixel hashes differ. Horizontal-flip dHash 4 is a hash hit, not a flipped copy of the same frame.

Conservative grouping or exclusion of the validation file is required for an object-level leakage-safe split. The pair is not an identical image.

### `glass183.jpg` (train) ↔ `glass2.jpg` (val)

**Same object, different photograph.** Distinctive fluted sherbet glass, two viewpoints. Identity pHash 22, dHash 5, ZNCC 0.9085, SIFT 0. The published thumbnail confirm screen fires. The frames differ.

Garbage v2 links from the earlier EXP-011 review remain as previously recorded: `glass_1343.jpg` is byte-identical to training `glass183.jpg`; `glass_1013.jpg` and `glass_1557.jpg` are other viewpoints with SIFT 0. Those Garbage files were not re-opened here. Additional TrashNet-internal same-photograph confirmation: none.

Contact sheet: `contact_sheets/same_object_separate.png`.

---

## 5. Consolidated unique leakage counts

Do not add these counts on top of the 449 / 1,776 Garbage exclusions.

### Confirmed same-photograph groups (union, no double-counting)

Eight disjoint groups, 8 training files, 8 validation files.

| Group | Train | Val | New in this audit |
|---|---|---|---|
| Flyer | `paper74.jpg` | `paper68.jpg` | no |
| Menu | `paper474.jpg` | `paper89.jpg` | no |
| DIRECTV flyer | `paper246.jpg` | `paper349.jpg` | no |
| Book page | `paper314.jpg` | `paper53.jpg` | no |
| Can interior | `metal76.jpg` | `metal394.jpg` | no |
| Chipotle lid | `metal221.jpg` | `metal11.jpg` | no |
| Foil ball | `metal390.jpg` | `metal141.jpg` | **yes** |
| PRE-SORTED envelope | `paper240.jpg` | `paper306.jpg` | **yes** |

Per-class unique files in these eight groups:

| Class | Train | Val |
|---|---:|---:|
| paper | 5 | 5 |
| metal | 3 | 3 |
| glass, plastic, cardboard, trash | 0 | 0 |

If only these eight validation files were later omitted, validation would be **493**: paper 117→112, metal 81→78. Training would stay 2,016.

### Same-object different photographs found in this screen (not counted as identical images)

| Train | Val | SIFT | Class |
|---|---|---:|---|
| `plastic83.jpg` | `plastic90.jpg` | 21 | Naturipe box, corner vs full view with rubber band |
| `plastic420.jpg` | `plastic411.jpg` | 15 | Niagara bottle, two rotations |
| `plastic202.jpg` | `plastic395.jpg` | 13 | Green-cap bottle, crush difference |
| `plastic202.jpg` | `plastic379.jpg` | 9 | Same bottle type, nutrition-facts side |
| `glass367.jpg` | `glass395.jpg` | 10 | Samuel Adams bottle, label rotation |
| `glass183.jpg` | `glass2.jpg` | 0 | Fluted sherbet, two viewpoints |
| `trash131.jpg` | `trash130.jpg` | 10 | Toothpaste tube, two distances |

### Rejected after this visual review (new, not among the prior 31)

| Train | Val | Reason |
|---|---|---|
| `plastic191.jpg` | `plastic411.jpg` | Dasani versus Niagara |
| `metal127.jpg` | `metal377.jpg` | Two different can interiors |

The 31 previously rejected pairs among the 45 remain rejected. All 45 reappeared in this review band.

Unresolved same-photograph question: five glass-cluster pairs listed in section 3.

---

## 6. Proposed remediation (not implemented)

### A. Omit the eight confirmed validation files; keep the eight training files

Validation 501→493. Training 2,016 unchanged. Seed-42 assignment otherwise unchanged. Paper and metal stratification become inexact.

This removes the leaked photographs from **future scoring**. It leaves them in training. Every completed corrected run already selected checkpoints on the 501, including these eight validation photographs.

### B. Group all confirmed same-source images, then rebuild a stratified split

Each of the eight photographs becomes one unit. Units are shuffled with a documented seed and split. Both copies of a photograph land on the same side.

This is the construction that matches protocol 2.A (stable image identity). It changes which images are in the 20% validation set. Official 501-image cells for EXP-001 through EXP-010 become a different evaluation.

### C. Conservative handling of unresolved high-risk groups

On top of the eight confirmed groups, treat as split units:

- The five unresolved glass pairs: validation `glass4.jpg`, `glass12.jpg`, `glass191.jpg` with training `glass5.jpg`, `glass180.jpg`, `glass187.jpg`.
- `trash130.jpg` / `trash131.jpg`.
- `glass2.jpg` / `glass183.jpg`.

The three glass pairs already judged different objects stay ungrouped. The plastic same-object pairs are resolved as different photographs; grouping them is an object-level policy and is optional.

If A is combined with the conservative validation omissions in C (eight confirmed + `glass4.jpg`, `glass12.jpg`, `glass191.jpg`, `trash130.jpg`, `glass2.jpg`), validation becomes **488**. Training stays 2,016.

### Comparison and recommendation

| Criterion | A | B | C with A |
|---|---|---|---|
| Removes confirmed photographs from validation scoring | yes | yes, and from the opposite side of training | yes, plus unresolved glass and two same-object pairs |
| Training still contains the photographs | yes | only if that unit is assigned to train | yes |
| Preserves the current 501 membership except omissions | yes | no | yes |
| Checkpoint selection on completed runs remains contaminated | yes, until retraining | yes, until retraining | yes, until retraining |
| Table 19 501-image cells remain the historical record of those runs | yes | yes | yes |
| Scientifically closest to protocol 2.A | partial | closest | partial, stricter on unresolved risk |

A is the smallest list change. B is the identity-correct split. C is the leakage-safe treatment of pairs that the visual review could not close.

**Recommendation:** authorize C with A as the next split edit if the committee wants to keep the current seed-42 assignment minus leaked and unresolved validation files. Authorize B if the committee wants a group-aware split rebuilt from identity units. Retrain the parent chain in either case before a published checkpoint is selected on the edited validation list. Do not choose A because it avoids retraining; it does not.

---

## 7. Remaining audit limitations

1. Cropping beyond a modest in-frame difference, perspective change, and heavy recompression can evade pHash/dHash ≤ 12.
2. 14,991 hash-candidate pairs with best ZNCC < 0.75 were counted and were not stored or SIFT-measured, except the targeted `trash130.jpg` / `trash131.jpg` pair. That floor is published `REVIEW_ZNCC = 0.75`, not a nearest-neighbor cutoff.
3. Of the 3,001 review-band pairs, individual visual review covered every pair with SIFT ≥ 8 (13), the eight glass-cluster pairs, `glass2.jpg` / `glass183.jpg`, `plastic191.jpg` / `plastic411.jpg`, and `metal127.jpg` / `metal377.jpg`. The remaining review-band mass is dominated by SIFT 0 on blank paper, cardboard texture, and shared white backgrounds (the historical similarity web around `paper444.jpg`, `paper50.jpg`, `paper277.jpg`). Those are treated as hash false positives by the same rule used in the 45-pair review.
4. Embedding search was not run.
5. Exhaustive SIFT of all 2,016 × 501 pairs was not run.
6. The 600-image Real World Dataset was not searched, by protocol.
7. Perceptual comparison of these newly confirmed TrashNet files against TACO, RealWaste, and Household was not repeated; exact SHA-256 Garbage copies are already inside 449 and 1,776.

The eight-orientation screen is comprehensive for the specified dihedral group. It does not prove that the split is free of every possible near-duplicate.

---

## 8. Experiment-by-experiment implications

Official Table 19 cells stay the 501-image record until a later authorization replaces them. A 493- or 488-image number is a different evaluation.

| Experiment | Current exposure | If A or C is applied later | If B is applied later |
|---|---|---|---|
| EXP-001, EXP-002, EXP-003 (all corrected seeds) | ImageNet init; trained and selected on the 501, including the eight validation photographs | Retrain if published checkpoints must be selected on the edited list | Retrain on the rebuilt split |
| EXP-004 seed 42 (and 123, 456) | Same direct exposure. Seed 42 is the parent of EXP-005 | Retrain seed 42 before any descendant that must inherit clean weights | Retrain seed 42 on the rebuilt split, then descendants |
| EXP-005-corrected, EXP-005-weighted, EXP-005-control | Direct TrashNet plus inherited EXP-004 weights. Weighted seed 42 is the accepted parent | Retrain EXP-005-weighted after the new EXP-004 | Same, on the rebuilt split |
| EXP-006 | Inference only on the 501 | Rescore after a replaced parent | Rescore on the new validation list |
| EXP-007 | 2,016 + RealWaste; parent EXP-005-weighted | Retrain after the new EXP-005-weighted | Retrain after the new parent on the rebuilt split |
| EXP-008 | 2,016 + Household; parent EXP-007 | Retrain after the new EXP-007 | Retrain after the new parent |
| EXP-009, EXP-010 | Inference / average only | Rescore after EXP-008 is replaced | Rescore after EXP-008 is replaced |
| EXP-011 | Would replay the 2,016 and score the matching validation photographs | Do not freeze or train. The two new groups add 0 Garbage exclusions | Do not freeze or train; rebuild Garbage exclusions against the new validation list |
| Checkpoint lineage EXP-004 → EXP-005-weighted → EXP-007 → EXP-008 | Selected on contaminated validation | Remaining lineage is contaminated until that chain is retrained | Same |
| Class weights | Computed on the 2,016 | Unchanged under A/C (training lists unchanged) | Recalculate after B |
| Comment 10 / Comment 24 | Remain OPEN | Remain OPEN | Remain OPEN |

---

## 9. Protocol record

**Current state:** The pinned 2,016/501 manifests are unchanged and hash-verified. An eight-orientation screen of 8,080,128 comparisons recovered the six known same-photograph groups and found two more (`metal390.jpg`/`metal141.jpg`, `paper240.jpg`/`paper306.jpg`). Three of eight glass-cluster pairs are different objects. Five glass pairs remain unresolved. `trash130.jpg`/`trash131.jpg` and `glass2.jpg`/`glass183.jpg` are same-object different photographs.

**Relevant requirements:** Protocol 2.A (stable image identity; zero confirmed train/validation leakage before training), 2.B (Garbage exclusions depend on the current validation list), 2.C (checkpoint contamination), 5 (held-out 600-image set), 8 (GO / NO-GO / NEEDS VERIFICATION). Committee Comments 10 and 24 remain OPEN.

**Risk assessment:** Freezing the current split leaves eight confirmed photographs on both sides of checkpoint selection and validation scoring. Implementing A without retraining would change only the scoring list and would leave contaminated checkpoints in the lineage. Starting EXP-011 on the current manifests would train and validate on these photographs.

**Evidence:** `candidates.json` SHA-256 `6a3252d97a3b8e7f26a32aea68c3632024364dd03692d7e51409c8f0374ea606`; `decision_register.json`; contact sheets in this directory. Manifests and the previous register were re-hashed and match the pins. The 45-pair directory, EXP-011 candidate directory, registry, and Table 19 were not overwritten.

**Decision:** **NO-GO** for freezing a corrected split.

**Next action:** Stop. Await explicit authorization to implement A, B, or C, and a separate authorization before any retraining.

**Retraining impact:** Required before a published checkpoint can be selected on a leakage-safe validation list. Avoidable only if the thesis keeps the official 501-image cells as a contaminated historical record and does not claim a clean split. That choice is the committee's, and it is not made here.
