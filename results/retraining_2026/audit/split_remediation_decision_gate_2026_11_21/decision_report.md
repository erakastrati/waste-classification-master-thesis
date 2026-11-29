# Split remediation decision gate

Read-only. No manifest, image, checkpoint, prediction, registry, or Table 19 file was changed. No model was trained or run. The 600-image set was not opened. EXP-011 was not frozen. Nothing below is applied.

The eight same-photograph groups were visually accepted by the user on 21 November 2026. That acceptance is a review decision. It is not a manifest edit.

## Decision

**NO-GO** for freezing the current 501-image split.

**NEEDS VERIFICATION** for freezing a 492-image successor. The recommended list is the eight confirmed validation copies plus `trash130.jpg`. The successor manifest does not exist, so it cannot be frozen.

**NO-GO** for a full object-level rebuild, and **NO-GO** for redrawing the stratified split as the next action.

---

## 1. Policy

### A. Photograph-level independence

No original frame, and no rotated, reflected, resized, or recompressed copy of that frame, may sit in both training and validation.

This is the failure the protocol records: the same images reached both sides because two shuffles were used. The committee comments on optimistic validation and on duplicates across subsets refer to that kind of copy. The eight groups the user accepted are this failure. File names and file hashes do not define it. `metal141.jpg` is not byte-identical to `metal390.jpg`, and it is still the same frame.

Limitation: a second photograph of the same bottle, glass, or tube remains legal. Validation can then reward an instance the model has already seen. That is a weaker dependence than a copied frame.

Feasibility: the eight groups are identified. The screen that found them is recorded in `corrected_split_complete_leakage_audit_2026_11_21/verification_report.md`.

`trash130.jpg` / `trash131.jpg` stay on opposite sides under A. They are two photographs. The five unresolved glass object pairs and `glass2.jpg` / `glass183.jpg` also stay. They are not the same frame.

Residual risk under A: confirmed instance leakage of the toothpaste tube, plus any same-object glass pair that was never identified. Stratification changes only for the classes of the eight omitted validation files.

### B. Object-level independence

No photographs of the same physical object may sit on opposite sides.

This is stricter than the historical error. It matches one check the current deduplicated split already claims: “no same-object overlap,” with P038 (`metal149.jpg`, `metal9.jpg`) kept together in training. It does not match a dataset that was collected as repeated white-background shoots without instance labels.

Feasibility fails for the unresolved glass. Five pairs, plus `glass2.jpg` / `glass183.jpg`, have no shared mark. Treating every similar coupe as one object would drop or regroup glass images without an identified instance. Similar retail bottles have the same problem. The toothpaste pair is the one new case where the physical object is identified.

Residual risk under a forced B: false grouping. Validation would shrink by an unknown glass count, and the thesis would claim instance independence the images do not support.

### Recommended policy

**Photograph-level independence is the primary rule.**

Keep the existing confirmed-object rule beside it: a group that is already identified as the same physical object, as P038 was, must not cross. Do not extend that rule to unresolved glass or to similar products.

That pair of rules is what the approved split claimed to enforce. The 501-image manifest now fails both. It contains eight copied frames, and it contains `trash130.jpg` opposite `trash131.jpg`.

---

## 2. Which correction follows

Training stays 2,016 under both omission options. Omitted validation files are not moved into training. `random.Random(42)` is not redrawn. The current directory `trashnet_seed42_dedup` is not overwritten.

### Eight validation files, 501 → 493

Omit:

| Training file, kept | Validation file, omitted | Class |
|---|---|---|
| `paper74.jpg` | `paper68.jpg` | paper |
| `paper474.jpg` | `paper89.jpg` | paper |
| `paper246.jpg` | `paper349.jpg` | paper |
| `paper314.jpg` | `paper53.jpg` | paper |
| `paper240.jpg` | `paper306.jpg` | paper |
| `metal76.jpg` | `metal394.jpg` | metal |
| `metal221.jpg` | `metal11.jpg` | metal |
| `metal390.jpg` | `metal141.jpg` | metal |

Validation becomes cardboard 80, glass 100, metal 78, paper 112, plastic 96, trash 27. Total 493.

Of the images that remain assigned, metal validation is 78/405 (19.26%) and paper validation is 112/583 (19.21%). The current split is 501/2,517 (19.90%). Trash stays 27/137 (19.71%).

This list is sufficient for photograph-level independence of the eight confirmed groups. It leaves the confirmed toothpaste pair across the split, so the manifest would still fail the same-object check it already uses for P038.

### Nine validation files, 501 → 492

The eight files above, plus `trash130.jpg`. `trash131.jpg` stays in training.

Validation becomes cardboard 80, glass 100, metal 78, paper 112, plastic 96, trash 26. Total 492. Trash validation is then 26/136 (19.12%).

This is sufficient for the recommended policy. It is not a full object-level cleanup. Unresolved glass stays in place.

Removing `trash130.jpg` is scientifically consistent with P038. It is not required to remove a copied frame. The two files are different photographs of one tube. The user has not been asked to treat that pair as a copied photograph, and this report does not.

### Rebuild a group-aware stratified split

Put each confirmed photograph, P038, and the toothpaste pair on one side, then draw a new stratified 20% from those groups.

That restores even class shares and is the cleanest construction of the recommended policy. It also changes which of the other 2,500 images are validation images. Every completed corrected run would then be scored on a different set, not on the 501-image set minus nine files. Table 19 would not be a one-row correction. The protocol asks for the smallest valid change. A new draw is larger than the leakage requires.

Exact 20% shares are not restored by the nine-file omission. The current trash share is already 19.71%. The further move, to about 19.1–19.3% in paper, metal, and trash, can be stated in the split report. A later demand for exact strata would be a separate authorization to rebuild. It is not the next action.

### Not approved

None of these lists is applied. The 493-image list is the photograph-only option. The 492-image list is the recommended option. The rebuild is reserved.

---

## 3. What still has to be checked

Evidence already in hand, from `below_zncc_recovery.json` (SHA-256 `6767a9b26883f9dfff35801c4149b2a0be8dedddd9ed207eaae4d8af446decf9`) and the eight-orientation candidate file (SHA-256 `6a3252d97a3b8e7f26a32aea68c3632024364dd03692d7e51409c8f0374ea606`):

| Check already done | Result |
|---|---|
| 2,016 × 501 × 8 orientation comparisons | 17,992 hash candidates |
| SIFT on all 3,001 pairs with thumbnail correlation ≥ 0.75 | 13 pairs at SIFT ≥ 8, all inspected |
| SIFT on 1,180 pairs below that floor with minimum hash ≤ 6, or correlation ≥ 0.60 | one pair, `trash131.jpg` / `trash130.jpg` |
| SIFT on 114 tight crop-hash hits (center 80%, center 60%, four halves) | no pair at SIFT ≥ 8 |

The two groups found after the first 45-pair review, the foil and the envelope, were inside the thumbnail band and were visually accepted. The band below 0.75 did not produce another copied frame.

### Essential before a corrected split can be frozen

These checks are properties of a manifest that does not exist yet:

1. Write a new directory. Leave `trashnet_seed42_dedup` byte-identical to train hash `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` and validation hash `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`.
2. The chosen omitted paths are absent from validation. Their training counterparts occur once.
3. Path sets and file SHA-256 sets are disjoint.
4. The eight photograph groups do not cross. If the nine-file list is the one written, the toothpaste pair does not cross. P038 stays in training.
5. Class counts match the table for that list.
6. Save the new manifest hashes.

The reduced validation list is a subset of the current 501. Deleting validation files cannot create a new exact Garbage copy of a validation image. A fresh exclusion count is required before EXP-011 is described against the new list. It is not a reason to keep searching TrashNet for another copied frame before the manifest is written.

### Document, and do not block this freeze on another full search

- 456 pairs with minimum hash 7 or 8 and thumbnail correlation below 0.60 were counted and not SIFT-measured.
- Hash distances 9–12 below correlation 0.75 were not all SIFT-measured.
- An off-center crop that also fails the six crop probes can still be missed.
- Embedding search was not run. It would be model inference and is outside this gate.
- The 600-image set was not compared. That comparison belongs to the final-test preflight, after one model is approved.
- Five glass object pairs and `glass2.jpg` / `glass183.jpg` remain unresolved as instances. They are not unresolved as frames.
- Comment 10, including whether Garbage `biological` stays in `trash`, remains open and is independent of this omission.

Those limits mean the successor split must not be described as free of every possible crop. They do not leave the eight accepted groups in doubt.

---

## 4. Experiments

Both the 493-image and the 492-image list leave training at 2,016. Class weights that are computed from training labels do not change. EXP-001 through EXP-004 record `class_weight: null`. The weighted EXP-005, EXP-007, and EXP-008 formulas stay on the same training counts.

Both lists change the validation set that EarlyStopping and ModelCheckpoint already used. Dropping rows from a saved prediction file does not recover the epoch that would have been chosen. The retraining chain is the same for 493 and 492. The only scoring difference is trash: 27 validation images, or 26.

Verified lineage: EXP-004 seed 42 `published.keras` → EXP-005-weighted seed 42 → EXP-007-corrected seed 42 → EXP-008-corrected seed 42 → EXP-009, EXP-010, and the blocked EXP-011. EXP-006 scores EXP-004 seed 42 and EXP-005-weighted. EXP-010 averages EXP-005-weighted, EXP-007, and EXP-008. EXP-001 through EXP-004 have seeds 42, 123, and 456. Later corrected training is seed 42 only.

| Experiment | 493 or 492, if a clean checkpoint is required | Rebuild |
|---|---|---|
| EXP-001, EXP-002, EXP-003, seeds 42, 123, 456 | Retrain every seed that will be published. A three-seed mean is not clean if only seed 42 is replaced | Retrain on the new draw |
| EXP-004, three seeds | Retrain seed 42 before any child. Retrain 123 and 456 if Comment 25’s mean must be clean | Same, on the new draw |
| EXP-005-control, EXP-005-corrected, EXP-005-weighted | Retrain the weighted arm after the new EXP-004 seed 42. Retrain the other arms only if they remain in the published comparison. Weights stay on the unchanged training list | Retrain, and recompute weights if the training membership changes |
| EXP-006 | Rescore after the replacement parents. Comment 24, the 600-image rembg evaluation, stays open | Rescore on the new validation list |
| EXP-007, then EXP-008 | Retrain in that order | Retrain in that order |
| EXP-009, EXP-010 | Rescore after the new parents. Current McNemar values stay historical | Rescore |
| EXP-011 | Stays blocked. The eight omitted validation files are already inside the 449 exact Garbage exclusions. `glass2.jpg` still adds no exclusion. Comment 10 stays open | Stays blocked until exclusions are rebuilt against the new validation list |
| EXP-012 | Stays the historical 505-image study. Comment 15 is a separate decision | A rebuild does not make those six runs comparable |
| Registry and Table 19 | Do not overwrite. The 501-image cells remain the record of the runs that used them | A new draw is a different table, not a silent replacement |

Comments 9 and 25: the three seeds all used the 501-image list. Comment 12: TrashNet internal copies are now enumerated; the 600-image comparison is still open. Comment 14: no weight design change follows from a training list that does not change. Comment 18: trash recall’s denominator becomes 27 or 26 only after a real rescore. Comment 22: paired tests on the 501 stay historical. Comments 21, 24, 28, and 35: the 600-image set is still unused and must not be used to pick the seed.

---

## 5. Options

| Option | Freeze now | Why |
|---|---|---|
| Keep 2,016 / 501 | **NO-GO** | Eight accepted frames cross it |
| Omit eight validation files, 493 | **NEEDS VERIFICATION** | Right list for photograph independence alone. The manifest is unwritten. The toothpaste pair would still cross |
| Omit nine validation files, 492 | **NEEDS VERIFICATION** | Recommended list. The manifest is unwritten, so the preflight in section 3 has not run |
| Full object-level split, including unresolved glass | **NO-GO** | Instance identity is not established |
| Redraw a stratified group split now | **NO-GO** | Larger than the leakage requires. Revisit only if exact 20% shares are later required |

**Current state:** The pinned manifests are unchanged. The user has accepted the eight photograph groups. `trash130.jpg` is a second photograph of the training tube `trash131.jpg`. Five glass instance questions remain open.

**Relevant requirements:** Protocol 2.A, 2.B, 2.C, and 8. The split’s own P038 check. Comments 9, 10, 12, 14, 15, 18, 22, 24, 25, 28, and 35.

**Risk assessment:** Freezing 501 keeps copied frames inside checkpoint selection. Freezing 493 removes those frames and leaves one confirmed object across the split. Rebuilding the draw changes the comparable validation set. Retraining is required either way before a checkpoint is called clean. Skipping the retrain and only deleting prediction rows leaves the selected epochs contaminated.

**Evidence:** User acceptance of the eight groups. Manifest validation report for the 2,016/501 counts and the P038 rule. Candidate file and below-floor recovery hashes in section 3. Registry lineage for EXP-004 through EXP-011.

**Decision:** **NEEDS VERIFICATION** for writing and then freezing the 492-image list. **NO-GO** for freezing anything in this session.

**Next action:** Wait for an explicit authorization to create a new manifest directory that omits the nine validation files and leaves training unchanged. That authorization is not an authorization to train.

**Retraining impact:** Required later, and not started here. The parent order is EXP-004 seed 42, EXP-005-weighted, EXP-007, EXP-008. The other published seeds of EXP-001 through EXP-004 are retrained with them if the three-seed table is to be clean. EXP-006, EXP-009, and EXP-010 are rescored after those parents exist.
