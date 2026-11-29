# Complete TrashNet leakage audit — corrected 2,016/501 boundary

Read-only. No training, model inference, manifest edit, image edit, checkpoint edit, prediction edit, or registry edit was performed. The 600-image Real World Dataset was not opened. EXP-011 was not frozen. The remediation below is a proposal. It is not applied.

Earlier files were left in place: `corrected_split_cross_split_review_2026_11_21/`, `corrected_split_eight_orientation_2026_11_21/candidates.json`, and that directory's decision register.

## Decision

**NO-GO** for freezing the current 2,016/501 split.

**NO-GO** for freezing a corrected split in this session. The audit identifies the groups a later manifest must separate. That manifest does not exist yet, and the preflight in section 9 has not been run.

---

## 1. Evidence hashes

| Artifact | SHA-256 |
|---|---|
| Train manifest, 2,016 paths | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Validation manifest, 501 paths | `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` |
| Prior 45-pair register | `9fca9ebf7e1180651cc32fcb94a7f53fc6fa6566231baed9167de25da1db219e` |
| Eight-orientation `candidates.json` | `6a3252d97a3b8e7f26a32aea68c3632024364dd03692d7e51409c8f0374ea606` |
| Below-ZNCC and crop recovery | `6767a9b26883f9dfff35801c4149b2a0be8dedddd9ed207eaae4d8af446decf9` |
| EXP-011 Garbage pair measurements | `341f35494766ee9189c95fc9868949b07c00d7dd19a2bae745b0dad78c476e0f` |

Path overlap of the two manifests is 0. File SHA-256 overlap is 0. None of the confirmed pairs is byte-identical or decoded-pixel-identical.

---

## 2. What the screen covered

The stored screen hashed every training image at all eight dihedral orientations and compared each orientation with the original validation image. There was no nearest-neighbor cutoff.

| Quantity | Value |
|---|---:|
| Oriented comparisons | 8,080,128 (2,016 × 501 × 8) |
| Hash candidates, pHash ≤ 12 or dHash ≤ 12 | 17,992 |
| Review band, best passing-orientation 32×32 ZNCC ≥ 0.75, all SIFT-measured | 3,001 |
| Review-band SIFT ≥ 15 | 10 |
| Review-band SIFT 8–14 | 3 |
| Review-band SIFT 1–7 | 165 |
| Review-band SIFT 0 | 2,823 |
| Prior 45 pairs recovered | 45 / 45 |
| Prior six confirmed groups recovered | 6 / 6 |

This audit then measured the band the stored screen had only counted:

| Additional pass | Result |
|---|---|
| Pairs with minimum eight-orientation hash ≤ 8 and ZNCC < 0.75 | 1,636 |
| Those SIFT-measured (minimum hash ≤ 6, or ZNCC ≥ 0.60) | 1,180 |
| SIFT ≥ 8 in that recovered band | 1 pair: `trash131.jpg` / `trash130.jpg` |
| Crop probes (center 80%, center 60%, four halves) with crop-hash ≤ 6 and crop ZNCC ≥ 0.90 | 199 hits |
| Crop hits SIFT-measured (crop-hash ≤ 4 or crop ZNCC ≥ 0.95), excluding pairs already SIFT-measured | 114 |
| Crop hits with full-image SIFT ≥ 8 | 0 |

SIFT used the published settings: 400 features, Lowe ratio 0.75, one match per target keypoint, RANSAC similarity, 3-pixel threshold, scale 0.15–6. Confirmation of a same photograph required the same frame on visual inspection together with geometric support. A close hash or a high thumbnail score was not enough. Visually similar objects were not called the same photograph.

### False-negative limits that remain

- 456 pairs with minimum hash 7 or 8 and ZNCC below 0.60 were counted and not SIFT-measured.
- Hash candidates with minimum hash 9–12 and ZNCC below 0.75 were not all SIFT-measured. The published reject rule needs both a low thumbnail score and a low SIFT count. Those pairs have only the thumbnail score.
- A crop that also fails pHash and dHash at 12, and fails the six crop probes, would still be missed. Exhaustive SIFT of 2,016 × 501 pairs was not run.
- Embedding search was not run. The task forbids model inference.
- Perspective warps are outside the dihedral-plus-similarity tests.
- The 600-image set was not compared, by protocol.

Resizing and JPEG recompression are inside the hash-plus-SIFT screen. The two new confirmed groups are exactly that case: same frame, not the same file bytes.

---

## 3. Confirmed, rejected, and unresolved

### Confirmed same-photograph groups

Eight disjoint groups. Sixteen unique images. No image is in more than one group.

| Group | Train, keep | Val, leaked copy | pHash | dHash | ZNCC | SIFT | Kind |
|---|---|---|---:|---:|---:|---:|---|
| Flyer | `paper74.jpg` | `paper68.jpg` | 4 | 6 | 0.9749 | 201 | transformed copy |
| Menu | `paper474.jpg` | `paper89.jpg` | 2 | 6 | 0.9537 | 239 | transformed copy |
| DIRECTV flyer | `paper246.jpg` | `paper349.jpg` | 2 | 2 | 0.9939 | 193 | transformed copy |
| Book page | `paper314.jpg` | `paper53.jpg` | 2 | 4 | 0.9738 | 164 | transformed copy |
| Can interior | `metal76.jpg` | `metal394.jpg` | 6 | 0 | 0.9929 | 87 | transformed copy |
| Chipotle lid | `metal221.jpg` | `metal11.jpg` | 6 | 7 | 0.9436 | 202 | transformed copy |
| Foil | `metal390.jpg` | `metal141.jpg` | 8 | 3 | 0.8749 | 189 | transformed copy, scale 1.024, shift about 19 px, aligned correlation 0.937 |
| Envelope | `paper240.jpg` | `paper306.jpg` | 6 | 12 | 0.8454 | 29 | recompressed same frame, scale 0.999, shift under 1 px |

The foil and envelope groups are new. They were outside the earlier 45-pair automatic-confirm list because thumbnail ZNCC is below 0.90. Alignment and the crease, rust, tear, label, and window geometry identify the same frame. File hashes differ.

Garbage v2 exact copies, from `garbage_sha256_duplicates.json`, already recorded:

| TrashNet file | Garbage file | Role |
|---|---|---|
| `metal141.jpg` | `metal_531.jpg` | validation copy, inside the 449 |
| `metal390.jpg` | `metal_572.jpg` | training copy, inside the 1,776 |
| `paper306.jpg` | `paper_444.jpg` | validation copy, inside the 449 |
| `paper240.jpg` | `paper_307.jpg` | training copy, inside the 1,776 |

These two groups add no new Garbage exclusion on top of 449 and 1,776.

### Confirmed same object, different photograph

| Train | Val | SIFT | Decision |
|---|---|---:|---|
| `trash131.jpg` | `trash130.jpg` | 10 | **REJECTED** as the same photograph. **CONFIRMED** as the same toothpaste tube at two camera distances. A similarity fit stays near scale 1.04 and does not overlay the tube. ZNCC 0.6841. This is why the pair was outside the 3,001-pair band. |

`trash131.jpg` is byte-identical to Garbage `trash_397.jpg`. That Garbage relationship was already unresolved and stays a training-side copy, not a new validation exclusion.

### Eight previously unresolved glass pairs

All eight are **REJECTED** as the same photograph. SIFT is 0 on every pair. The frames are different viewpoints or different vessels. High thumbnail scores come from a clear object on a white field.

| Train | Val | ZNCC | Photograph | Object |
|---|---|---:|---|---|
| `glass13.jpg` | `glass4.jpg` | 0.9048 | REJECTED | REJECTED. Etched band versus a plain bowl |
| `glass14.jpg` | `glass4.jpg` | 0.9277 | REJECTED | REJECTED. Inverted vessel versus a stemmed side view |
| `glass188.jpg` | `glass4.jpg` | 0.9078 | REJECTED | REJECTED. Wider shallow bowl versus a deeper goblet |
| `glass187.jpg` | `glass12.jpg` | 0.9250 | REJECTED | UNRESOLVED. Both are stemmed side views. `glass187.jpg` has a red stem mark that is not established on `glass12.jpg` |
| `glass180.jpg` | `glass191.jpg` | 0.9131 | REJECTED | UNRESOLVED. Profile versus a view into a bowl. No shared mark |
| `glass187.jpg` | `glass191.jpg` | 0.9334 | REJECTED | UNRESOLVED. The thumbnail confirm screen fires. The frames differ |
| `glass187.jpg` | `glass4.jpg` | 0.9091 | REJECTED | UNRESOLVED. Profile with a red mark versus a three-quarter goblet |
| `glass5.jpg` | `glass4.jpg` | 0.9031 | REJECTED | UNRESOLVED. Foot from above versus a side view |

Missing evidence for the five unresolved object rows is a shared chip, mark, or flute pattern that survives the viewpoint change. Conservative grouping is not required to remove photograph leakage. It would be required only under a stricter rule that every similar glass in this white-background shoot is one instance. That rule is not established by these frames. Applying it would drop or regroup glass images without an identified instance.

Additional glass links found by the screen, including `glass3.jpg` / `glass4.jpg` (ZNCC 0.9615, SIFT 0) and `glass15.jpg` / `glass12.jpg` (ZNCC 0.9395, SIFT 0), are the same failure mode: different viewpoints, high thumbnail correlation, no geometric match. They are REJECTED as same photographs.

### `glass2.jpg` and Garbage v2

| Pair | Photograph | Object |
|---|---|---|
| Train `glass183.jpg` / val `glass2.jpg` | **REJECTED**. Identity dHash 5, ZNCC 0.9085, SIFT 0. The frames differ in size and pose | **UNRESOLVED**. Both are fluted. The bowl proportions differ. No shared mark |

`glass183.jpg` is byte-identical to Garbage `glass_1343.jpg`. That file is a training copy. It is not a second copy of validation `glass2.jpg`. The earlier Garbage candidates `glass_1013.jpg` and `glass_1557.jpg` remain different viewpoints with SIFT 0. They are not confirmed validation leaks. No new Garbage exclusion follows.

### Other geometrically suggested pairs

| Train | Val | SIFT | Decision |
|---|---|---:|---|
| `plastic83.jpg` | `plastic90.jpg` | 21 | REJECTED. Both are Naturipe packs, but the close-up and the full pack do not overlay, and the net-weight text does not match. Not one photograph and not one established package |
| `plastic420.jpg` | `plastic411.jpg` | 15 | REJECTED as one photograph. Same product line, in-scene rotation rather than a dihedral copy. Same physical bottle not proven |
| `plastic202.jpg` | `plastic395.jpg` | 13 | REJECTED. Similar green-cap bottle, different pose |
| `plastic202.jpg` | `plastic379.jpg` | 9 | REJECTED. Similar bottle, different face of the label |
| `glass367.jpg` | `glass395.jpg` | 10 | REJECTED. Similar bottle, different label rotation |

The 31 pairs rejected in the 45-pair review stay rejected. No review-band pair with SIFT ≥ 8 was left uninspected.

### Counts, without double-counting

| Category | Groups | Unique images |
|---|---:|---:|
| Confirmed cross-split same photograph | 8 | 16 |
| Confirmed same object, different photograph, crossing the split | 1 (`trash130` / `trash131`) | 2 |
| Prior rejected candidate pairs | 31 | not added to the 16 |
| Glass pairs whose photograph question was open and is now rejected | 8 | 9 images, none added to the 16 |
| Unresolved same-photograph pairs | 0 | 0 |
| Unresolved same-object pairs that still cross the split | 5 glass pairs plus `glass2` / `glass183` and the similar-product rows above | not counted as leakage |

---

## 4. Experiment impact

Every corrected run below selected or scored checkpoints on the 501-image manifest. That manifest contains the eight leaked validation photographs and `trash130.jpg`. Deleting those rows from a saved prediction file does not change the EarlyStopping or ModelCheckpoint decision that already used them.

Lineage that was verified in code and the registry:

`EXP-004` seed 42 `published.keras` → `EXP-005-weighted` seed 42 `best.keras` → `EXP-007-corrected` seed 42 `best.keras` → `EXP-008-corrected` seed 42 `best.keras` → EXP-009, EXP-010, and the not-started EXP-011.

EXP-005-control and EXP-005-corrected also load an EXP-004 published checkpoint. EXP-006 scores EXP-004 seed 42 and EXP-005-weighted. EXP-010 averages EXP-005-weighted, EXP-007, and EXP-008. Class weights for the weighted arms are computed from that arm's training labels only. EXP-001 through EXP-004 record `class_weight: null`. Seeds 42, 123, and 456 exist for EXP-001 through EXP-004. Later corrected training runs are seed 42 only.

| Experiment | What the leakage does | What a clean published result requires |
|---|---|---|
| EXP-001, EXP-002, EXP-003, all three seeds | Trained and selected on the 501, including the eight photographs | Retrain all three seeds on the edited split. The three-seed mean is not clean if only seed 42 is replaced |
| EXP-004, seeds 42, 123, 456 | Same exposure. Seed 42 is the parent | Retrain seed 42 before any descendant. Retrain 123 and 456 if the three-seed table must be clean |
| EXP-005-control, EXP-005-corrected, EXP-005-weighted | TrashNet exposure plus inherited EXP-004 weights. Weighted seed 42 is the accepted parent | Retrain the accepted arm after the new EXP-004 seed 42. Recalculate weights only if the training list changes. Under the proposal below, the training list does not change |
| EXP-006 | Inference on the same 501, two parents | Rescore after those parents are replaced. Comment 24, the 600-image rembg evaluation, stays open and was not run |
| EXP-007 | Trained on the 2,016 plus RealWaste. Parent is EXP-005-weighted. Selected on the 501 | Retrain after the new EXP-005-weighted checkpoint |
| EXP-008 | Trained on the 2,016 plus Household. Parent is EXP-007. Selected on the 501 | Retrain after the new EXP-007 checkpoint |
| EXP-009, EXP-010 | Inference only. EXP-010 also depends on EXP-005-weighted and EXP-007 | Rescore after the parents are replaced. Do not treat the current McNemar results as clean-split results |
| EXP-011 | Not started. Would train on the 2,016, including all eight training copies and `trash131.jpg`, and validate on the matching photographs | Remains blocked. The eight leaked validation files are already inside the 449 exact exclusions. `glass2.jpg` does not add an exclusion |
| EXP-012 | Six configurations on the historical 505-image split, not the 501 | Unaffected by this omission. Still not a corrected-split result. Comment 15 is a separate decision |
| Table 19 | Official cells are the 501-image runs | Keep them as the historical record. A 492-image number is a different evaluation and must not replace those cells |

Existing checkpoints, prediction files, and the 501-image metrics stay historical evidence. They are not deleted and they are not relabeled as clean.

---

## 5. One remediation proposal

Compared and not chosen as the implementation:

- Rebuild a fresh stratified split from identity groups. This matches protocol 2.A most directly and changes the whole validation membership. It breaks Table 19 comparability more than the leakage requires.
- Omit only the eight photographs and leave `trash130.jpg` in validation. That leaves a confirmed same-object pair across the split, which contradicts the rule already used for P038.

**Proposed edit, not applied.** Write a new manifest directory. Do not overwrite `trashnet_seed42_dedup`. Do not redraw `random.Random(42)`. Do not move validation files into training.

Omit these nine validation files:

`paper68.jpg`, `paper89.jpg`, `paper349.jpg`, `paper53.jpg`, `paper306.jpg`, `metal394.jpg`, `metal11.jpg`, `metal141.jpg`, `trash130.jpg`.

Keep their training counterparts in training: `paper74.jpg`, `paper474.jpg`, `paper246.jpg`, `paper314.jpg`, `paper240.jpg`, `metal76.jpg`, `metal221.jpg`, `metal390.jpg`, `trash131.jpg`.

Do not group the unresolved glass or the similar-product pairs.

| Split | cardboard | glass | metal | paper | plastic | trash | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current train | 323 | 400 | 327 | 471 | 385 | 110 | 2,016 |
| Current val | 80 | 100 | 81 | 117 | 96 | 27 | 501 |
| Proposed val | 80 | 100 | 78 | 112 | 96 | 26 | 492 |

Training counts and training class weights stay as they are, because the training list is unchanged. Paper, metal, and trash validation shares are no longer the original 20% stratum. That deviation is recorded rather than repaired by moving unrelated images. The six-class mapping does not change.

Retraining required before a checkpoint is called clean: EXP-001 through EXP-004 for every seed that will be published, then EXP-005-weighted, EXP-007, and EXP-008 in that order. EXP-006, EXP-009, and EXP-010 are rescored after their parents exist. EXP-005-control and EXP-005-corrected are retrained only if those arms remain in the published comparison. EXP-011 stays blocked. EXP-012 is not part of this edit.

### How to avoid repeating the leak

Before any later freeze:

1. Build groups from file SHA-256, decoded-pixel SHA-256, and the confirmed photograph and same-object groups above.
2. Assign groups, not files, and refuse a split if any group meets both sides.
3. Run the eight-orientation hash screen at pHash or dHash ≤ 12, then SIFT every pair with ZNCC ≥ 0.75 or minimum hash ≤ 6.
4. Save the candidate file, the decisions, and the manifest hashes with the split.
5. Recompute Garbage, TACO, RealWaste, and Household exclusions against the frozen validation list. Do not reuse the count 449 without that check.
6. Abort training if the manifest hash or a group overlap check fails.

### What must be verified before a corrected split can be frozen

- The new directory exists and the old manifests are byte-identical to the hashes above.
- The nine validation paths are absent from validation and their nine training counterparts occur once in training.
- Train and validation path sets and file-hash sets are disjoint.
- The eight photograph groups and the toothpaste pair do not cross.
- Class counts match the table above.
- Garbage exact-duplicate exclusions were recomputed on the 492-image list.
- No checkpoint has been selected on the new list until that preflight is stored.

---

## 6. Committee items touched

| Item | Effect |
|---|---|
| Protocol 2.A, train/validation identity | Open. Eight photographs and one same-object pair cross the pinned split |
| Protocol 2.B, Garbage v2 | The 449 and 1,776 exact sets already contain the new photograph copies. EXP-011 is still blocked. `glass2.jpg` adds no exclusion |
| Protocol 2.C, checkpoint lineage | The EXP-004 → EXP-005-weighted → EXP-007 → EXP-008 chain was selected on the contaminated 501 |
| Protocol 5, 600-image set | Not opened. Not available for seed selection |
| Comment 9 and 25, three seeds | All three seeds of EXP-001 through EXP-004 used the contaminated validation list |
| Comment 10 | Remains open. This audit does not approve a class map |
| Comment 12, duplicates across subsets | TrashNet internal duplicates are now enumerated. The 600-image comparison remains undone |
| Comment 14, class weights | Unchanged under this proposal, because training labels do not change. A with/without comparison is still a separate design choice |
| Comment 15, EXP-012 | Still the historical 505-image study |
| Comment 22, McNemar | Current paired tests include the leaked validation images |
| Comment 24 | Remains open. The 600-image rembg evaluation was not run |

---

## 7. Actions in dependency order

1. Stop. Do not train, do not edit manifests, do not freeze EXP-011.
2. Authorize or reject the nine-file omission and the new manifest directory.
3. If authorized, write the new manifests and run the preflight in section 5. Do not overwrite historical files.
4. Only after that preflight passes, decide whether the new split may be frozen.
5. If a clean published checkpoint is required, retrain EXP-004 seed 42, then EXP-005-weighted, EXP-007, and EXP-008. Retrain the other EXP-001–004 seeds that will appear in the three-seed table.
6. Rescore EXP-006, EXP-009, and EXP-010 on the frozen list after their parents exist.
7. Recompute EXP-011 exclusions against the frozen validation list, then run a separate EXP-011 preflight. Do not start it from this audit.
8. Leave Table 19's 501-image cells as the historical record.

## Protocol record

**Current state:** The pinned manifests still contain 2,016 and 501 paths and match the hashes in section 1. Eight same-photograph groups and one same-object pair cross that boundary. The eight glass photograph questions and the `glass2.jpg` photograph question are rejected. Five glass object-identity questions and the `glass2.jpg` object question stay unresolved and are not counted as confirmed leakage.

**Relevant requirements:** Protocol 2.A, 2.B, 2.C, and 8. Comments 9, 10, 12, 14, 15, 22, 24, and 25.

**Risk assessment:** Freezing the current split would publish checkpoints selected on leaked validation photographs. Omitting the nine files without retraining would change only a future score and would leave the saved checkpoints contaminated. Grouping every similar glass would change the glass counts without an identified instance.

**Evidence:** Section 1 hashes, `below_zncc_recovery.json`, the contact sheets in this directory, `candidates.json`, and `garbage_sha256_duplicates.json`.

**Decision:** **NO-GO** for freezing a corrected split.

**Next action:** Wait for an explicit authorization before any manifest edit or retraining.

**Retraining impact:** Required before a checkpoint may be described as selected without the eight photographs and the toothpaste pair. Not authorized by this audit. Avoidable only if the thesis keeps the 501-image runs as a contaminated historical record and does not claim a clean split. That choice is not made here.
