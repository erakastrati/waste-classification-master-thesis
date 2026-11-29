# Provisional TrashNet split — 2,016 / 492

Status: **verified as a provisional manifest. Not frozen. Training was not started.**

The directory was created from the existing deduplicated split. The 2,016/501 manifests were not edited. No image, checkpoint, prediction, registry entry, or Table 19 cell was changed. No model was trained or run. The 600-image set was not opened. EXP-011 was not frozen.

This authorization covered creation and verification only. It did not authorize a freeze.

## Decision for freezing

**NEEDS VERIFICATION.**

The nine requested exclusions are present, the training list is byte-identical to the approved 2,016-line list, and the targeted rescreen found no new copied frame. Exact file hashes being disjoint does not show that every cropped or recompressed copy has been found. The split stays provisional until that residual risk is accepted in writing or a further screen is authorized.

---

## 1. Manifest hashes

| File | SHA-256 |
|---|---|
| Old train, 2,016 lines, unchanged | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Old validation, 501 lines, unchanged | `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` |
| New train, byte-identical to the old train | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| New validation, 492 lines | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| Integrity record | `94eb1b78491e1ff12f838370032d8226383b5582b91bcab401812dfae641a6ee` |
| Targeted screen | `4042ec3a6b6916791810ecafe76047e310c9c3f2f19f4626074c5df6067e5ef4` |

New train order matches the old train order. New validation order is the old validation order with nine lines removed. No excluded file was added to training. The source dataset was not modified.

## 2. Excluded validation files

Each name occurred once in the old validation list, zero times in the new validation list, and zero times in training.

| Removed path |
|---|
| `data/trashNet-dataset/metal/metal11.jpg` |
| `data/trashNet-dataset/metal/metal141.jpg` |
| `data/trashNet-dataset/metal/metal394.jpg` |
| `data/trashNet-dataset/paper/paper306.jpg` |
| `data/trashNet-dataset/paper/paper349.jpg` |
| `data/trashNet-dataset/paper/paper53.jpg` |
| `data/trashNet-dataset/paper/paper68.jpg` |
| `data/trashNet-dataset/paper/paper89.jpg` |
| `data/trashNet-dataset/trash/trash130.jpg` |

## 3. Class counts

| Class | Old train | New train | Old validation | New validation |
|---|---:|---:|---:|---:|
| cardboard | 323 | 323 | 80 | 80 |
| glass | 400 | 400 | 100 | 100 |
| metal | 327 | 327 | 81 | 78 |
| paper | 471 | 471 | 117 | 112 |
| plastic | 385 | 385 | 96 | 96 |
| trash | 110 | 110 | 27 | 26 |
| Total | 2,016 | 2,016 | 501 | 492 |

The six-class names and order are unchanged. Metal validation fell by 3, paper by 5, and trash by 1.

Of the images that remain assigned, metal validation is 78/405 (19.26%), paper validation is 112/583 (19.21%), and trash validation is 26/136 (19.12%). The old split was 501/2,517 (19.90%). Cardboard, glass, and plastic shares are unchanged.

## 4. Leakage-group checks

| Check | Result |
|---|---|
| Path overlap | 0 |
| File SHA-256 overlap | 0 |
| Repeated file hash inside training | 0 |
| Repeated file hash inside validation | 0 |
| Eight training counterparts (`paper74`, `paper474`, `paper246`, `paper314`, `paper240`, `metal76`, `metal221`, `metal390`) | each once in training, none in validation |
| `trash131.jpg` | once in training, absent from validation |
| P038 `metal149.jpg` and `metal9.jpg` | both once in training, neither in validation |
| Eight photograph groups and the toothpaste pair | none cross the provisional split |

The groups no longer cross because the validation copy was removed. The training copy remains. That is the authorized correction. It is not a claim that no other near-duplicate exists.

## 5. Additional screen and remaining risk

The new boundary is the same 2,016 training images against the 492 validation images that remain. Previously unscored pairs were those with an eight-orientation hash distance of 7 or 8 and a 32×32 correlation below 0.60.

| Targeted check on this boundary | Result |
|---|---|
| Pairs at hash 7 or 8 and correlation below 0.60 | 443 |
| SIFT measured: all hash-7 pairs, and hash-8 pairs with correlation at least 0.50 | 319 |
| Maximum SIFT inliers in that slice | 3 |
| Pairs at SIFT 8 or above | 0 |
| Center-80% and center-60% crop hashes at distance 5 or less and crop correlation at least 0.90 | 31 unique pairs |
| Crop pairs at SIFT 8 or above | 0 |

No new copied frame was confirmed. The provisional files were not edited after this screen.

Still not measured:

- 124 pairs at hash distance 8 and correlation below 0.50.
- Hash distances 9–12 with correlation below 0.75, except where an earlier pass already measured them.
- Off-center crops outside the center-crop probes and the earlier half-image probes.
- Embedding search. That would be model inference and was not run.

Pairs that remain on opposite sides with SIFT 9–21, including `plastic83.jpg` / `plastic90.jpg` and `plastic420.jpg` / `plastic411.jpg`, were already inspected and rejected as different photographs. High thumbnail scores with SIFT 0 on `paper444.jpg`, `paper50.jpg`, and the clear glassware are the same low-texture false matches already rejected. Five glass instance questions and `glass2.jpg` / `glass183.jpg` remain unresolved as objects and rejected as identical frames.

## 6. Experiment impact

No experiment has loaded this directory. Completed runs, checkpoints, and Table 19 cells remain results on the 501-image list. Their selected epochs used that list, including the nine images removed here. Deleting those rows from a saved prediction file does not recover the epoch that would have been chosen.

| Experiment | Effect of this provisional list |
|---|---|
| EXP-001 through EXP-004, seeds 42, 123, and 456 | Historical 501-image runs stay as they are. A published result on 492 images requires retraining every seed that will be reported. Seed 42 of EXP-004 is the parent of the later chain |
| EXP-005-control, EXP-005-corrected, EXP-005-weighted | Training membership is unchanged, so training-label class weights do not change. Checkpoint selection used the 501. The weighted arm has to be retrained after a new EXP-004 seed 42 before it can be called clean |
| EXP-006 | Inference on the 501. Rescore only after a replacement parent. Comment 24, the 600-image rembg evaluation, stays open |
| EXP-007, then EXP-008 | Retrain in that order after EXP-005-weighted, if a clean checkpoint is required |
| EXP-009 and EXP-010 | Rescore after those parents. Current paired tests stay historical |
| EXP-011 | Not frozen. The nine removed validation files are no longer validation images. Garbage exclusions still have to be restated against this 492-image list before any fine-tune. `glass2.jpg` remains, and Comment 10 remains open |
| EXP-012 | Unchanged historical 505-image study. This directory does not make those six runs comparable |
| Registry and Table 19 | Not modified. The 501-image cells stay the record of the runs that produced them |

## 7. Committee comments

| Comment | State after this directory |
|---|---|
| 9. Stratified split, optimistic validation, three seeds | The 492-image list is no longer an exact 20% draw for paper, metal, and trash. The three published seeds are still the 501-image runs |
| 10. TACO, Garbage v2, biological waste, EXP-008 | Open. This directory does not approve a class map |
| 12. Duplicates across subsets | The nine known crossing files are out of validation. The 600-image comparison was not done |
| 14. Class weights | Unchanged for a later run that keeps this training list. EXP-001 through EXP-004 remain unweighted |
| 15. EXP-012 | Still the historical 505-image study |
| 18. Trash recall | A future rescore would use 26 trash validation images |
| 22. McNemar | Existing paired tests include the 501-image list |
| 24, 28, 35. The 600-image set | Not opened and not used for selection |

## 8. Protocol record

**Current state:** `trashnet_seed42_provisional_492` contains the unchanged 2,016-line training list and a 492-line validation list. The old manifests still hash to the values in section 1. The nine groups do not cross. A targeted screen of 319 previously unscored pairs and 31 crop pairs found no SIFT count above 3.

**Relevant requirements:** Protocol 2.A, 2.B, 2.C, and 8. Comments 9, 10, 12, 14, 15, 18, 22, and 24.

**Risk assessment:** Freezing this directory would make it the reference split while 124 low-similarity hash-8 pairs, wider hash distances, and off-center crops remain unmeasured. Training on it before a freeze decision would select checkpoints on a list that is still provisional. Existing checkpoints remain valid historical evidence for the 501-image runs and are not clean starting points for a 492-image claim.

**Evidence:** `integrity_checks.json` and `verification_report.md` in this directory. `audit/provisional_492_targeted_screen_2026_11_21/targeted_screen.json`.

**Decision:** **NEEDS VERIFICATION** for freezing the provisional split.

**Next action:** Stop. Wait for an explicit decision to accept the residual screen limits and freeze this directory, or to require another screen. That decision is separate from training.

**Retraining impact:** None now. Required later before any checkpoint is described as selected on these 492 images.
