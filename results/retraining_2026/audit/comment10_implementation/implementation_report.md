# Committee Comment 10 — implementation record

Status: **OPEN.** All four corrected datasets are written and match the approved counts. The thesis text has not been updated, so Committee Comment 10 is not resolved. No training has been started.

This file does not replace the historical experiment record.

## Historical behavior

The historical prepared folders are unchanged:

- `data/taco-prepared` — 3,601 crops
- `data/realwaste-prepared` — the historical copy of RealWaste, including Textile Trash
- `data/local_train` — 7,500 Household `real_world` images
- `data/garbage-v2-prepared` — 12,259 recompressed images

Historical EXP-008, `src/training/train_object_centric.py`, loaded 2,022 shuffled TrashNet training images, 3,601 TACO crops, and 7,500 Household images: 13,123. RealWaste was not loaded. It was already inside the parent checkpoint `results/efficientnet_realwaste/efficientnet_realwaste.keras`. Plastic was 5,382 of the 13,123 loaded images. There was no sampler. The class-weight formula used a different set of counts, and those six weights sum to 13,120. Validation was the unshuffled 505-image TrashNet split. 395 of those 505 images were also in the shuffled training membership.

## Corrected outputs

Created by `src/data/prepare_comment10.py`. Original sources and the historical prepared folders were not overwritten.

| Dataset | Path | Images |
|---|---|---:|
| TACO | `data/comment10_corrected/taco/` | 2,827 |
| RealWaste | `data/comment10_corrected/realwaste/` | 3,587 |
| Household | `data/comment10_corrected/household/` | 4,750 |
| Garbage v2 | `data/comment10_corrected/garbage_v2/` | 5,238 |

Machine-readable records:

- `results/retraining_2026/audit/comment10_implementation/provenance.jsonl` — 27,265 source rows
- `results/retraining_2026/audit/comment10_implementation/summary.json`
- `results/retraining_2026/audit/comment10_implementation/garbage_sha256_duplicates.json` — 438 exact validation copies and 1,776 exact training copies
- `results/retraining_2026/audit/comment10_implementation/garbage_validation_same_source.json` — the 11 confirmed same-source links
- `results/retraining_2026/audit/comment10_implementation/validation_near_copies/` — contact sheet and measurements for those 11 pairs

Every provenance row has one final target or one exclusion reason, not both. TACO exclusions use the source filename together with the annotation id. Annotation ids 309 and 4040 each occur twice in the TACO file, on different images, so the id alone is not an identifier.

### Counts

| Dataset | cardboard | glass | metal | paper | plastic | trash | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| TACO | 198 | 163 | 455 | 105 | 747 | 1,159 | 2,827 |
| RealWaste | 461 | 420 | 790 | 500 | 921 | 495 | 3,587 |
| Household | 500 | 750 | 1,000 | 750 | 1,750 | 0 | 4,750 |
| Garbage v2 | 1,024 | 1,367 | 532 | 767 | 1,146 | 402 | 5,238 |

Household has no `trash` directory. The six Household categories that the old script mapped to trash are excluded, and the bag folders were excluded as catalog images.

All four totals match the approved expected counts.

### Exclusion counts

TACO, from 3,601 accepted crops. 774 excluded, 2,827 written.

| Reason | Crops |
|---|---:|
| Unlabeled litter | 333 |
| Other plastic | 198 |
| Cigarettes | 139 |
| Drink cartons | 42 |
| Rope and strings | 27 |
| Food waste | 7 |
| Shoes | 7 |
| Foam cups that are not cups | 7 |
| Blister packs | 7 |
| Polypropylene sacks | 3 |
| Batteries | 2 |
| Ambiguous tube fragments | 2 |

The six verified foam-cup crops, annotation ids 196, 197, 2055, 2166, 3028, and 3814, are in `taco/trash`. The two excluded tube fragments are annotation ids 2994 (`batch_5/000105.JPG`) and 4043 (`batch_8/000001.jpg`).

RealWaste: 318 Textile Trash images excluded. 3,587 written.

Household: 2,750 excluded (1,000 organic, 500 apparel, 500 catalog bags, 500 catalog foam, 250 catalog paper cups). 4,750 written.

## Biological waste

Garbage `biological` contains 699 images. The corrected rule excludes the folder. None of those 699 files is an exact SHA-256 match of an approved TrashNet training or validation image, so this exclusion is not a duplicate removal. The TrashNet trash inventory contains five food-fragment files. That is not a basis for labeling 699 biological images as trash.

Garbage semantic exclusions, recorded separately from the duplicate removals: biological 699, battery 756, apparel 3,341. Total 4,796. None of those files is an exact copy of an approved TrashNet training or validation image.

## Garbage v2 duplicate removal

The exact SHA-256 comparison against `trashnet_seed42_dedup/train.txt` and `val.txt` was regenerated before the copy. It found 438 validation copies and 1,776 training copies. No Garbage file matches both splits. Those two groups use the exclusion reasons `duplicate_validation_copy` and `duplicate_training_copy`.

The other 11 validation images were verified one by one in `validation_near_copies/`. Each is the same photograph as one approved validation file, with a different SHA-256. They use the separate reason `duplicate_validation_same_source`. Each provenance row stores the approved validation path. `paper_518.jpg` is also byte-identical to excluded `paper284.jpg`, and `paper_706.jpg` is byte-identical to excluded `paper390.jpg`. The link used for removal is the approved validation image, `paper180.jpg` and `paper185.jpg`.

| Exclusion reason | Files |
|---|---:|
| `duplicate_validation_copy` | 438 |
| `duplicate_validation_same_source` | 11 |
| `duplicate_training_copy` | 1,776 |
| Semantic exclusions | 4,796 |
| Kept | 5,238 |

After the copy, every written file was hashed again. None of those hashes matches an approved manifest file or an excluded duplicate. The 5,238 output names match the kept provenance rows. The training copies by source folder are cardboard 308, glass 289, metal 320, paper 457, plastic 360, trash 42. The exact validation copies by source folder are cardboard 79, glass 72, metal 78, paper 109, plastic 91, trash 9. The 11 same-source files are 8 glass and 3 paper.

## Approved TrashNet manifests

Unchanged after the run:

- Training: 2,016 lines, SHA-256 `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549`
- Validation: 501 lines, SHA-256 `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`
- Overlap: 0

The held-out 600-image set was not read.

## Corrected methodology and lineage

A later corrected fine-tune uses `data/comment10_corrected/` and the approved 2,016/501 manifests. It starts from the same-seed EXP-004 `published.keras`. It does not load `results/efficientnet_taco/efficientnet_taco.keras` or the completed EXP-005 TACO checkpoint. That completed arm was trained on the historical 3,601-crop folder.

No training was started. EXP-007 remains NO-GO until its own preflight is approved. The four corrected datasets are complete. Committee Comment 10 stays open until the thesis text is updated. A corrected fine-tune still requires its own preflight and explicit authorization.
