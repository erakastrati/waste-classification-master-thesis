# Eleven Garbage v2 validation near-copies

Read-only check. No Garbage prepared directory was created. The approved TrashNet manifests were not edited.

The 11 candidates are the non-byte-identical pairs from the earlier screen: dHash distance at most 1 and 64×64 ZNCC at least 0.9908, against `trashnet_seed42_dedup/val.txt`. Each pair was measured again on the original files. Contact sheet: `contact_sheet.png` in this directory. Numeric record: `pair_metrics.json`.

Columns in the sheet, left to right: Garbage original, approved TrashNet validation image, absolute difference after resizing Garbage to the TrashNet size. The difference is multiplied by 6 so faint residuals are visible.

## Classification

All 11 are **CONFIRMED SAME SOURCE IMAGE**. None is DISTINCT. None is INCONCLUSIVE.

A same-source decision here means one photograph stored in two files. Similar bottles or similar magazine pages photographed separately would not pass a sub-pixel homography with a mean absolute difference near 1 on a 0–255 scale.

| # | Garbage file | TrashNet validation file | Sizes | SHA-256 equal | dHash | ZNCC after resize | Mean abs. diff. | SIFT inliers | Class |
|---|---|---|---|---|---:|---:|---:|---|---|
| 1 | `glass/glass_1516.jpg` | `glass/glass130.jpg` | 640×640 vs 512×384 | no | 0 | 0.9997 | 0.74 | 113/133 | CONFIRMED SAME SOURCE IMAGE |
| 2 | `glass/glass_1658.jpg` | `glass/glass146.jpg` | 640×640 vs 512×384 | no | 0 | 0.9997 | 0.76 | 75/96 | CONFIRMED SAME SOURCE IMAGE |
| 3 | `glass/glass_456.jpg` | `glass/glass172.jpg` | 640×640 vs 512×384 | no | 0 | 0.9992 | 0.71 | 68/87 | CONFIRMED SAME SOURCE IMAGE |
| 4 | `glass/glass_203.jpg` | `glass/glass359.jpg` | 640×640 vs 512×384 | no | 0 | 0.9974 | 1.65 | 673/702 | CONFIRMED SAME SOURCE IMAGE |
| 5 | `glass/glass_1657.jpg` | `glass/glass490.jpg` | 640×640 vs 512×384 | no | 0 | 0.9989 | 0.81 | 132/139 | CONFIRMED SAME SOURCE IMAGE |
| 6 | `glass/glass_1334.jpg` | `glass/glass50.jpg` | 640×640 vs 512×384 | no | 0 | 0.9990 | 1.03 | 278/292 | CONFIRMED SAME SOURCE IMAGE |
| 7 | `glass/glass_1180.jpg` | `glass/glass500.jpg` | 640×640 vs 512×384 | no | 0 | 0.9990 | 0.82 | 173/188 | CONFIRMED SAME SOURCE IMAGE |
| 8 | `glass/glass_1372.jpg` | `glass/glass87.jpg` | 640×640 vs 512×384 | no | 0 | 0.9992 | 1.07 | 276/303 | CONFIRMED SAME SOURCE IMAGE |
| 9 | `paper/paper_518.jpg` | `paper/paper180.jpg` | 512×384 vs 512×384 | no | 1 | 0.9777 | 10.33 | 141/153 | CONFIRMED SAME SOURCE IMAGE |
| 10 | `paper/paper_706.jpg` | `paper/paper185.jpg` | 512×384 vs 512×384 | no | 1 | 0.9744 | 15.75 | 384/399 | CONFIRMED SAME SOURCE IMAGE |
| 11 | `paper/paper_583.jpg` | `paper/paper214.jpg` | 640×640 vs 512×384 | no | 0 | 0.9961 | 3.80 | 1406/1510 | CONFIRMED SAME SOURCE IMAGE |

Every TrashNet path is in the approved validation manifest and not in the training manifest. None of the 11 Garbage paths is in the exact SHA-256 validation list (438) or the exact training list (1,776).

## Why the glass pairs and pair 11 are the same photograph

The Garbage file is square and the TrashNet file is 4:3. After a Lanczos resize of the Garbage image to 512×384, the frames align. Median SIFT reprojection error is 0.17–0.43 pixels. The brightened difference image shows compression and resampling edges, not a shifted object or a different background. The aspect-ratio change is a resize of one file. It is not a second photograph of a similar object.

## Why pairs 9 and 10 look less identical in the sheet

`paper_518.jpg` is byte-identical to `data/trashNet-dataset/paper/paper284.jpg` (SHA-256 `08d8d85108c138824c66df05dce02dde50342d846881f4de81f4a64c8acd3391`, 14,859 bytes). `paper284.jpg` is excluded from the approved split as the redundant copy of validation `paper180.jpg` (group P005).

`paper_706.jpg` is byte-identical to `data/trashNet-dataset/paper/paper390.jpg` (SHA-256 `dd00e15032cd6170cabab90835752a890c665c8be1b4595629adbba4c35ed38e`, 18,315 bytes). `paper390.jpg` is excluded as the redundant copy of validation `paper185.jpg` (group P003).

The larger difference against `paper180.jpg` and `paper185.jpg` is the same re-encoding already recorded inside TrashNet. The Garbage file is an exact copy of the excluded sibling, and that sibling is the same photograph as the retained validation image.

## Revised counts

| Group | Count |
|---|---:|
| Exact SHA-256 copies of the approved validation manifest | 438 |
| Confirmed same-source validation images whose file hash differs | 11 |
| Validation images to exclude from Garbage training | 449 |
| Exact SHA-256 copies of the approved training manifest | 1,776 |
| Distinct among these 11 | 0 |
| Inconclusive among these 11 | 0 |

The 449 is the sum of the two measured groups. It was not adjusted to match the earlier audit.

If preparation later applies the approved semantic exclusions (biological 699, battery 756, clothes 1,892, shoes 1,449) and removes both duplicate groups, the remaining count is 5,238:

| Class | Images |
|---|---:|
| cardboard | 1,024 |
| glass | 1,367 |
| metal | 532 |
| paper | 767 |
| plastic | 1,146 |
| trash | 402 |
| Total | 5,238 |

Glass falls by 8 and paper by 3 relative to an exact-hash-only removal. Those 11 files sit in kept class folders, so they would otherwise remain in the prepared set.

## Recommendation

**Current state:** the 11 pairs are verified. Garbage images have not been written.  
**Relevant requirements:** confirmed same-source validation images stay out of Garbage training. Exact hashes and same-source copies are recorded separately.  
**Risk:** leaving these 11 in a future Garbage training set would repeat 11 approved validation photographs.  
**Evidence:** this directory.  
**Decision:** GO to prepare Garbage Classification v2 only after explicit approval of these 11 exclusions together with the 438 exact validation copies and the 1,776 exact training copies. NO-GO for training. EXP-007 remains NO-GO. Committee Comment 10 remains OPEN.  
**Next action:** wait for that approval.  
**Retraining impact:** none from this check.
