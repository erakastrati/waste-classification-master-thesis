# TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21

Status: **frozen. Training is not authorized.**

This directory is the versioned freeze of the audited TrashNet split. The provisional directory and the 501-image manifests were not edited. No trainer, checkpoint, prediction, registry entry, or Table 19 file was edited. No model was trained or run. The 600-image set was not opened.

## Authorization

Explicit user authorization on 21 November 2026, limited to this split freeze.

## Manifests

| Role | Path | Count | SHA-256 |
|---|---|---:|---|
| Training | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt` | 2,016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Validation | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |

Training is byte-identical to `results/retraining_2026/manifests/trashnet_seed42_dedup/train.txt`. Validation is that directory's 501-line `val.txt` (`b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`) with nine lines removed, order preserved.

| Class | Train | Validation |
|---|---:|---:|
| cardboard | 323 | 80 |
| glass | 400 | 100 |
| metal | 327 | 78 |
| paper | 471 | 112 |
| plastic | 385 | 96 |
| trash | 110 | 26 |
| Total | 2,016 | 492 |

## Nine omitted validation files

- `data/trashNet-dataset/metal/metal11.jpg`
- `data/trashNet-dataset/metal/metal141.jpg`
- `data/trashNet-dataset/metal/metal394.jpg`
- `data/trashNet-dataset/paper/paper306.jpg`
- `data/trashNet-dataset/paper/paper349.jpg`
- `data/trashNet-dataset/paper/paper53.jpg`
- `data/trashNet-dataset/paper/paper68.jpg`
- `data/trashNet-dataset/paper/paper89.jpg`
- `data/trashNet-dataset/trash/trash130.jpg`

None of these paths is in the frozen training list.

## Policy

Photograph-level independence: a copied frame, including rotation, reflection, resize, and recompression, does not cross the split. The training copy stays. The validation copy is omitted.

Confirmed same-object rule: P038 `metal149.jpg` and `metal9.jpg` are both in training. `trash131.jpg` is in training and `trash130.jpg` is on neither side. Unresolved object identity is not a confirmed group and was not used to remove any further file.

Path overlap is 0. Exact file SHA-256 overlap is 0.

## Accepted limitations

These are disclosures, not a claim that every possible duplicate was excluded.

- `plastic360.jpg` and `plastic313.jpg` (training) and `plastic421.jpg` (validation) are different photographs of a green bottle whose physical identity is unresolved.
- Glass object identity remains unresolved for glass187/glass12, glass180/glass191, glass187/glass191, glass187/glass4, glass5/glass4, and glass183/glass2.
- Local-feature retrieval was a top-5 vote, not an all-pairs search.
- Nine low-keypoint validation images were screened without treating missing SIFT keypoints as proof of uniqueness: cardboard110, glass212, metal12, paper294, paper95, plastic12, plastic150, plastic2, plastic59.
- Crop search did not cover regions below 55% of the frame.
- Perspective, non-uniform warps, and other non-similarity transforms were not exhaustively searched.
- The frozen claim is photograph-level independence, not object-level independence.

## What remains unauthorized

The trainers still require the 501-image validation hash `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`. Retargeting them is a separate authorization. EXP-001 through EXP-012 were not run. EXP-011 stays blocked. The 600-image set stays closed.
