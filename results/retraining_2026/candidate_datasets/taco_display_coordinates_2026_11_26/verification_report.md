# Isolated TACO display-coordinate candidate

Generated 2026-11-26. The historical `src/data/prepare_taco.py`, `data/taco-prepared/` (3,601 JPEGs), the frozen TrashNet 2016/492 manifests, and all checkpoints were not modified. SHA-256 prefixes after the run still match the pre-run values: `prepare_taco.py` `f533a6f626109239`, `train.txt` `bc768a67584e2be3`, `val.txt` `4b82f0a68cbe0e30`.

## Reconciliation before implementation

The 106-record file is complete:

| Root cause | Records | Frame |
|---|---:|---|
| Orientation defect, display crop shows the annotated object | 78 | swapped axes |
| Orientation defect, display crop still unclear | 10 | swapped axes |
| Correct region, background | 8 | axes already match |
| Correct region, wrong object | 10 | axes already match |

88 + 18 = 106. An "88 plus 8" total leaves out the 10 wrong-object records. Those 10 are matching-frame crops, not swapped-axis crops. The coordinate convention does not depend on that wording, and it is unambiguous: every box fits the EXIF display frame, and the display crop lands on the annotated object in the controls.

Swapped-axis images: 149 with orientation 6 and 3 with orientation 8, 152 images, 521 annotations, 460 mapped crops with both sides at least 48 pixels. The orientation-3 image is separate: one annotation, `taco-i0559-a001789`, and it is not inside the 460.

Missing tags (1,293 images), orientation 0 (8 images), and orientation 1 (46 images) are identity cases. Orientation 0 is not a valid EXIF value. Those eight images have equal raw and JSON sizes, and their crops do not change if left unrotated. The corrected cropper does not rotate missing tags, 0, or 1. Values 2 through 8 are rotated with `ImageOps.exif_transpose` and the original box is then used once. Any other value would have stopped the run before writing.

## Candidate

Code: `src/data/prepare_taco_display_coordinates.py`.

Output: `results/retraining_2026/candidate_datasets/taco_display_coordinates_2026_11_26/crops/`.

The preflight checked all 1,500 images. After orientation, every image size matched the COCO width and height. No crop was written before that check passed.

The historical map, `int` truncation, 48-pixel minimum, and JPEG quality 90 are unchanged. Names include the annotation id so a crop can be traced. That does not change pixels. Food waste (7), Battery (2), and Shoe (7) are still present. The approved category policy was not applied. None of the 139, 106, or 18 crops was removed.

| Relation | Crops | Where |
|---|---:|---|
| Unchanged decoded pixels | 3,225 | no tag, orientation 0, or orientation 1 only |
| Modified | 376 | orientation 6: 372; orientation 8: 3; orientation 3: 1 |
| Newly eligible | 85 | orientation 6 only; the historical clip was empty |
| Unexpectedly missing | 0 | |

3,225 + 376 + 85 = 3,686. The on-disk historical set has 3,601 JPEGs, which is 3,686 minus the 85 empty clips. Every identity-orientation crop is unchanged. Every orientation 3, 6, or 8 crop changed. No identity crop changed.

| Class | Historical prepared | Candidate | Newly eligible |
|---|---:|---:|---:|
| cardboard | 266 | 272 | 6 |
| glass | 163 | 168 | 5 |
| metal | 461 | 462 | 1 |
| paper | 207 | 211 | 4 |
| plastic | 1,989 | 2,031 | 42 |
| trash | 515 | 542 | 27 |
| Total | 3,601 | 3,686 | 85 |

Six corrected crops are clipped by one pixel because the COCO box has a coordinate of -1 after `int` truncation. All six are identity-orientation crops, and their pixels match the historical crop. This is a pre-existing box edge, not an orientation defect.

Manifest, image census, JPEG SHA-256, and decoded-RGB SHA-256 are in `crop_manifest.csv` and `image_census.csv`. Run metadata is in `summary.json`.

## Reassessment of the 106

Using the saved corrected crops:

| Group | Crops | Pixel result |
|---|---:|---|
| Recovered annotated object | 78 | modified |
| Corrected crop still difficult or unclear | 10 | modified |
| Genuine background | 8 | unchanged |
| Genuine wrong-class object | 10 | unchanged |

The 78 include `taco-i0460-a001627`, whose corrected crop is a foam cup, and `taco-i0679-a002184`, whose corrected crop contains crumpled paper. The earlier wrong-class notes described the historical region.

The 10 unclear ids are unchanged from the audit: `taco-i0296-a000896`, `taco-i0301-a000926`, `taco-i0326-a001005`, `taco-i0326-a001006`, `taco-i0326-a001017`, `taco-i0326-a001025`, `taco-i0326-a001026`, `taco-i0335-a001103`, `taco-i0362-a001224`, `taco-i0362-a001260`.

The orientation-3 crop is modified. Both the historical region and the corrected crop show the styrofoam piece; the correction turns it 180 degrees. It was not an empty historical crop.

No exclusion was applied.

## Experiment impact

EXP-001 through EXP-004 do not use TACO. Their frozen-split results and the 2016/492 manifests are unchanged.

EXP-005 is the TACO fine-tune. EXP-007, EXP-008, and EXP-011 inherit that checkpoint. Training on this candidate would be a new EXP-005 and would require new EXP-007, EXP-008, and EXP-011 runs. Historical checkpoints remain the historical, unrotated-crop runs.

Duplicate comparisons and class weights built from `data/taco-prepared/` describe 3,601 crops, omit the 85, and use the wrong pixels for the 376 modified crops. They would have to be rebuilt after this candidate is adopted. They were not rebuilt here.

## Decision

GO for keeping this isolated candidate as a verified display-coordinate crop set.

NO-GO for replacing `data/taco-prepared/`, freezing a training manifest, removing crops, calculating class weights, or training. Those steps need a separate approval.
