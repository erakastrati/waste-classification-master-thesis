# TACO annotation-coordinate and EXIF orientation audit

Date: 2026-11-26. Read-only. `prepare_taco.py` was not modified. No training crop was regenerated, no image was removed or relabeled, no category map was implemented, no TrashNet manifest was edited, no class weight was calculated, and no training was started. The 600-image Real World Dataset was not accessed.

## Current state

TACO has 1,500 source images and 4,784 annotations. Every image file named in `annotations.json` is on disk. There are 4,784 annotation records and, separately, 3,686 mapped crops whose unclipped box has both sides at least 48 pixels. The stored provenance file contains 3,601 of those crops. The other 85 are present in the annotation file and were not part of this orientation test.

`prepare_taco.py` opens each file with `Image.open`, reads the size of the raw pixel buffer, and crops with the COCO box. It does not read EXIF orientation.

## Coordinate convention

The COCO `width` and `height` are the display size, not a second geometry.

| EXIF orientation | Images | JSON size versus the raw buffer |
|---|---:|---|
| absent | 1,293 | equal |
| 1 | 46 | equal |
| 0 | 8 | equal |
| 3 | 1 | equal, because a 180-degree turn does not swap the axes |
| 6 | 149 | swapped: JSON size is the display size |
| 8 | 3 | swapped: JSON size is the display size |

Every annotation fits inside that display frame. The segmentation polygons follow the boxes exactly: 4,626 fit both frames because the box is small, and 158 fit only the display frame. None fits only the raw frame. None falls outside the display frame. 164 boxes extend outside the raw buffer, so the historical cropper clips them.

Visual check, on the same box numbers:

- Red overlay and the historical crop use the raw buffer.
- Blue overlay and the oriented crop use the EXIF display image.
- A third crop transforms the box into the raw buffer and then rotates that crop back. On the pilot, it matches the display crop. The two procedures are the same coordinate correction. One rotates the image first. The other moves the box.

Controls:

- `taco-i0000-a000001`, no EXIF tag. Both crops are the same glass bottle. Mean pixel difference after scaling is 0.
- `taco-i0346-a001136`, orientation 0. Both crops are the same clear bottle. Difference is 0.
- `taco-i0242-a000784`, orientation 6, box fits both frames. The historical crop is leaves. The display crop is a drink can.
- `taco-i0295-a000891`, orientation 6, box fits only the display frame. The historical crop is the wrong object and is clipped. The display crop is a clear plastic bottle.
- `taco-i0539-a001760`, orientation 8. The historical crop is grass. The display crop is a glass bottle.
- `taco-i0556-a001786`, orientation 8, box outside the raw frame. The display crop is rope. The historical crop is a clipped sliver.
- `taco-i0559-a001789`, orientation 3. The two crops differ (mean difference about 77 on a 0–255 scale). Both still look like foam. This one image is outside the 106. It is a 180-degree coordinate mismatch, not evidence that the historical crop is empty.

The annotations were drawn on the EXIF display view. Applying `ImageOps.exif_transpose` is not an assumption here. It is the display operation that puts the recorded box on the object. The same object is obtained by transforming the box onto the raw buffer.

## The 106 visually supported exclusions

Comparison sheets for all 88 crops from swapped-axis images are in `comparison_sheets/supported106_orient_01.png` through `supported106_orient_15.png`. The eight crops whose frames already match are in `supported106_no_rotation.png`. Labels are in `supported106_root_cause.csv`.

| Root cause | Crops | What the images show |
|---|---:|---|
| Orientation cropping defect, and the display crop shows the annotated object | 78 | The historical crop is background, or, in two cases, a different object. The display crop is the cup, bag, wrapper, film, foam, paper, or packet named by the annotation. |
| Orientation cropping defect, display crop still unclear | 10 | The historical region is wrong. The corrected crop is dark, blurred, or not clearly the named class. |
| Historical crop is the correct region, and it is background | 8 | No orientation tag, or orientation 1. The two crops are the same image. |
| Historical crop is the correct region, and the object is the wrong class | 10 | No orientation tag. The previous wrong-class reading refers to the correct pixels. |

The two crops previously called wrong-class because of what the historical crop showed are `taco-i0460-a001627` and `taco-i0679-a002184`. The display crop of the first is a foam cup. The display crop of the second contains crumpled paper. Those exclusion reasons described the wrong region.

The ten corrected crops that remain unclear are `taco-i0296-a000896`, `taco-i0301-a000926`, `taco-i0326-a001005`, `taco-i0326-a001006`, `taco-i0326-a001017`, `taco-i0326-a001025`, `taco-i0326-a001026`, `taco-i0335-a001103`, `taco-i0362-a001224`, and `taco-i0362-a001260`.

The eight genuine background crops are `taco-i0396-a001419`, `taco-i0280-a000865`, `taco-i0253-a000800`, `taco-i0363-a001278`, `taco-i0630-a002033`, `taco-i1430-a004563`, `taco-i1268-a003934`, and `taco-i1461-a004644`.

The ten genuine wrong-object crops are `taco-i0689-a002207`, `taco-i0112-a000380`, `taco-i0112-a000381`, `taco-i0853-a002639`, `taco-i0623-a001976`, `taco-i0305-a000932`, `taco-i0940-a002856`, `taco-i0112-a000386`, `taco-i0457-a001617`, and `taco-i0815-a002552`.

None of the 106 is approved for removal. Eighty-eight of them can be recovered, or at least can no longer be judged, until the crop uses the display coordinates. The other eighteen are real readings of the correct region, and they stay pending a separate decision.

## Dataset-wide effect

The defect is not limited to the 106.

| Quantity | Count |
|---|---:|
| Images whose JSON size is the swapped display size | 152 |
| Annotations on those images | 521 |
| Mapped crops on those images with both sides at least 48 pixels | 460 |
| Of those, boxes that do not fit the raw buffer and are clipped | 147 |

By mapped class, the 460 crops are plastic 250, trash 81, metal 37, glass 37, paper 31, and cardboard 24.

On the other 1,348 images, the raw buffer and the display frame have the same axes, or the tag is absent, 1, or 0. The historical cropper matches the annotation there. The single orientation-3 image is the exception noted above.

## Methodological impact

Historical TACO crop generation is valid for images whose raw buffer is the display frame. It is not valid for the 152 images with orientation 6 or 8. The cropper treats display-space boxes as raw-pixel boxes. Many of the apparent empty crops are that mismatch. Some are also clipped because the display box runs outside the raw buffer.

This reaches EXP-005, the TACO fine-tune, and therefore the parents of EXP-007, EXP-008, and EXP-011. The chain remains EXP-004 → EXP-005 → EXP-007 → EXP-008 → EXP-011. EXP-001 through EXP-004 do not use TACO. The category map is not the cause. A later coordinate correction would change which pixels those 460 crops contain, so duplicate comparisons and class counts from the historical crops would have to be rebuilt. Historical checkpoints stay historical. They are reproducible only with the same unrotated cropper, and that cropper selects the wrong region on these 152 images.

## Decision

NO-GO for approving any of the 106 exclusions.

The empty and wrong-class appearance of 88 crops is a coordinate mismatch. Approving those exclusions would delete annotations that land on the named object once the box is read in the display frame. The remaining 18 are a separate, smaller question and are not approved here.

Next action: wait for an explicit decision on whether TACO crops from the 152 rotated images should be regenerated in display coordinates before any exclusion list is reconsidered. No code, crop, manifest, or checkpoint changes until then.

Retraining impact: none in this step. A later approved coordinate correction would require new EXP-005, EXP-007, EXP-008, and EXP-011 runs.
