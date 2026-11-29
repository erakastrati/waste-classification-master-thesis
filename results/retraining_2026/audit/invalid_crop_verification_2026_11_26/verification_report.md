# Verification of the 139 proposed invalid TACO crops

Date: 2026-11-26. Read-only. No category mapping was implemented, no image was removed, no manifest was edited, no class weight was calculated, no duplicate search was started, and no training was started. The frozen TrashNet 2016/492 manifests were not opened for editing. The 600-image Real World Dataset was not accessed.

## Current state

The proposal in `mapping_decision_2026_11_26/confirmed_invalid_crops.csv` contains 139 unique review IDs. The companion file `withheld_exclude_records.csv` contains 97 unique review IDs. The two sets do not overlap. Their union is exactly the 236 `EXCLUDE` verdicts stored in the nine visual-review files used for that split:

- `priority_review_effective_2026_11_26.csv`
- `ambiguous_review_batch1` through `batch6`
- `broad_review_verdicts_2026_11_26.csv`
- `name_specific_small_verdicts_2026_11_26.csv`

Every one of the 139 joins to one TACO annotation, one source file that exists on disk, and one provenance row. The provenance box matches the crop that `prepare_taco.py` would cut: integer truncation of the COCO box, clipped to the pixel size returned by `Image.open` without an EXIF transpose. None of the 139 belongs to Food waste, Battery, or Shoe, so none is already removed by the approved category policy.

Of the 139 source images, 101 carry EXIF orientation 6, 2 carry orientation 1, and 36 have no orientation tag. The historical cropper does not apply that tag. The contact sheets use the same unrotated pixels the trainer would save.

## Visual partition

All 139 crops are on `contact_sheets/invalid_01.png` through `invalid_12.png`. Crops whose stored sentence was weak, or whose thumbnail contradicted that sentence, were reopened at larger size under `disputed_crops/`. The partition is in `verification_classification.csv`.

| Verdict | Crops | Action |
|---|---:|---|
| Confirmed background or empty | 94 | The frame is ground, vegetation, pavement, stone, wood, water, or a blank texture. No waste object of the annotated class is visible. |
| Confirmed wrong six-class object | 12 | A different recognizable object is present, and the TrashNet class implied by the original map does not match it. |
| Unresolved | 19 | Partial, small, blurred, or a TACO subcategory error whose six-class label is unchanged. Not an exclusion. |
| Rejected: annotated object is present | 14 | The stored justification is not supported. The crop remains a candidate of its mapped class. |

94 + 12 = 106 would be the only visually supported exclusions. 19 + 14 = 33 of the proposed 139 must not be removed on this evidence. Nothing has been removed.

### Rejected: the object is present (14)

These stay in TACO. Plastic 13, metal 1.

- `taco-i0141-a000513` Plastic film. Translucent crumpled film among twigs. The stored "dry twigs, no film" note is not supported.
- `taco-i0310-a000938` Other plastic wrapper. A printed wrapper corner is in the frame.
- `taco-i0355-a001196` Disposable plastic cup. A white plastic object enters the right edge.
- `taco-i0362-a001240` Plastic film. A clear plastic bag lies among the leaves.
- `taco-i0392-a001404` Other plastic wrapper. Plastic packaging is visible under the grass.
- `taco-i0513-a001717` Plastic film. Clear film lies on the wood chips.
- `taco-i0553-a001783` Styrofoam piece. A white foam piece lies on the gravel.
- `taco-i0565-a001796` Plastic film. Blue film is visible in the upper corner.
- `taco-i0674-a002167` Garbage bag. A black bag is visible behind the leaves.
- `taco-i0963-a002897` Disposable food container. The crop is a clear plastic food tray. The stored packet-versus-container note is not supported.
- `taco-i1136-a003474` Aluminium foil. The crop is crinkled foil. The stored "dark brown strip" note is not supported.
- `taco-i1239-a003835` Garbage bag. Tied black bags fill the crop. The stored "blank frame" note describes the sheet margin.
- `taco-i1239-a003836` Garbage bag. A tied black bag fills the crop.
- `taco-i1490-a004754` Plastic film. A white plastic bag is tangled in the twigs.

Sheet: `contact_sheets/review_rejected_object_present.png`.

### Unresolved (19)

Not excluded. Partial visibility, small size, blur, or a subcategory mismatch that does not change the six-class label are not removal reasons.

- `taco-i0185-a000611` Other plastic. Sunglasses. A different object, and the mapped class is still plastic.
- `taco-i0186-a000618` Other plastic wrapper. Small blurred yellow-white form. Not resolved.
- `taco-i0308-a000935` Crisp packet. Torn blue-and-yellow printed packaging. It may be the packet.
- `taco-i0331-a001077` Other plastic wrapper. The stored note is only a tiny speck.
- `taco-i0332-a001078` Other plastic wrapper. Leaves with a small blue-white speck.
- `taco-i0334-a001096` Other plastic. A grey cylinder crosses the plants.
- `taco-i0362-a001231` Other plastic wrapper. Leaves with a small fragment that may be packaging.
- `taco-i0420-a001488` Plastic film. A toothpaste tube on plastic packaging. Both map to plastic.
- `taco-i0563-a001793` Plastic film. Grass with a printed barcode label at the edge.
- `taco-i0571-a001805` Other plastic. A thin pale fragment in the plants.
- `taco-i0611-a001917` Paper bag. Stones and straw, with a paper fragment at the corner.
- `taco-i0630-a002040` Tissues. Crumpled brown paper. It may be tissue.
- `taco-i0653-a002112` Plastic film. A clear curved object on the soil. It may be film.
- `taco-i0694-a002223` Plastic film. A plastic cup with a film lid. The six-class label remains plastic.
- `taco-i0763-a002365` Plastic film. A blurred transparent object on dark ground.
- `taco-i0835-a002592` Disposable food container. A sealed plastic snack pack. The six-class label remains plastic.
- `taco-i0941-a002857` Styrofoam piece. Soil with a small white particle.
- `taco-i1039-a003098` Paper bag. A small cardboard tube. Paper bag and toilet tube both map to cardboard.
- `taco-i1064-a003152` Disposable plastic cup. Blurred printed packaging. Not clear enough to reject the cup.

Sheet: `contact_sheets/review_unresolved.png`.

### Confirmed wrong six-class object (12)

- `taco-i0112-a000380` and `taco-i0112-a000381` Glass cup. Printed plastic cups. Mapped class glass is wrong.
- `taco-i0112-a000386` Tissues. A pink textured mat. Mapped class paper is wrong.
- `taco-i0305-a000932` Plastic film. A cigarette carton, which is paper or cardboard, not film. The cigarette-scope clause in the stored note is not an adopted exclusion reason. The cigarette category itself stays trash.
- `taco-i0457-a001617` Tissues. Pink patterned material, not tissue.
- `taco-i0460-a001627` Foam cup. A labeled glass bottle. Mapped class plastic is wrong.
- `taco-i0623-a001976` Other plastic wrapper. Torn cardboard or heavy paper.
- `taco-i0679-a002184` Paper bag. Rusted metal.
- `taco-i0689-a002207` Garbage bag. Cardboard boxes and papers.
- `taco-i0815-a002552` Tissues. White foam or cream with a utensil, not tissue.
- `taco-i0853-a002639` Other plastic. A tennis ball.
- `taco-i0940-a002856` Styrofoam piece. A concrete or stone tray.

Sheet: `contact_sheets/review_confirmed_wrong_class.png`.

### Confirmed background or empty (94)

The stored sentence is kept as the justification where the re-inspection agreed. One correction of wording, not of the verdict: `taco-i0362-a001224` was stored as "Dark blank frame" and the crop is dry leaves, with no wrapper. It remains background. Row-level sentences and sheet cells are in `verification_classification.csv`.

## Per-class counts

Usable TACO crops in provenance, before the category policy: 3,601.

| Class | Original usable | After approved category policy | If all 139 were removed | If only the 106 visually supported crops were removed |
|---|---:|---:|---:|---:|
| cardboard | 266 | 266 | 261 | 263 |
| glass | 163 | 163 | 161 | 161 |
| metal | 461 | 461 | 460 | 461 |
| paper | 207 | 207 | 192 | 193 |
| plastic | 1,989 | 1,989 | 1,873 | 1,902 |
| trash | 515 | 499 | 499 | 499 |
| Total | 3,601 | 3,585 | 3,446 | 3,479 |

The category policy removes 16 trash crops (Food waste 7, Battery 2, Shoe 7) and nothing else. The 139 proposal would then remove plastic 116, paper 15, cardboard 5, glass 2, metal 1. That arithmetic is correct as a description of the proposal, and it is not a verified removal. The foil crop in the metal count is real foil and stays. The visually supported reduction is plastic 87, paper 14, cardboard 3, glass 2, metal 0, trash 0.

These totals are semantic candidate counts. They are not training counts. Duplicate filtering has not been run. Class weights have not been calculated.

## Other datasets

The same image-level rule has not been applied to RealWaste, Household, or Garbage v2. Those collections are folder images, not bounding-box crops, and they have no equivalent list of empty frames or wrong-object frames. Removing TACO crops while leaving the other three collections unscreened is a methodological inconsistency. It is reported here. Those datasets were not modified.

## Experiment impact

The recorded checkpoint chain is EXP-004 → EXP-005 → EXP-007 → EXP-008 → EXP-011. EXP-005 is the TACO fine-tune. Any later removal of TACO crops changes the EXP-005 training set and therefore the parent of EXP-007, EXP-008, and EXP-011. EXP-008 still directly includes TrashNet, TACO, and Household. RealWaste remains inherited through the EXP-007 checkpoint, not loaded again. Historical checkpoints were selected with overlapping validation and are not clean parents. EXP-001 through EXP-004 do not use TACO and are unchanged. No checkpoint was selected or replaced.

## Decision

NO-GO for removing the 139 proposed crops.

The identifier, path, annotation, class, and provenance checks pass. The visual check does not. Fourteen crops contain the annotated object, and nineteen more are partial, small, blurred, or subcategory mismatches that do not correct the six-class label. The proposal cannot be applied as written.

Next action: wait for an explicit decision on whether any reduced subset may be removed. No dataset, manifest, checkpoint, or weight is changed until that decision.
