# Decision report: 18 TACO crops

Status: proposed for a later decision. Not removed. All 18 are in `taco/included_manifest.csv`. All 18 have `pixel_relation = unchanged` in the orientation-corrected manifest, so the corrected crop is the same region previously inspected. None of the 236-record, 139-record, or 106-record lists was applied.

## Criterion

A crop can be proposed for removal only when the display-coordinate image has been inspected and one of these is true:

- The crop is background. It shows ground, vegetation, or another surface, and it does not show the annotated object.
- The crop shows a different object, and the annotated category is not visible.

Small size, occlusion, damage, dirt, blur, darkness, or a difficult view is not enough. An unclear crop stays in.

## The 18

Evidence sheet for the eight background crops: `results/retraining_2026/candidate_datasets/taco_display_coordinates_2026_11_26/contact_sheets/before_after_background.png`.

Evidence sheet for the ten wrong-object crops: `results/retraining_2026/candidate_datasets/taco_display_coordinates_2026_11_26/contact_sheets/before_after_wrong_class.png`.

The root-cause table is `results/retraining_2026/audit/taco_exif_coordinate_audit_2026_11_26/supported106_root_cause.csv`. Row-level paths and hashes are in `taco_eighteen_pending_decision.csv`.

| Review id | Finding | Annotation | Class | What the corrected crop shows |
|---|---|---|---|---|
| taco-i0396-a001419 | background | Foam food container | plastic | grass |
| taco-i0280-a000865 | background | Other plastic | plastic | asphalt |
| taco-i0253-a000800 | background | Paper cup | paper | gravel |
| taco-i0363-a001278 | background | Plastic film | plastic | a leaf |
| taco-i0630-a002033 | background | Plastic film | plastic | a plant stem |
| taco-i1430-a004563 | background | Plastic film | plastic | stones |
| taco-i1268-a003934 | background | Styrofoam piece | plastic | blue residue on wood |
| taco-i1461-a004644 | background | Tissues | paper | brown leaves |
| taco-i0689-a002207 | wrong object | Garbage bag | plastic | boxes and papers |
| taco-i0112-a000380 | wrong object | Glass cup | glass | printed plastic cups |
| taco-i0112-a000381 | wrong object | Glass cup | glass | printed plastic cups |
| taco-i0853-a002639 | wrong object | Other plastic | plastic | a tennis ball |
| taco-i0623-a001976 | wrong object | Other plastic wrapper | plastic | cardboard or paper |
| taco-i0305-a000932 | wrong object | Plastic film | plastic | a cigarette carton |
| taco-i0940-a002856 | wrong object | Styrofoam piece | plastic | a concrete tray |
| taco-i0112-a000386 | wrong object | Tissues | paper | a pink mat |
| taco-i0457-a001617 | wrong object | Tissues | paper | pink patterned material |
| taco-i0815-a002552 | wrong object | Tissues | paper | foam or cream with a utensil |

Class counts inside this list: plastic 10, paper 5, glass 2. No trash crop is in the list. The cigarette-carton crop does not change the decision to keep the Cigarette category as trash.

Ten other orientation-defect crops remain unclear and are not in this proposal. Seventy-eight orientation-defect crops were recovered and are not proposed for removal.

## Applying the same rule to the other datasets

Removing these 18 now would apply an image-level quality rule to TACO only. RealWaste, Household, and Garbage v2 have not been screened with the same rule. Their current candidates follow category folders only.

A consistent screen would use the same two findings, background or wrong object, on every included class of every dataset that will be trained. It would keep difficult, partial, and ambiguous images. It would record the image path, hash, and the visible evidence before any removal. It would not treat a clean product photograph and a litter crop differently by lowering the standard for one dataset. Until that screen exists, these 18 stay in the TACO candidate.
