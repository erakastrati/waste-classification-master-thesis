# TACO quality candidate

Status: proposed, not frozen. The 3,670-image category-policy manifest is unchanged. No crop file was deleted.

## Criterion

A crop is excluded only when the orientation-corrected region shows none of the annotated object, or shows a different object. Blur, damage, occlusion, small size, and a difficult view are not grounds for exclusion.

This review covers the 18 crops already confirmed in `taco_eighteen_pending_decision.csv`. It is not an exhaustive manual inspection of TACO, and the same inspection was not applied to RealWaste, Household, or Garbage v2.

## What was removed from the candidate

Eight background crops and ten wrong-object crops. The ten unclear crops stay in the candidate, as do the crops recovered after the orientation correction.

| Class | Removed | Remaining of 3,670 |
| --- | ---: | ---: |
| Cardboard | 0 | 272 |
| Glass | 2 | 166 |
| Metal | 0 | 462 |
| Paper | 5 | 206 |
| Plastic | 11 | 2020 |
| Trash | 0 | 526 |
| Total | 18 | 3652 |

Image-level observations are in `excluded_quality_crops.csv`. Contact sheets from the orientation candidate remain at `taco_display_coordinates_2026_11_26/contact_sheets/`.

## Decision

GO for keeping this directory as an unfrozen candidate. NO-GO for freezing it or treating the rest of the datasets as manually screened.
