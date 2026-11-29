# Five low-texture validation images against TACO sources

The frozen validation manifest was not modified. All 1,483 TACO source photographs were compared with all five images.

## Method

Each source was opened in its EXIF display orientation, converted to grayscale, and limited to a longest side of 192. Each validation image was compared under eight orientations: rotations of 0, 90, 180, and 270 degrees, both flips, and both diagonal transposes.

Two scores were computed. Whole-frame normalized cross-correlation resizes both images to 48 by 48. Multi-scale template matching uses `TM_CCOEFF_NORMED` at scales 0.30, 0.45, 0.60, 0.75, and 0.90, in both directions: the validation image inside the source, and the source inside the validation image.

A whole-frame score of at least 0.90, or a template score of at least 0.85, was labeled strong. Scores of 0.75 and 0.72 were the review thresholds. A score below those lines is not evidence of independence.

## Result

No whole-frame score reached 0.90. Template scores above 0.85 were common, and they were not unique.

| Validation image | Pixel standard deviation | Best whole-frame score | Best template score | Sources at or above 0.85 |
| --- | ---: | ---: | ---: | ---: |
| cardboard110.jpg | 17.84 | 0.869 | 0.977 | 291 |
| paper294.jpg | 30.53 | 0.875 | 0.970 | 270 |
| plastic2.jpg | 8.59 | 0.841 | 0.916 | 254 |
| plastic59.jpg | 24.80 | 0.823 | 0.880 | 47 |
| plastic150.jpg | 7.49 | 0.766 | 0.847 | 18 |

The highest pair for each image was inspected. `cardboard110.jpg` is a plain cardboard surface; its highest source is a food pouch on a white table. `paper294.jpg` is a blank sheet; its highest source is soap packaging. `plastic59.jpg` is a translucent bottle; its highest source is a person holding a cup. `plastic150.jpg` is a small white plastic piece; its highest reverse match is a stack of letters. These are different photographs. The high scores come from matching a low-contrast region to another low-contrast region.

## What this does not show

A crop smaller than 30 percent of the frame, a perspective change, or a detail lost at 192 pixels can still be missed. Because hundreds of unrelated sources exceed the template threshold, a high score on these five images is not a confirmed copy, and a lower score is not proof that no TACO source contains them.

## Decision

No confirmed validation copy was found. The five images remain unresolved by a discriminative test. The frozen split is unchanged.
