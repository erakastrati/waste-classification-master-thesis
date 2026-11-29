# TACO source photographs against the frozen validation set

The frozen validation manifest was not modified. The 600-image Real World Dataset was not opened.

## Coverage

All 492 frozen validation images were queried against all 1,483 TACO source photographs that produced at least one orientation-corrected crop. Sources were opened with EXIF display orientation. Each source was indexed twice: the display image and a horizontal flip.

The search does not use the perceptual-hash gate. Descriptors are SIFT, at most 400 features, longest side 512. Matching is a FLANN KD-tree with 5 trees and 128 checks, Lowe ratio 0.75. A source enters RANSAC when it receives at least 6 unique ratio matches. Confirmation requires a similarity transform with at least 15 inliers, reprojection 3 px, and scale between 0.15 and 6. A weak band is 8 to 14 inliers.

Exact brute-force matching of all 492 by 1,483 pairs was not run. At the earlier audit rate that comparison is on the order of half a day. The alternative used here still queries every validation image against the full source index.

## Result

Two pairs reached the vote gate. Neither survived RANSAC.

| Validation | TACO source | Votes | Inliers | Reading |
| --- | --- | ---: | ---: | --- |
| `metal/metal392.jpg` | image 843, `batch_3/IMG_4919.JPG`, flipped | 9 | 0 | Can interior versus a street drain. Different photographs. |
| `plastic/plastic190.jpg` | image 621, `batch_15/000020.jpg` | 8 | 2 | Clear food tray versus a can under a palm frond. Different photographs. |

Confirmed matches: 0. Weak matches: 0.

## Nine low-keypoint validation images

The 400-feature pass could not test nine images because they had fewer than 10 keypoints. A second pass raised the cap to 2,000 features and the longest side to 768, again over all 1,483 sources and a horizontal flip. Results are in `low_keypoint_followup.json`.

| Image | Keypoints at 2,000 features | Outcome |
| --- | ---: | --- |
| cardboard110.jpg | 0 | No SIFT structure. Plain cardboard texture. |
| glass212.jpg | 9 | No source reached 6 votes. |
| metal12.jpg | 7 | No source reached 6 votes. |
| paper294.jpg | 1 | Too few points for the vote gate. |
| paper95.jpg | 7 | No source reached 6 votes. |
| plastic12.jpg | 6 | No source reached 6 votes. |
| plastic150.jpg | 4 | Below the 6-vote gate. |
| plastic2.jpg | 0 | No SIFT structure. Low-contrast translucent plastic. |
| plastic59.jpg | 3 | Too few points for the vote gate. |

Four of these nine were queried and produced no candidate. Five remain unresolved because SIFT does not produce enough stable points. A negative result on those five is not evidence that no TACO source contains them.

## Limitations

FLANN with 128 checks is approximate nearest neighbour, not an exact distance search. Rotations other than the indexed horizontal flip depend on SIFT's orientation assignment. A shared region smaller than the feature cap can be missed. Uniform or low-contrast images cannot be cleared by this method.

## Decision

No confirmed copy of a frozen validation photograph was found among the 1,483 TACO sources under this retrieval. The frozen split stays as it is. The five images with fewer than 6 keypoints stay an unresolved coverage limit.
