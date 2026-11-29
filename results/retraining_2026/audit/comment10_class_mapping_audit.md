# Committee Comment 10 — class-mapping audit

Status: **NOT RESOLVED.**

This file records evidence and recommendations. It does not approve a mapping change, modify a dataset, or authorize EXP-007.

Date of the counts: 21 November 2026. The 600-image Real World Dataset was not opened. The six classes remain cardboard, glass, metal, paper, plastic, and trash.

## What this file is allowed to claim

Verified facts come from the preparation scripts, the annotation file, the local image folders, the approved 2,016/501 manifests, and the visual review of all 137 TrashNet `trash` images. Proposed targets are not implemented. Review rows stay at their current target in the provisional totals, and those totals are therefore not a final training set.

The visual review is recorded in `audit/trashnet_trash_class/contact_sheet_page_1.png` through `contact_sheet_page_4.png`. The class is mostly used packaging: 58 printed wrappers or foil packets, 32 crumpled paper or tissue sheets, and 20 clear plastic films or bags. It also contains 10 disposable cups, 8 personal-care items, 5 food-fragment files, 3 foam sheets, and 1 mixed carton. No battery, cigarette, garment, or shoe was identified. Those group counts are a visual inventory. They are not a chemical assay of metallized wrappers.

Matching that inventory is not the same as having one consistent material rule. TrashNet puts many wrappers and some cups and foam in `trash`. TACO puts film, wrappers, and styrofoam in `plastic`, and paper cups in `paper`. Household puts paper cups in `plastic`. A future map has to choose which rule it is following.

## Committee Comment 10

| Requirement | Evidence now available | Status |
|---|---|---|
| Complete original-to-target maps for TACO, RealWaste, Household, and Garbage v2 | Sections below, taken from the preparation scripts and local files | Drafted, not approved |
| Exact image counts per target class after filtering | Current prepared counts are verified. Provisional counts apply only the unapproved EXCLUDE list | Drafted, not approved |
| Explicit justification or correction of `biological` to `trash` | `prepare_garbage_v2.py` maps `biological` to `trash` (699 images). The RealWaste notes say Food Organics and Vegetation were removed because they are not TrashNet classes. Those folders are absent from `data/realwaste-dataset/`. The 137 trash images contain five food fragments, not a biological class | Recommendation drafted. The correction is not approved, so the requirement is open |
| Actual EXP-008 composition, balancing, and validation | Reconstructed from `train_object_centric.py` in the section below. The run was neither class-balanced nor free of train/validation overlap | Documented. The corrected replacement has not been run |

Comment 10 stays open. A written table does not close it while the EXCLUDE list and the REVIEW rows are unapproved.

## Reading the category tables

- **Source count** is annotations for TACO and files in the source folder for the other datasets.
- **Prepared** is the crop or file count in the current prepared folder. For TACO this is the replay of `prepare_taco.py`: both bbox sides at least 48 pixels, and the box still has area after clipping. That replay matches the 3,601 files on disk.
- **Prepared exclusion** is the size or split filter already applied. It is not the proposed semantic exclusion.
- **Provisional status** is KEEP, REVIEW, or EXCLUDE. REVIEW and KEEP both retain the current target in the totals below.
- **Provisional remaining** is 0 for EXCLUDE and the prepared count otherwise.
- `Plastified paper bag` is one of the 60 TACO category names and has zero annotations. `Blister pack` is a key in the script and is not one of those 60 names.

## TACO — 60 categories

Source: `src/data/prepare_taco.py` and `data/taco-dataset/data/annotations.json`. Of 4,784 annotations, 1,098 are below 48 pixels and 85 are empty after clipping. Accepted crops: 3,601.

| Dataset | Original category | Current target | Annotations | Valid crops | Already excluded | Provisional status | Remaining | Justification | Experiment impact |
|---|---|---|---|---|---|---|---|---|---|
| TACO | Aerosol | metal | 10 | 10 | 0 | KEEP | 10 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Aluminium blister pack | metal | 6 | 6 | 0 | REVIEW | 6 | REVIEW. Mixed foil and plastic. Mapped to metal. Six crops. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Aluminium foil | metal | 62 | 59 | 3 | REVIEW | 59 | REVIEW. Mapped to metal. Foil packets in TrashNet are labeled trash, and the sheet does not show whether each crop is foil packaging or bare foil. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Battery | trash | 2 | 2 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. No battery was identified among the 137 TrashNet trash images. | Provisional removal. The completed EXP-005 TACO arm still contains these crops. |
| TACO | Broken glass | glass | 138 | 51 | 87 | KEEP | 51 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Carded blister pack | plastic | 1 | 1 | 0 | REVIEW | 1 | REVIEW. Mixed card and plastic. Mapped to plastic. One crop. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Cigarette | trash | 667 | 139 | 528 | REVIEW | 139 | REVIEW. No cigarette was identified in the 137 images. Residual litter is a possible label, not verified evidence. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Clear plastic bottle | plastic | 285 | 272 | 13 | KEEP | 272 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Corrugated carton | cardboard | 64 | 64 | 0 | KEEP | 64 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Crisp packet | plastic | 39 | 39 | 0 | REVIEW | 39 | REVIEW. Same wrapper conflict as TrashNet trash versus TACO plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Disposable food container | plastic | 38 | 37 | 1 | REVIEW | 37 | REVIEW. The container material is not identified by the category name. Mapped to plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Disposable plastic cup | plastic | 104 | 102 | 2 | REVIEW | 102 | REVIEW. The material name is plastic, while TrashNet labels disposable cups as trash. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Drink can | metal | 229 | 215 | 14 | KEEP | 215 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Drink carton | cardboard | 45 | 42 | 3 | EXCLUDE | 0 | Provisional EXCLUDE. A lined carton is not plain cardboard, and the 137 trash images do not identify a separate drink-carton type. | Provisional removal. The completed EXP-005 TACO arm still contains these crops. |
| TACO | Egg carton | cardboard | 11 | 10 | 1 | KEEP | 10 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Foam cup | plastic | 13 | 13 | 0 | REVIEW | 13 | REVIEW. Foam is already inside TrashNet trash, and this script sends foam cups to plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Foam food container | plastic | 15 | 15 | 0 | REVIEW | 15 | REVIEW. Foam is present in TrashNet trash, and this script sends the container to plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Food Can | metal | 34 | 34 | 0 | KEEP | 34 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Food waste | trash | 8 | 7 | 1 | EXCLUDE | 0 | Provisional EXCLUDE. Five TrashNet trash images are food fragments, so food is not foreign to the label, but those five do not justify treating organic waste as the residual class. | Provisional removal. The completed EXP-005 TACO arm still contains these crops. |
| TACO | Garbage bag | plastic | 31 | 30 | 1 | REVIEW | 30 | REVIEW. Plastic film. TrashNet labels bags and film as trash. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Glass bottle | glass | 104 | 100 | 4 | KEEP | 100 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Glass cup | glass | 6 | 6 | 0 | REVIEW | 6 | REVIEW. Mapped to glass, while TrashNet labels cups as trash. Only six crops. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Glass jar | glass | 6 | 6 | 0 | KEEP | 6 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Magazine paper | paper | 12 | 12 | 0 | KEEP | 12 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Meal carton | cardboard | 30 | 30 | 0 | KEEP | 30 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Metal bottle cap | metal | 80 | 57 | 23 | KEEP | 57 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Metal lid | metal | 10 | 10 | 0 | KEEP | 10 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Normal paper | paper | 82 | 78 | 4 | KEEP | 78 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Other carton | cardboard | 93 | 87 | 6 | KEEP | 87 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Other plastic | plastic | 273 | 198 | 75 | KEEP | 198 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Other plastic bottle | plastic | 50 | 48 | 2 | KEEP | 48 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Other plastic container | plastic | 6 | 4 | 2 | KEEP | 4 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Other plastic cup | plastic | 2 | 2 | 0 | REVIEW | 2 | REVIEW. Same cup conflict as the disposable plastic cup. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Other plastic wrapper | plastic | 260 | 239 | 21 | REVIEW | 239 | REVIEW. Wrappers are the largest TrashNet trash group, while TACO assigns wrappers to plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Paper bag | cardboard | 27 | 26 | 1 | REVIEW | 26 | REVIEW. Mapped to cardboard, while ordinary paper stays paper. A plain paper bag may not be cardboard. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Paper cup | paper | 67 | 64 | 3 | EXCLUDE | 0 | Provisional EXCLUDE as mixed-material. TrashNet places disposable cups in trash, while this script places paper cups in paper. The lining is not visible. | Provisional removal. The completed EXP-005 TACO arm still contains these crops. |
| TACO | Paper straw | paper | 4 | 4 | 0 | KEEP | 4 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Pizza box | cardboard | 3 | 3 | 0 | KEEP | 3 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastic bottle cap | plastic | 209 | 141 | 68 | KEEP | 141 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastic film | plastic | 451 | 438 | 13 | REVIEW | 438 | REVIEW. Clear film is common in TrashNet trash, while TACO assigns film to plastic. Material and original label disagree. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Plastic glooves | plastic | 4 | 4 | 0 | KEEP | 4 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastic lid | plastic | 77 | 71 | 6 | KEEP | 71 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastic straw | plastic | 157 | 119 | 38 | KEEP | 119 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastic utensils | plastic | 37 | 33 | 4 | KEEP | 33 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Plastified paper bag | cardboard | 0 | 0 | 0 | REVIEW | 0 | REVIEW. Mixed paper and plastic. The category exists and has zero annotations. | No crop, so no completed run contains it. |
| TACO | Polypropylene bag | plastic | 3 | 3 | 0 | REVIEW | 3 | REVIEW. Same bag-versus-trash conflict. Three crops. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Pop tab | metal | 99 | 53 | 46 | KEEP | 53 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Rope & strings | trash | 29 | 27 | 2 | REVIEW | 27 | REVIEW. Residual, not one of the five materials, and not seen as a distinct group in the 137 images. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Scrap metal | metal | 20 | 17 | 3 | KEEP | 17 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Shoe | trash | 7 | 7 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. No shoe or clothing was identified among the 137 TrashNet trash images. | Provisional removal. The completed EXP-005 TACO arm still contains these crops. |
| TACO | Single-use carrier bag | plastic | 61 | 55 | 6 | REVIEW | 55 | REVIEW. Plastic film. TrashNet labels bags and film as trash. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Six pack rings | plastic | 5 | 5 | 0 | KEEP | 5 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Spread tub | plastic | 9 | 9 | 0 | KEEP | 9 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Squeezable tube | plastic | 7 | 7 | 0 | REVIEW | 7 | REVIEW. Mapped to plastic. Tubes in the 137 images are labeled trash. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Styrofoam piece | plastic | 112 | 100 | 12 | REVIEW | 100 | REVIEW. Three TrashNet trash files are foam sheets, while this script sends styrofoam to plastic. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Tissues | paper | 42 | 38 | 4 | REVIEW | 38 | REVIEW. Mapped to paper, while crumpled tissue and napkin files are a large TrashNet trash group. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Toilet tube | cardboard | 5 | 4 | 1 | KEEP | 4 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Tupperware | plastic | 4 | 4 | 0 | KEEP | 4 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |
| TACO | Unlabeled litter | trash | 517 | 333 | 184 | REVIEW | 333 | REVIEW. This is residual by definition. Keeping it makes trash a catch-all for unlabeled objects. | Left at the current target until review. Present in the completed EXP-005 TACO arm. |
| TACO | Wrapping paper | paper | 12 | 11 | 1 | KEEP | 11 | KEEP. The source name matches one of the five material classes. The 48-pixel and empty-crop filter is the only removal. | Inside the completed EXP-005 TACO arm. |

`Blister pack` is absent from the TACO annotation names. The script maps that unused key to plastic. The names that do occur are `Aluminium blister pack` (6 crops, metal) and `Carded blister pack` (1 crop, plastic). Both are in the REVIEW group as mixed packaging.

### TACO class totals if the provisional EXCLUDE list is applied

REVIEW categories, including styrofoam, cigarettes, unlabeled litter, rope, film, and wrappers, remain inside these totals.

| Class | Current crops | After provisional EXCLUDE | Change |
|---|---|---|---|
| cardboard | 266 | 224 | -42 |
| glass | 163 | 163 | 0 |
| metal | 461 | 461 | 0 |
| paper | 207 | 143 | -64 |
| plastic | 1989 | 1989 | 0 |
| trash | 515 | 499 | -16 |
| Total | 3601 | 3479 | -122 |

Exact SHA-256 comparison of the 3,601 crops with the approved training and validation manifests found no shared file. That check does not prove the absence of perceptual near-duplicates. The earlier dHash screen found no TACO pair at distance 6 or less with 64×64 correlation of at least 0.90. Distances above 6 were not all reviewed.

## RealWaste — 7 source folders

Source: `src/data/prepare_realwaste.py`. Every image is copied. There is no size filter. Food Organics and Vegetation are not in `data/realwaste-dataset/` now. The notes say they were removed because they are not TrashNet classes. This audit did not recover the deleted files, so their original counts are not restated as a measurement.

| Dataset | Original category | Current target | Source images | Prepared | Already excluded | Provisional status | Remaining | Justification | Experiment impact |
|---|---|---|---|---|---|---|---|---|---|
| RealWaste | Cardboard | cardboard | 461 | 461 | 0 | KEEP | 461 | KEEP. The folder name matches one material class. Preparation copies every image and applies no size filter. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Glass | glass | 420 | 420 | 0 | KEEP | 420 | KEEP. The folder name matches one material class. Preparation copies every image and applies no size filter. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Metal | metal | 790 | 790 | 0 | KEEP | 790 | KEEP. The folder name matches one material class. Preparation copies every image and applies no size filter. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Paper | paper | 500 | 500 | 0 | KEEP | 500 | KEEP. The folder name matches one material class. Preparation copies every image and applies no size filter. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Plastic | plastic | 921 | 921 | 0 | KEEP | 921 | KEEP. The folder name matches one material class. Preparation copies every image and applies no size filter. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Miscellaneous Trash | trash | 495 | 495 | 0 | KEEP | 495 | KEEP at trash. This folder is already named as residual waste. It still needs a content review before it is treated as semantically uniform. | Would enter a future EXP-007. Historical EXP-007 loaded the current prepared folder. |
| RealWaste | Textile Trash | trash | 318 | 318 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. Apparel is not what the 137 trash images contain. | Provisional removal from a future EXP-007. The historical run included these 318 images. |

### RealWaste class totals if Textile Trash is excluded

| Class | Current images | After provisional EXCLUDE | Change |
|---|---|---|---|
| cardboard | 461 | 461 | 0 |
| glass | 420 | 420 | 0 |
| metal | 790 | 790 | 0 |
| paper | 500 | 500 | 0 |
| plastic | 921 | 921 | 0 |
| trash | 813 | 495 | -318 |
| Total | 3905 | 3587 | -318 |

Exact SHA-256 comparison with the approved manifests found no shared file. The same limit applies: this is not proof that no near-duplicate exists. Two RealWaste files had dHash distance 0 from a validation image and correlation of about 0.64 and 0.67. Those were rejected as hash collisions, not accepted as copies.

## Household Waste — 30 categories

Source: `src/data/prepare_household.py`. Each category has 250 `real_world` images and 250 `default` images. Only `real_world` is copied, so each prepared count is 250 and each existing filter removes 250. The prepared folder `data/local_train/` has 7,500 images.

| Dataset | Original category | Current target | Source images | Prepared | Default half unused | Provisional status | Remaining | Justification | Experiment impact |
|---|---|---|---|---|---|---|---|---|---|
| Household | cardboard_boxes | cardboard | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | cardboard_packaging | cardboard | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | glass_beverage_bottles | glass | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | glass_cosmetic_containers | glass | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | glass_food_jars | glass | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | aerosol_cans | metal | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | aluminum_food_cans | metal | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | aluminum_soda_cans | metal | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | steel_food_cans | metal | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | magazines | paper | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | newspaper | paper | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | office_paper | paper | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | disposable_plastic_cutlery | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_cup_lids | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_detergent_bottles | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_food_containers | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_shopping_bags | plastic | 500 | 250 | 250 | REVIEW | 250 | REVIEW. The material is plastic, but bags and film are a large part of TrashNet trash. | Left at the current target until review. Historical EXP-008 loaded all 250. |
| Household | plastic_soda_bottles | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_straws | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | plastic_trash_bags | plastic | 500 | 250 | 250 | REVIEW | 250 | REVIEW. Same film-versus-trash conflict as shopping bags. | Left at the current target until review. Historical EXP-008 loaded all 250. |
| Household | plastic_water_bottles | plastic | 500 | 250 | 250 | KEEP | 250 | KEEP. The source name matches one material class. Only the real_world half is prepared; 250 default images stay unused. | Would enter a future EXP-008. Not part of corrected EXP-005. |
| Household | styrofoam_cups | plastic | 500 | 250 | 250 | REVIEW | 250 | REVIEW. Foam is present in TrashNet trash and is mapped here to plastic. | Left at the current target until review. Historical EXP-008 loaded all 250. |
| Household | styrofoam_food_containers | plastic | 500 | 250 | 250 | REVIEW | 250 | REVIEW. Foam is present in TrashNet trash and is mapped here to plastic. | Left at the current target until review. Historical EXP-008 loaded all 250. |
| Household | paper_cups | plastic | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. Household sends paper cups to plastic and TACO sends them to paper. TrashNet places cups in trash. The three rules disagree. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | clothing | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. No clothing was identified in TrashNet trash. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | coffee_grounds | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. Organic waste, same scope decision as biological. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | eggshells | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. Organic waste, same scope decision as biological. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | food_waste | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. A thousand household organic images would turn trash into a food class. TrashNet contains only five food-fragment files. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | shoes | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. No shoe was identified in TrashNet trash. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |
| Household | tea_bags | trash | 500 | 250 | 250 | EXCLUDE | 0 | Provisional EXCLUDE. Organic or mixed food waste, same scope decision as biological. | Provisional removal from any future Household fine-tune. Historical EXP-008 loaded all 250. |

### Household class totals if the provisional EXCLUDE list is applied

Styrofoam cups, styrofoam food containers, shopping bags, and trash bags stay at plastic until that review is decided. They are included in the provisional totals.

| Class | Current prepared | After provisional EXCLUDE | Change |
|---|---|---|---|
| cardboard | 500 | 500 | 0 |
| glass | 750 | 750 | 0 |
| metal | 1000 | 1000 | 0 |
| paper | 750 | 750 | 0 |
| plastic | 3000 | 2750 | -250 |
| trash | 1500 | 0 | -1500 |
| Total | 7500 | 5750 | -1750 |

The provisional trash count is 0 because all six Household categories currently mapped to trash are on the EXCLUDE list. That is a consequence of the proposal, not a claim that Household has no residual objects. Exact SHA-256 comparison with the approved manifests found no shared file. Household also contains 353 exact duplicate groups inside itself, 386 redundant files. Those are internal copies, not validation leaks, and they are not removed by the semantic list above.

## Garbage Classification v2 — 10 categories

Source: `src/data/prepare_garbage_v2.py` and `data/garbage-v2/original/`. The script names the Kaggle slug `sumn2u`. `docs/notes.md` names `mostafaabla`. The counts are the local files. Preparation recompresses each readable image to JPEG and drops none of these 12,259 files. `biological`, `battery`, `clothes`, `shoes`, and the original `trash` folder are all mapped to trash, so the prepared trash class has 5,249 images.

| Dataset | Original category | Current target | Source images | Prepared | Already excluded | Provisional status | Remaining before duplicate removal | Justification | Experiment impact |
|---|---|---|---|---|---|---|---|---|---|
| Garbage v2 | cardboard | cardboard | 1411 | 1411 | 0 | KEEP | 1411 | KEEP. The folder name is already one of the six classes. JPEG recompression does not drop readable images. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | glass | glass | 1736 | 1736 | 0 | KEEP | 1736 | KEEP. The folder name is already one of the six classes. JPEG recompression does not drop readable images. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | metal | metal | 930 | 930 | 0 | KEEP | 930 | KEEP. The folder name is already one of the six classes. JPEG recompression does not drop readable images. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | paper | paper | 1336 | 1336 | 0 | KEEP | 1336 | KEEP. The folder name is already one of the six classes. JPEG recompression does not drop readable images. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | plastic | plastic | 1597 | 1597 | 0 | KEEP | 1597 | KEEP. The folder name is already one of the six classes. JPEG recompression does not drop readable images. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | trash | trash | 453 | 453 | 0 | KEEP | 453 | KEEP at trash because the folder already uses that name. The 453 images were not reviewed one by one, so the name is not proof that they match the 137-image inventory. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | biological | trash | 699 | 699 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. Organic waste was removed from RealWaste for this reason. Mapping 699 biological images to trash would redefine the class. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | battery | trash | 756 | 756 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. No battery was identified in TrashNet trash. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | clothes | trash | 1892 | 1892 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. No clothing was identified in TrashNet trash. This folder would dominate the residual class. | Blocked for EXP-011 until copies and this map are approved. |
| Garbage v2 | shoes | trash | 1449 | 1449 | 0 | EXCLUDE | 0 | Provisional EXCLUDE. No shoe was identified in TrashNet trash. | Blocked for EXP-011 until copies and this map are approved. |

### Garbage counts, with semantic exclusions and copy exclusions kept separate

Confirmed copies sit in the six folders that the provisional list keeps. They do not sit in biological, battery, clothes, or shoes. Validation copies and training copies are different files. `paper/paper_244.jpg` is the suspected near-match of validation `paper68.jpg` and is already inside the 1,776 training copies because it is byte-identical to training `paper74.jpg`. It is not a third exclusion.

| Class | Prepared now | After semantic EXCLUDE | Validation copies inside that remainder | After removing validation copies | Training copies inside that remainder | After removing both copy sets |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 1,411 | 1,411 | 79 | 1,332 | 308 | 1,024 |
| glass | 1,736 | 1,736 | 80 | 1,656 | 289 | 1,367 |
| metal | 930 | 930 | 78 | 852 | 320 | 532 |
| paper | 1,336 | 1,336 | 112 | 1,224 | 457 | 767 |
| plastic | 1,597 | 1,597 | 91 | 1,506 | 360 | 1,146 |
| trash | 5,249 | 453 | 9 | 444 | 42 | 402 |
| Total | 12,259 | 7,463 | 449 | 7,014 | 1,776 | 5,238 |

The plastic training-copy count is 360 because 359 matches are plastic and one is the byte-identical conflict `glass/glass389.jpg` to `original/plastic/plastic_155.jpg`.

Confirmed validation copies must not enter any future training run. The 1,776 training copies are a different decision. If they stay, each of those TrashNet training images is presented again from Garbage v2, so the fine-tune oversamples TrashNet rather than adding only new material. If they are removed, Garbage contributes the 5,238-image remainder above, of which 402 are the surviving original trash folder. Exact hashes do not prove that further near-duplicates are absent. Training-set near-copies beyond these 1,776 files were not individually confirmed.


## How much of the provisional totals is still undecided

REVIEW rows stay in the class totals above. Their labels are not settled.

| Dataset | Prepared images still marked REVIEW |
|---|---:|
| TACO | 1715 |
| RealWaste | 0 |
| Household | 1000 |
| Garbage v2 | 0 |

RealWaste Miscellaneous Trash is marked KEEP and is not in that table. Its 495 images were not opened one by one, so the folder name does not show that every image matches the 137-image inventory. The Garbage v2 `trash` folder, 453 images, has the same limit.

## Provisional policy

This is the policy submitted for approval. It is not authorized.

1. Keep the six class names. Do not add a class, and do not use `trash` as a destination for every folder that lacks another name.
2. Keep source categories whose names are cardboard, glass, metal, paper, or plastic, except the rows marked REVIEW or EXCLUDE.
3. Provisional EXCLUDE: Garbage biological; Household coffee grounds, eggshells, food waste, and tea bags; TACO food waste; batteries; clothes, shoes, and textile trash; paper cups; TACO drink cartons.
4. Leave the REVIEW rows at their current targets until a separate decision. That group is styrofoam and foam, cigarettes, unlabeled litter, rope, plastic film, wrappers, bags, mixed packages, tissues, foil, squeezable tubes, and cups. These rows are still inside the provisional class totals.
5. Do not treat rarity in the 137 images as a sufficient reason to exclude a category. The battery and apparel exclusions rest on a type that was not present, together with the distortion those large folders would cause. The food exclusions are a scope decision and conflict with the five food files that TrashNet did label as trash.
6. For a future fine-tune, remove confirmed validation copies from the training list. Decide separately whether byte-identical training copies are also removed.
7. Do not rebuild the completed EXP-005 TACO arm unless the approval requires that saved run to contain none of the excluded crops.

### Conflicts that approval has to accept or change

| Proposed row | What TrashNet did | What the other scripts do |
|---|---|---|
| EXCLUDE paper cups | Put disposable cups in `trash` | TACO uses paper. Household uses plastic |
| EXCLUDE TACO food waste and Household organic categories | Five files in `trash` are food | Garbage biological and Household organic categories are large |
| REVIEW foam | Three foam sheets are in `trash` | TACO and Household send foam to plastic |
| REVIEW film, wrappers, and bags | Wrappers are the main content of `trash` | TACO and Household send film, wrappers, and bags to plastic |
| REVIEW tissues | Crumpled tissue is a large `trash` group | TACO sends tissues to paper |
| REVIEW foil and squeezable tubes | Foil packets and tubes are labeled `trash` | TACO sends foil to metal and tubes to plastic |
| REVIEW plastic and glass cups | Disposable cups are labeled `trash` | TACO sends them to plastic or glass. Paper cups are on the EXCLUDE list because the material itself is ambiguous |
| EXCLUDE batteries and apparel | Those types were not identified | Current scripts send them to trash |

## EXP-008 historical methodology

`src/training/train_object_centric.py` is the historical procedure. The notes describe the same file counts. They do not describe a balanced or leakage-free run, and the script does not implement one.

Directly loaded images:

| Source | Files | Share of 13,123 |
|---|---:|---:|
| TrashNet shuffled training subset | 2,022 | 15.4% |
| TACO crops | 3,601 | 27.4% |
| Household `real_world` | 7,500 | 57.2% |
| Total loaded | 13,123 | 100% |

RealWaste files are not loaded. The parent is `results/efficientnet_realwaste/efficientnet_realwaste.keras`. That trainer loaded the TACO checkpoint and then trained on TrashNet plus all 3,905 RealWaste images. By the time EXP-008 starts, the weights have already seen TrashNet, TACO, and RealWaste. EXP-008 shows TrashNet and TACO to the optimizer again and shows Household for the first time.

The reconstructed class counts in the loaded concatenation, using the saved shuffled seed-42 TrashNet membership, are:

| Class | TrashNet train | TACO | Household | Loaded |
|---|---:|---:|---:|---:|
| cardboard | 334 | 266 | 500 | 1,100 |
| glass | 399 | 163 | 750 | 1,312 |
| metal | 322 | 461 | 1,000 | 1,783 |
| paper | 471 | 207 | 750 | 1,428 |
| plastic | 393 | 1,989 | 3,000 | 5,382 |
| trash | 103 | 515 | 1,500 | 2,118 |
| Total | 2,022 | 3,601 | 7,500 | 13,123 |

Plastic is 41.0% of the loaded images. Household is 57.2%. The TrashNet class counts are reconstructed from the saved shuffled split cache, not from a new call to `image_dataset_from_directory`.

Class weights do not use that table. The script uses `int(full TrashNet folder count × 0.8)` plus the full TACO and Household folder counts: cardboard 1,088, glass 1,313, metal 1,789, paper 1,432, plastic 5,374, trash 2,124. Those six numbers sum to 13,120, not 13,123, and every class differs from the loaded count. The formula is total divided by six times the class count. There is no sampler and no undersampling. The run was not balanced.

Validation is TrashNet with `validation_split=0.2`, `subset="validation"`, `seed=42`, and `shuffle=False`. That is the unshuffled last 505 files. The saved split audit found 395 of those 505 images inside the shuffled training membership. Training and validation overlapped. The current 501-image manifest was not the validation set for this run.

The corrected protocol, when an EXP-008 replacement is eventually authorized, has to load the approved 2,016-image training manifest and the approved 501-image validation manifest, keep them disjoint, use the mapping that has been approved by then, and start from the corrected same-seed parent rather than `efficientnet_realwaste.keras`. The corrected EXP-005 runs use a frozen base and a null class weight. Whether a later fine-tune stays head-only is still a separate unapproved choice. A weighted arm, if wanted, has to be computed from the cleaned training list and kept separate from the unweighted run.

## Experiment impact

| Experiment | What stays true | What this audit changes |
|---|---|---|
| EXP-001 through EXP-004 | Completed on the approved TrashNet manifests. No external category map | No retraining |
| EXP-005 TrashNet-only control, seed 42 | No TACO crops | No retraining |
| EXP-005 TACO arm, seed 42 | Trained on the current 3,601 crops, including 122 crops the provisional list would remove: 42 drink cartons, 64 paper cups, 7 food-waste crops, 7 shoes, and 2 batteries | Do not discard the run. It is not a run of the provisional map. A later controlled rerun is required only if the saved arm must itself exclude those 122 crops |
| EXP-006 | Inference on the 501 validation images with the EXP-004 seed-42 checkpoint | No retraining |
| EXP-007 | Not started | NO-GO. A future run has to wait for this map, including the textile row, and for a corrected parent |
| Historical EXP-008 | Loaded 13,123 images with the overlap and the weight formula above | Not comparable to a corrected run without that qualification. Do not use its checkpoint as a parent |
| EXP-009 and EXP-010 | Historical inference on the held-out photographs | Not rerun, and not a reason to choose the map |
| EXP-011 | Would load Garbage v2, including 449 validation copies and the four excluded source folders | NO-GO until the map and the copy list are approved |
| EXP-012 | Current code still reads the old 2,022/505 split | Not part of this mapping change |

Seeds 123 and 456 of EXP-005 were predeclared and have not been run. This audit does not authorize them. If they are run before the mapping decision, they will use the current 3,601 crops. If the provisional exclusions are later approved, those seeds would need the same qualification as seed 42.

## Unresolved decisions

1. Approve, narrow, or reject the provisional EXCLUDE list, especially food waste and paper cups, where TrashNet's own labels point the other way.
2. Decide foam: `trash`, following the three TrashNet files, or `plastic`, following TACO and Household.
3. Decide cigarettes, unlabeled litter, and rope.
4. Decide film, wrappers, bags, tissues, foil, tubes, and cups: follow the TrashNet label, or follow the material name used by the external dataset.
5. Decide whether the 1,776 Garbage files that copy TrashNet training images are removed or kept as repeated exposure.
6. Review the contents of RealWaste Miscellaneous Trash before treating all 495 images as one residual class.
7. Household's 386 redundant exact files need a keep-one rule if Household is used.
8. The head-only versus unfrozen choice for EXP-007 onward is still separate from this map.

## Limitations

The 137-image inventory can miss a small object in a cluttered frame. It does not measure polymer type. Near-duplicate search was not exhaustive above dHash distance 6 for TACO, RealWaste, and Household. Garbage training near-copies beyond the 1,776 byte-identical files were not listed one by one. The Kaggle slug disagreement for Garbage v2 is unresolved. The historical EXP-008 per-class TrashNet counts are reconstructed from the saved split cache.

EXP-007 remains NO-GO. No dataset, script, manifest, or checkpoint was changed by this audit.
