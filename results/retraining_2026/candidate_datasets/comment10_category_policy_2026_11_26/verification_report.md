# Comment 10 category-policy candidates

Generated 2026-11-26 from 11:53:12Z to 11:53:43Z. These are semantic candidate counts. They are not leakage-filtered training counts, not class weights, and not a frozen training manifest.

The builder is `src/data/build_comment10_category_candidates.py`. It does not import the historical prepare modules. Every included image is a relative symlink to an original source file or to a crop in the verified orientation-corrected TACO candidate. No image was re-encoded. No symlink points at `data/taco-prepared/`, `data/realwaste-prepared/`, `data/local_train/`, `data/garbage-v2-prepared/`, `data/comment10_corrected/`, `data/replacement_candidates/`, or either real-world test folder.

Protected hashes were identical before and after the run:

| File | SHA-256 |
|---|---|
| `src/data/prepare_taco.py` | `f533a6f6261092390fbbc88e0171e14e46afd0e7d97e19ae92bbe0adc880acb7` |
| Frozen `train.txt` | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Frozen `val.txt` | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| Orientation-corrected `crop_manifest.csv` | `b91516236aa44cf710ac0512c239fc4f31ce93e6697cbc5da4e447663e7cc004` |

Historical prepared class counts were also unchanged: TACO 3,601, RealWaste prepared 3,905, Household `data/local_train` 7,500, Garbage prepared 12,259. The held-out 600-image set was not opened.

## TACO

Source: the 3,686-crop orientation-corrected manifest. Each included JPEG hash matches that manifest. Food waste, Battery, and Shoe were counted again from those 3,686 rows.

| Category | Crops | Decision | Reason |
|---|---:|---|---|
| Food waste | 7 | exclude | organic waste |
| Battery | 2 | exclude | battery |
| Shoe | 7 | exclude | apparel |
| All other categories present in the manifest | 3,670 | include | historical mapping |

The exclusion counts match the earlier 3,601-crop table because none of the 85 newly eligible crops belongs to those three categories. That match was measured, not assumed. `Blister pack` and `Plastified paper bag` remain mapped to plastic and cardboard and still have zero crops.

Twenty-three categories gained crops relative to the historical prepared set. The gains sum to 85: Aluminium foil +1, Broken glass +4, Cigarette +14, Clear plastic bottle +2, Disposable plastic cup +1, Drink carton +1, Garbage bag +1, Glass bottle +1, Other carton +4, Other plastic +13, Other plastic bottle +1, Other plastic container +1, Other plastic wrapper +7, Paper bag +1, Paper cup +2, Plastic bottle cap +4, Plastic film +4, Plastic straw +2, Single-use carrier bag +5, Styrofoam piece +1, Tissues +1, Unlabeled litter +13, Wrapping paper +1.

| Class | Historical prepared | Corrected, historical map | This candidate |
|---|---:|---:|---:|
| cardboard | 266 | 272 | 272 |
| glass | 163 | 168 | 168 |
| metal | 461 | 462 | 462 |
| paper | 207 | 211 | 211 |
| plastic | 1,989 | 2,031 | 2,031 |
| trash | 515 | 542 | 526 |
| Total | 3,601 | 3,686 | 3,670 |

The 18 pending crops remain included. Their decision file is `taco_eighteen_pending_decision.csv`.

## RealWaste

Source folders under `data/realwaste-dataset/`. The seven folders are the whole directory. No organic category is present.

| Category | Images | Decision | Reason |
|---|---:|---|---|
| Cardboard | 461 | include | cardboard |
| Glass | 420 | include | glass |
| Metal | 790 | include | metal |
| Paper | 500 | include | paper |
| Plastic | 921 | include | plastic |
| Miscellaneous Trash | 495 | include | trash |
| Textile Trash | 318 | exclude | apparel |
| Total | 3,905 | 3,587 included | |

Historical `data/realwaste-prepared/` still maps Textile Trash into trash, so its trash count is 813. This candidate trash count is 495.

## Household

Source: `data/household-waste/images/<category>/real_world/` only. Every category has 250 images. The unused `default` half was not included.

Excluded, 250 each: clothing and shoes (apparel); coffee_grounds, eggshells, food_waste, and tea_bags (organic waste). Total excluded 1,500.

`paper_cups` (250) is included as paper. The historical prepared folder still places it in plastic.

| Class | Historical `local_train` | This candidate |
|---|---:|---:|
| cardboard | 500 | 500 |
| glass | 750 | 750 |
| metal | 1,000 | 1,000 |
| paper | 750 | 1,000 |
| plastic | 3,000 | 2,750 |
| trash | 1,500 | 0 |
| Total | 7,500 | 6,000 |

Bags, foam cups, and foam food containers stay plastic. This candidate does not use the earlier reduced Household folders that removed those categories.

## Garbage v2

Source: `data/garbage-v2/original/`. The standardized 256-pixel and 384-pixel copies were not used, and the prepared folder was not rewritten.

| Category | Images | Decision | Reason |
|---|---:|---|---|
| cardboard | 1,411 | include | cardboard |
| glass | 1,736 | include | glass |
| metal | 930 | include | metal |
| paper | 1,336 | include | paper |
| plastic | 1,597 | include | plastic |
| trash | 453 | include | trash |
| biological | 699 | exclude | organic waste |
| battery | 756 | exclude | battery |
| clothes | 1,892 | exclude | apparel |
| shoes | 1,449 | exclude | apparel |
| Total | 12,259 | 7,463 included | 4,796 excluded |

Historical prepared trash is 5,249 because biological, battery, clothes, shoes, and trash were merged. This candidate keeps only the 453-image trash folder.

## EXP-008 direct composition

Direct inputs are the frozen TrashNet training manifest (2,016), mapped TACO (3,670), and mapped Household (6,000). RealWaste is not a fourth folder. It remains inherited through the EXP-007 checkpoint. Garbage v2 is not a direct EXP-008 input.

| Class | TrashNet train | TACO | Household | Direct total | Share |
|---|---:|---:|---:|---:|---:|
| cardboard | 323 | 272 | 500 | 1,095 | 9.4% |
| glass | 400 | 168 | 750 | 1,318 | 11.3% |
| metal | 327 | 462 | 1,000 | 1,789 | 15.3% |
| paper | 471 | 211 | 1,000 | 1,682 | 14.4% |
| plastic | 385 | 2,031 | 2,750 | 5,166 | 44.2% |
| trash | 110 | 526 | 0 | 636 | 5.4% |
| Total | 2,016 | 3,670 | 6,000 | 11,686 | 100% |

Plastic is 5,166 / 636 = 8.12 times the direct trash count. Household contributes no trash because every original Household trash category is excluded by the approved policy. These shares are not class weights. `w_c = N / (6 * n_c)` was not calculated.

The earlier proposed direct total of 11,601 used TACO 3,585. The orientation correction adds 85 crops and the category policy removes 16, so the direct semantic total is 11,686. Duplicate filtering has not been applied to either figure.

## Provenance files

| File | SHA-256 prefix |
|---|---|
| `summary.json` | `0ba1454426212cdb` |
| `taco/included_manifest.csv` | `8dd9effafbfa4f52` |
| `taco/excluded_manifest.csv` | `b8d127fe49142a6a` |
| `realwaste/included_manifest.csv` | `e44a6a015c30f25d` |
| `household/included_manifest.csv` | `c3eee26f45a50bd9` |
| `garbage_v2/included_manifest.csv` | `eeb5e3e181e2f1a2` |
| `taco_eighteen_pending_decision.csv` | `04fa6d9843b22127` |

Each manifest row stores the source path, byte size, and SHA-256 of the file bytes. Included symlink counts equal the included row counts: 3,670, 3,587, 6,000, and 7,463. No link is broken.
