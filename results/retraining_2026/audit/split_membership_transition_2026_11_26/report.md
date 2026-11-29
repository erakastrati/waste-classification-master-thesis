# TrashNet split membership transitions

The frozen manifests were not modified. Provisional and frozen lists are identical, including order.

## How each split was made

The historical 2,022 / 505 split is the Keras `validation_split=0.2`, seed 42 membership copied into `results/seed_study/manifest`. Both cached JSON files, `results/duplicate_check/cache/trashnet_split.json` and `results/final_dataset_audit/cache/trashnet_split.json`, contain the same ordered lists. Keras shuffles the file list and cuts 20 percent. It does not allocate 20 percent inside each class. The class shares therefore differ: trash keeps 103 of 137 images in training, while cardboard keeps 334 of 403.

The 2,021 / 503 split in `results/retraining_2026/manifests/trashnet_seed42` is a new assignment. `build_trashnet_corrected_split.py` builds one unit per image, keeps a confirmed duplicate pair together, sorts units by path, and shuffles each class with a fresh `random.Random(42)`. The last `int(0.2 * units)` of each class go to validation. That is stratified by class. It is not a subset of the Keras lists.

The 2,016 / 501 split removes seven visual copies from the 2,021 / 503 lists and does not move any remaining image. The 2,016 / 492 split removes nine more validation paths and does not change training. The freeze copies that 492-image list.

## Counts

| Stage | Train | Validation |
| --- | --- | --- |
| Historical Keras | cardboard 334, glass 399, metal 322, paper 471, plastic 393, trash 103 | 69, 102, 88, 123, 89, 34 |
| Per-class redraw | 323, 400, 328, 475, 385, 110 | 80, 100, 81, 119, 96, 27 |
| After seven visual copies | 323, 400, 327, 471, 385, 110 | 80, 100, 81, 117, 96, 27 |
| Frozen | 323, 400, 327, 471, 385, 110 | 80, 100, 78, 112, 96, 26 |

## What changed

From the Keras lists to the per-class redraw, 1,626 images stayed in training and 108 stayed in validation. 395 validation images moved to training, and 395 training images moved to validation. Three label-conflict files left both sides: `metal91.jpg` from training, and `glass176.jpg` and `plastic332.jpg` from validation.

The class moves are not one-way. Cardboard sent 55 validation images to training and 66 training images to validation. Glass sent 78 and 77, metal 68 and 61, paper 97 and 93, plastic 69 and 77, trash 28 and 21. This is why a frozen class count can be higher than the historical count on the same side.

The seven visual copies removed next, with their partners kept, are training `metal57.jpg`, `paper108.jpg`, `paper40.jpg`, `paper451.jpg`, and `paper99.jpg`, and validation `paper284.jpg` and `paper390.jpg`.

The nine validation files removed for the frozen split are `metal11.jpg`, `metal141.jpg`, `metal394.jpg`, `paper306.jpg`, `paper349.jpg`, `paper53.jpg`, `paper68.jpg`, `paper89.jpg`, and `trash130.jpg`. None entered training.

Every changed identifier is in `membership_changes.csv`.
