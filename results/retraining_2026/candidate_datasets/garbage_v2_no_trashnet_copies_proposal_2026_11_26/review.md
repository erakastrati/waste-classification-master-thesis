# Garbage v2 candidate without TrashNet copies

Status: proposed, not frozen. No source file was deleted. The earlier 7,029-image proposal, which removes only the 434 validation copies, is unchanged.

## Two different exclusions

The 434 validation copies are leakage. Each is a confirmed copy of an image in the frozen 492-image validation manifest. Leaving them in a later training set would let the model train on photographs used to select and report validation accuracy.

The 1,776 training copies are not leakage. Each is byte-identical to one image already in the frozen 2,016-image training manifest. Removing them is a methodological choice: it avoids showing the same photograph twice and makes the contribution of the remaining Garbage v2 images easier to interpret. It is not a correction of a train/validation breach.

The two lists share no path. Every training-copy group has exactly two members, one Garbage v2 file and one frozen training file.

## Counts

| Set | Cardboard | Glass | Metal | Paper | Plastic | Trash | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Category-policy candidate | 1411 | 1736 | 930 | 1336 | 1597 | 453 | 7463 |
| Validation leakage removed | 79 | 72 | 75 | 108 | 91 | 9 | 434 |
| Training redundancy removed | 308 | 289 | 320 | 457 | 360 | 42 | 1776 |
| Remaining candidate | 1024 | 1375 | 535 | 771 | 1146 | 402 | 5253 |

Provenance for the 434 is `excluded_validation_copies.csv` (432 byte-identical, 2 near-copies already accepted in the prior proposal). Provenance for the 1,776 is `excluded_training_copies.csv`, taken from the file-SHA groups in the leakage audit whose datasets are `garbage_v2|trashnet_train`.

## Decision

GO for keeping this directory as an unfrozen candidate. NO-GO for freezing it, deleting files, or training on it.
