# Household single-label candidate

Status: proposed input, not a frozen training manifest. The 6,000-image category-policy candidate is unchanged. No source file was deleted.

## Exclusion

All 17 files in the eight confirmed conflicting groups are excluded. Each group is one photograph stored under two mapped classes, so it has no defensible single label.

Every excluded file and every retained file was hashed again. All 5,983 retained hashes and all 17 excluded hashes match the 6,000-image manifest. The candidate has 5,983 symlinks and no broken link.

| Class | Removed | Remaining |
| --- | ---: | ---: |
| Cardboard | 0 | 500 |
| Glass | 2 | 748 |
| Metal | 1 | 999 |
| Paper | 6 | 994 |
| Plastic | 8 | 2,742 |
| Trash | 0 | 0 |
| Total | 17 | 5,983 |

The file list is `excluded_label_conflicts.csv`.
