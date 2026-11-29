# Household label-conflict proposal

Status: proposed, not applied. `household/included_manifest.csv` still has 6,000 rows. No file was deleted or relabeled.

## Criterion

The training task assigns one of six classes to each image. No repository document defines a separate rule named "semantic dominance." For these eight groups the existing single-label rule is enough: each group is one photograph stored under two mapped classes, and the frame shows both materials. No class is a defensible single label, so the proposal is to exclude every copy.

## Affected files

Eight groups, 17 files.

| Group | Classes | Files |
| --- | --- | --- |
| 1 | metal, plastic | aluminum soda can Image_250; plastic soda bottle Image_68 |
| 2 | glass, plastic | glass beverage Image_23; plastic water bottle Image_60 |
| 3 | glass, plastic | glass beverage Image_67; plastic soda bottle Image_148 |
| 4 | paper, plastic | paper cup Image_109; plastic cup lid Image_189 |
| 5 | paper, plastic | paper cups Image_126 and Image_77; plastic cup lid Image_163 |
| 6 | paper, plastic | paper cup Image_180; plastic cup lid Image_228 |
| 7 | paper, plastic | paper cup Image_198; plastic cup lid Image_129 |
| 8 | paper, plastic | paper cup Image_235; plastic cup lid Image_182 |

Class effect if later approved: metal 1000 to 999, glass 750 to 748, paper 1000 to 994, plastic 2750 to 2742, cardboard 500 unchanged, trash 0 unchanged. The Household candidate would be 5,983.

A ninth cross-class byte match, Garbage `plastic/plastic_155.jpg` with TrashNet `glass/glass389.jpg`, is outside these eight groups. The Garbage file is already in the 1,776 training-copy exclusion. The TrashNet file stays in the frozen training manifest. This proposal does not relabel it.

## Decision

NO-GO for applying the 17 exclusions until a separate approval. The proposal itself is ready for that decision.
