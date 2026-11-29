# Proposed Table 19 update for EXP-001–EXP-004

Date: 25 November 2026. This proposal is separate from the historical 501-image registry cells and from the current thesis Word file. It does not fill the 600-image column.

Metric set: validation on the frozen 492-image split. All three seeds use that same fixed validation split. The same split selects the EXP-002, EXP-003, and EXP-004 checkpoints. EXP-001 reports the epoch-10 weights. Sample standard deviation uses divisor n−1.

The first table keeps full precision. The presentation table expresses accuracy and Macro-F1 as percentages: 100 times the full-precision mean and sample standard deviation, rounded to two decimal places.

| Experiment | Model | Validation images | Accuracy mean ± sample SD | Macro-F1 mean ± sample SD | Seeds | Held-out 600-image cell |
|---|---|---:|---|---|---|---|
| EXP-001 | CNN, trained from scratch | 492 | 0.5467479674796748 ± 0.003520428470668453 | 0.46625904635847554 ± 0.002661934658214914 | 42, 123, 456 | Not evaluated |
| EXP-002 | MobileNetV2, ImageNet initialization | 492 | 0.8658536585365854 ± 0.002032520325203291 | 0.8568578112077111 ± 0.0035543330680796524 | 42, 123, 456 | Not evaluated |
| EXP-003 | EfficientNetB0, no augmentation | 492 | 0.9058265582655826 ± 0.006209452161186784 | 0.9012925717035655 ± 0.00592008415812544 | 42, 123, 456 | Not evaluated |
| EXP-004 | EfficientNetB0, training-only augmentation | 492 | 0.9071815718157182 ± 0.0011734761568895056 | 0.9007623451732938 ± 0.0029582516701080574 | 42, 123, 456 | Not evaluated |

## Presentation version

Accuracy and Macro-F1 are percentage mean ± sample SD, rounded to two decimal places. All three seeds use the same fixed 492-image validation split. The held-out column is Not evaluated for the current checkpoints.

| Experiment | Model | Validation images | Accuracy mean ± sample SD (%) | Macro-F1 mean ± sample SD (%) | Seeds | Held-out 600-image cell |
|---|---|---:|---|---|---|---|
| EXP-001 | CNN, trained from scratch | 492 | 54.67 ± 0.35 | 46.63 ± 0.27 | 42, 123, 456 | Not evaluated |
| EXP-002 | MobileNetV2, ImageNet initialization | 492 | 86.59 ± 0.20 | 85.69 ± 0.36 | 42, 123, 456 | Not evaluated |
| EXP-003 | EfficientNetB0, no augmentation | 492 | 90.58 ± 0.62 | 90.13 ± 0.59 | 42, 123, 456 | Not evaluated |
| EXP-004 | EfficientNetB0, training-only augmentation | 492 | 90.72 ± 0.12 | 90.08 ± 0.30 | 42, 123, 456 | Not evaluated |

These cells replace the reporting role of the earlier single-run percentages and of the 501-image registry cells. Those older cells stay in their original files as historical records.
