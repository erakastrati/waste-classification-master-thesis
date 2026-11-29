# EXP-006 validation comparison, EXP-005-weighted seed 42

Validation-set paired preprocessing comparison on the already selected
EXP-005-weighted seed-42 checkpoint. Inference only. No weights were
updated, and rembg settings were not changed after these scores.

This is not independent real-world test accuracy. The same 501 images
selected the EXP-004 parent and this EXP-005-weighted checkpoint.
The 600-image real-world set was not scored. The result was not used
to select or replace the EXP-007 parent.

Methodological issue resolved: the earlier corrected EXP-006 evaluation
measured rembg on the EXP-004 seed-42 checkpoint. This file measures
the same intervention on the approved TACO-lineage checkpoint,
`experiments/EXP-005-weighted/runs/seed_42/best.keras`.

Original images: 453/501 correct, accuracy 0.904192, macro-F1 0.898822, loss 0.329501.
Background removed: 369/501 correct, accuracy 0.736527, macro-F1 0.707518, loss 0.771362.
rembg corrected 8 images, made 92 incorrect, and left 393 predicted classes unchanged.

The completed EXP-004 comparison remains in
`experiments/EXP-006/validation_exp004_seed42/`.
Historical 78-image and 600-image figures stay archived.
Committee comment 24, EXP-006 and EXP-010 on the 600-image set,
remains open. Comment 10 remains open.
