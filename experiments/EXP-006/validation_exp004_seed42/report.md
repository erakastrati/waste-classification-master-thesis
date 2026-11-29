# EXP-006 validation comparison

Inference only, on the approved 501-image TrashNet validation manifest. The model is the published EXP-004 seed-42 checkpoint. No weights were updated, and rembg settings were not changed after these scores.

Original images: 455/501 correct, accuracy 0.908183632734531, macro-F1 0.9021894270061918.
Background removed and composited onto white: 370/501 correct, accuracy 0.7385229540918163, macro-F1 0.7117173154240809.

The paired difference is 8 images corrected by rembg and 93 images made incorrect. 393 predicted classes stayed the same. The net change is 85 fewer correct images.

Correct counts by class, original then background-removed:

- cardboard: 74/80 to 41/80
- glass: 94/100 to 92/100
- metal: 73/81 to 65/81
- paper: 108/117 to 87/117
- plastic: 82/96 to 71/96
- trash: 24/27 to 14/27

Cardboard accounts for 34 of the 93 newly incorrect images and one of the eight corrections. Paper accounts for 22 newly incorrect images. Glass changes the least.

These are validation results. The same 501 images selected this checkpoint, so the comparison is a paired preprocessing contrast on the selection set. It is not an independent test. The 600-image real-world set was not scored. Only seed 42 was evaluated. U2-Net can remove part of a printed, transparent, or irregular object, and the white composite replaces the original background; both are part of the measured intervention. The historical 78-image TACO result is a different comparison.

Pillow emitted one deprecation warning per image from `rembg`’s U2-Net session, and Keras emitted the known `input_layer_1` input-structure warning once per batch. The original-image probabilities still matched the saved EXP-004 table, so those warnings did not change the reproduced scores.
