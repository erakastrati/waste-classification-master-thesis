# SSCD control study — 3 December 2026

Decision: **NO-GO** for a supplementary SSCD audit of the Real World Dataset.

The locked rule found no cosine threshold that recovers 95% of the calibration copies while keeping the hard-negative false-positive rate at or below 10%. The confirmation scores were not used to choose another threshold. No Real World Dataset photograph was embedded.

## Locked rule

Written before any score, in `preregistration.json` (SHA-256 `61d2e605faacb8c70bc2797eadcfb5ee590386e8dcbfe307e11ab522149e7e12`).

A copy is predicted when cosine similarity is at least `t`. On the calibration pairs only, `t` had to be the highest observed cosine with recall at least 0.95 and hard-negative false-positive rate at most 0.10. If no such `t` existed, the limits were not to be relaxed and the confirmation pairs were not to be searched.

That limit is the scientific question. A useful additional detector has to recover transformed copies without calling a different photograph of a similar waste object a copy. The published DISC example of 0.75 was not used.

## Controls

Positives: 33 author-confirmed copy pairs (8 TrashNet copied frames and 25 Garbage v2 / TrashNet pairs) plus 168 synthetic copies of 24 frozen TrashNet training photographs, four per class. The transforms, fixed in advance, were a short-side resize to 128, rotation by 90 degrees, rotation by 15 degrees, horizontal mirror, vertical mirror, a center crop of half the width and height, and JPEG quality 20.

Hard negatives: 9 author-confirmed pairs of different photographs of visually similar objects, including `trash130.jpg` / `trash131.jpg`.

Identities were split with seed 20261204 before scoring. Calibration had 101 positives and 5 hard negatives. Confirmation had 100 positives and 4 hard negatives. No photograph in a pair was placed in both splits.

Thirty-one TrashNet pairs already judged unrelated were scored afterwards as a description only. They did not enter the threshold rule.

Pixels were read without EXIF transpose, matching the accepted audit. The model was the frozen `sscd_disc_mixup` TorchScript file, 98,791,638 bytes, SHA-256 `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`. Its vectors are 512-dimensional and already L2-normalized (median norm 1.0), so no extra normalization, whitening, or score normalization was applied. The model was not fine-tuned.

## Result

No calibration threshold met both limits.

The highest cosine that called none of the five calibration hard negatives a copy recovered 64 of 101 copies (recall 0.634). The first hard negative, `plastic202.jpg` against `plastic395.jpg`, scores 0.768. Reaching recall 0.95 requires a threshold of 0.573, and that threshold calls 3 of the 5 hard negatives copies (false-positive rate 0.60). With only five hard negatives, one error is already a rate of 0.20, so the 0.10 ceiling admits no errors. Precision is undefined because no threshold was adopted.

Calibration cosine, copies versus hard negatives:

| Group | n | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|
| Copies | 101 | 0.486 | 0.837 | 0.994 |
| Hard negatives | 5 | 0.359 | 0.691 | 0.768 |

The copy types separate cleanly when the edit is small. Confirmed real copies scored 0.854–0.969. Resizing, horizontal mirrors, and JPEG quality 20 also sat above the hard negatives. The copies that fall into the hard-negative range are the center crops (0.486–0.707), the 15-degree rotations (0.576–0.787), and most 90-degree rotations (0.599–0.824). Vertical mirrors sit in between (median 0.801).

The untouched confirmation hard negatives show the same overlap. `trash131.jpg` against `trash130.jpg`, the same tube in two photographs, scores 0.895. That is inside the range of the author-confirmed real copies. This pair was not used to pick a threshold.

Unrelated pairs that had fooled texture correlation scored 0.002–0.475. SSCD separates those. It does not separate a transformed copy from a second photograph of a similar object.

## Comparison with the existing audit

On the same pixels, the existing review band (eight-orientation Hamming distance ≤ 12 and 32×32 ZNCC ≥ 0.75) recovered 77 of 101 calibration copies and 76 of 100 confirmation copies. It recovered every author-confirmed real copy, every resize, both mirrors, every 90-degree rotation, and every JPEG copy. It missed every center crop and every 15-degree rotation.

Those misses are the SSCD scores that overlap the hard negatives. A threshold high enough to avoid the hard negatives also misses them, and its calibration recall (0.634) is below the existing review band (0.762). SSCD does not close the gap left by the hash and ZNCC rules.

## Cost and environment

The run used an isolated virtual environment, not the thesis training environment. Inference was on the CPU of this Intel machine. Loading the model took 0.4 seconds. Embedding 312 images took 56.7 seconds, 0.18 seconds per image. The existing hash, ZNCC, and SIFT measurements took 38.9 seconds. Original audit hashes are unchanged:

| File | SHA-256 |
|---|---|
| `adjudication.csv` | `366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b` |
| `candidates.csv` | `9bcf0a36ec4fcea2276c998e2dbfcb64f22121c4ce17b940d31dd2fb4dc8495e` |
| `report.json` | `99f3e3335906a64f3b164cabd543ab2f515fd2f4eed2a9015c4431cd66f6ee50` |

## Limitations

Nine hard-negative pairs cannot estimate a 10% false-positive rate precisely. The failure here is not a lack of sample size. The copy scores and the similar-object scores occupy the same interval. The synthetic edits are not the same as a re-photograph. SSCD remains a whole-image descriptor, so a small object inside a larger frame was not the test. No result from this study changes EXP-001 through EXP-012.

## Recommendation

Do not run SSCD on the 600 photographs or on the 22,100 gallery records. A high score would not establish a copied photograph, and a low score would not clear an unresolved pair. The accepted audit remains the evidence for Committee Comment 12.
