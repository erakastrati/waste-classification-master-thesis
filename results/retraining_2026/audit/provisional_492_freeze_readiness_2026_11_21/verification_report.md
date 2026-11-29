# Freeze-readiness check — green bottle and nine low-keypoint images

Status: **read-only. The manifests were not frozen and were not edited.**

Manifests after this check:

| File | Count | SHA-256 |
|---|---:|---|
| `train.txt` | 2,016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| `val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |

## Decision

**GO** for a documented freeze of these two files under photograph-level independence.

This report does not freeze them. Freezing still needs an explicit instruction.

## Green bottle

| File | Side |
|---|---|
| `plastic360.jpg` | training |
| `plastic313.jpg` | training |
| `plastic421.jpg` | validation |

Sheet, original pixels, labels in the margin only: `green_bottle_plastic360_plastic313_plastic421.png`.

Eight-orientation perceptual hash and 32×32 correlation, identity of the second image against all eight orientations of the first:

| Pair | Minimum hash | Best correlation | Same photograph |
|---|---:|---:|---|
| `plastic360` / `plastic313` | 16 | 0.809 | No. Same label face, different frame and shadow |
| `plastic360` / `plastic421` | 16 | 0.478 | No. Nutrition panel versus the flower face |
| `plastic313` / `plastic421` | 16 | 0.251 | No. Same distinction |

The shared evidence is product appearance: a crushed green bottle, green cap, white background. That is not enough to call them one physical bottle. No dent, tear, or other mark on the nutrition side can be identified on the flower side. Object identity stays **unresolved**.

P038 is the confirmed pair `metal149.jpg` and `metal9.jpg`, both in training. The split rule keeps a group that has already been confirmed as one physical object on one side. It does not extend to an unresolved group or to similar products. No manifest action follows from the green bottle.

## Nine low-keypoint validation images

Method, not SIFT: eight-orientation pHash and dHash of all 2,016 training images, 32×32 correlation, and an 8-bin RGB histogram cosine. Each of the nine was compared with every training image. The closest hash neighbor and the highest-correlation neighbors were opened.

Smooth images collide on these measures. `cardboard110` has 247 training images at hash distance 12 or below. `plastic2` has 242. A close hash is not a copied frame. The photographs decide.

| Validation | Closest hash | Correlation of that neighbor | What the pictures show |
|---|---:|---:|---|
| `cardboard110` | 3, `cardboard379` | 0.301 | Brown board. The training frame has a torn white edge. Different photograph |
| `glass212` | 10, `metal179` | 0.465 | Jar mouth versus a different object |
| `metal12` | 14, `paper337` | −0.117 | No training image inside hash 12. Can rim versus other surfaces |
| `paper294` | 8, `paper419` | 0.837 | Blank card. Highest correlation is `paper22` at 0.975 and hash 16, which is handwritten paper |
| `paper95` | 5, `paper582` | 0.517 | Envelope corner versus lined paper |
| `plastic12` | 6, `plastic26` | 0.618 | White slotted piece versus a different object |
| `plastic150` | 6, `plastic3` | 0.808 | Small white piece versus a clear dome-and-rectangle piece |
| `plastic2` | 3, `paper261` | 0.858 | Clear plastic piece versus lined notebook paper |
| `plastic59` | 10, `plastic250` | 0.761 | Frosted container corner versus a jug with an orange cap |

Confirmed same photograph: 0. A missing SIFT keypoint was not treated as proof that an image is unique.

Limitation: `cardboard110` is an undifferentiated brown field. Another close-up of similar board would be hard to separate by hash alone. The nearest training frame is visibly different, and its thumbnail correlation is 0.30.

## Freeze questions

1. Confirmed photograph-level leakage remaining: none in the reviewed evidence.
2. Confirmed same-object group crossing the split: none. P038 is inside training. `trash130.jpg` is on neither side.
3. The unresolved green-bottle identity does not affect a photograph-level claim. It would matter only for a claim that every physical object appears on only one side.
4. Disclose: photograph-level scope; unresolved green-bottle identity; featureless-image hash collisions; crops below 55% and non-similarity transforms not searched; local-feature retrieval was top-5, not all pairs; nine validation images have too few keypoints for that retrieval and were screened here by hash, correlation, color, and visual review.
5. The 2,016/492 manifests are ready for a documented freeze. They were not frozen.
