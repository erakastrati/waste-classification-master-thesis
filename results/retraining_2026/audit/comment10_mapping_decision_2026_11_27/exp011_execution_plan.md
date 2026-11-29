# EXP-011 execution plan (specify only — freeze and training unauthorized)

**Current state.** Mapping decision GO. Proposed membership 16,538 is arithmetic-consistent and unfrozen. Live `src/exp011_proposed_2026_11_27/protocol.py` still encodes TRAIN_N = 16,578, Garbage 5,253, MANIFEST_SHA256 `d855879f…`, AUTHORIZATION_REVOKED True. Parent field already names EXP-008 `93d33179…`. Contaminated checkpoint `655af589…` is INVALID. No versioned 16,538 CSV exists.

**Relevant requirements.** Protocol freeze-before-train; §§2–6; Comments 10, 12, 13, 14, 29, 35/508. Author: do not freeze, train, promote, or score the 600 in this step.

**Risk assessment.** Writing a freeze CSV or flipping protocol constants without an explicit freeze grant would start the freeze. Training against 16,578 would repeat leakage. Using EXP-007 `e2bdff0b…` as the EXP-011 parent would skip EXP-008.

**Evidence.** `proposed_membership.json` SHA-256 `7d4c08f4deaa7590dc4d1a97c429f398859477ae8990ba5d17daa8dba6cee007`; this folder’s `exclusions_40.csv`; EXP-008 `selection.json`; corrected-integrity `protocol.py` (already points at `93d33179…`, EXECUTION_AUTHORIZED False, MANIFEST_FROZEN False).

**Decision.** Execution plan **GO** as a specification. Freeze **NO-GO**. Training **NO-GO**. Implementing the CSV/protocol corrections **NO-GO** until the author grants that step.

**Next action.** Stop after this checklist. Await freeze-prep authorization.

**Retraining impact.** A clean EXP-011 run will still be required after a future freeze. The contaminated interrupted run must not be resumed.

---

## 1. Final proposed membership (not frozen)

16,538 images = 16,578 contaminated list minus 40 unique Garbage v2 paths.

| Source | n |
|---|---:|
| TrashNet train | 2,016 |
| TACO | 3,652 |
| Household | 5,657 |
| Garbage v2 | 5,213 |
| **Total** | **16,538** |

Validation: 492, hash `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`. Frozen flag remains false.

## 2. All 40 exclusions

Machine list: `exclusions_40.csv`. Groups (pairwise disjoint, union = 40):

| Group | n | Meaning |
|---|---:|---|
| `val_same_source_leak_still_in_16578` | 9 | Garbage copies of frozen-val photographs that were still in the 16,578 CSV |
| `sha256_train_side_copy_of_omitted_validation` | 6 | SHA-256 copies of omitted validation partners, train-side redundancy |
| `author_visual_T01_T25_confirmed_same_photograph` | 25 | Author visual register CONFIRMED_SAME_PHOTOGRAPH |

By folder: glass 31, metal 4, paper 5. Class-count delta 16,578 → 16,538: glass 2,646 → 2,615 (−31), metal 2,223 → 2,219 (−4), paper 2,421 → 2,416 (−5); cardboard/plastic/trash unchanged.

These 40 are **in addition to** earlier Garbage filters already absent from 16,578 (exact val copies, 1,776 train-side exact copies, etc.). Do not drop a second 456-file historical list.

## 3. Class counts and weights

Formula `N / (6 * n_c)`, N = 16,538, training labels only, validation unweighted.

| Class | n_c | Weight |
|---|---:|---:|
| cardboard | 2,061 | 1.3373766779880316 |
| glass | 2,615 | 1.0540471637985978 |
| metal | 2,219 | 1.242151119122728 |
| paper | 2,416 | 1.1408664459161149 |
| plastic | 6,189 | 0.4453600473959175 |
| trash | 1,038 | 2.655427103403982 |

Acceptance: recompute from the frozen CSV; abort if any weight differs at 1e-12 relative to this table after freeze, or if `/biological/` appears.

## 4. Required manifest and protocol corrections (specify, not executed)

| Artifact | Current | Required |
|---|---|---|
| `results/retraining_2026/manifests/exp011_proposed_2026_11_27/training_manifest.csv` | 16,578, SHA `d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce` | **Preserve.** Do not overwrite. |
| Versioned 16,538 CSV | **Absent** | New dated directory, e.g. `…/exp011_proposed_16538_…/training_manifest.csv`, derived as contaminated rows minus the 40 paths, SHA-256 recorded |
| `src/exp011_proposed_2026_11_27/protocol.py` | TRAIN_N=16578, Garbage=5253, COUNTS glass=2646 metal=2223 paper=2421, TRAIN_STEPS=519, AUTHORIZATION_REVOKED True, MANIFEST_SHA256=`d855879f…` | Point at the new CSV; TRAIN_N=16538; SOURCE Garbage=5213; class counts as table; TRAIN_STEPS=`ceil(16538/32)=517`; new SHA; keep PARENT_SHA256=`93d33179…`; EXECUTION_AUTHORIZED False until a training grant; HELD_OUT_600_AUTHORIZED False |
| `src/exp011_proposed_2026_11_27/train.py` | Aborts because AUTHORIZATION_REVOKED / 16,578 | Must abort on 16,578 and on contaminated checkpoint `655af589…`; must not resume the interrupted directory |
| `src/exp011_corrected_integrity_2026_11_27/` | Derives 16,538; MANIFEST_FROZEN False | Keep as the derivation source; do not treat it as a freeze |

`proposed_membership.json` `frozen: false` stays false until an explicit freeze grant.

## 5. Parent checkpoint

| Role | Path | SHA-256 |
|---|---|---|
| **EXP-011 parent** | `experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/best.keras` | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` |
| EXP-008 parent (not EXP-011) | EXP-007 weighted | `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513` |
| Invalid | contaminated EXP-011 interrupted | `655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c` |

Acceptance: live SHA-256 of the keras file equals `93d33179…` immediately before training; trainable head only; BatchNorm frozen (EXP-008 recorded 49 BN layers, 0 trainable; 164,742 trainable parameters).

## 6. Seeds, hyperparameters, callbacks, selection

Match EXP-008-proposed / EXP-005-proposed protocol (do not introduce a new design):

| Setting | Value |
|---|---|
| Training seed | 42 (single seed; disclose) |
| Image size | 224×224 |
| Batch size | 32 |
| TRAIN_STEPS | 517 |
| VAL_STEPS | 16 |
| Optimizer | Adam, 1e-5, β1=0.9, β2=0.999, ε=1e-7, amsgrad=false |
| Loss | sparse_categorical_crossentropy |
| Metrics | accuracy |
| Max epochs | 15 |
| EarlyStopping | patience 5, monitor `val_accuracy` on the frozen 492, restore best |
| ModelCheckpoint | `best.keras`, monitor `val_accuracy` |
| Selection | highest `val_accuracy` within 15 epochs; **equal value does not replace** `best.keras` |
| Augmentation | same as parent: horizontal flip, rotation 0.15, zoom 0.15, contrast factor (0, 0.2) |
| Class weights | table above, training loss only |
| Oversampling / undersampling / TTA / background removal | false |
| Decoder | training decoder remains `tf.image.decode_image` without EXIF transpose (existing pipeline; do not silently change) |
| WebP bytes named `.jpg` | `paper_1227.jpg`, `paper_1272.jpg` retained; disclose decoder risk |

## 7. Required training artifacts (protocol §4 + Comments 13/14/29)

The trainer must write, without overwriting historical EXP-011 contaminated files (use a new run directory):

1. Resolved `run_config.json` (architecture EfficientNetB0 Phase-1 parent, LR, BN frozen, val set identity, seed, hashes).
2. Frozen manifest copy + SHA-256 + exclusion report (the 40 plus prior Garbage filters).
3. `environment.json` (Python, TensorFlow, Keras, platform).
4. `history.json` (per-epoch train/val loss and accuracy) — Comment 29 curves.
5. `best.keras` + SHA-256.
6. `selection.json` (epoch, val_accuracy, rule, checkpoint SHA).
7. `class_weight.json` with the six numbers.
8. `val_predictions.csv`: 492 rows, true label, predicted label, **all six probabilities**.
9. `evaluation.json`: accuracy, macro-F1, per-class P/R/F1, confusion matrix, `independent_test_set: false`.
10. `status.json`: completed / errors; `held_out_600_accessed: false`; `downstream_activated` only if later granted.
11. Lineage: parent path + `93d33179…`.

A console log is not sufficient.

## 8. Finite freeze-authorization checklist

Do **not** mark any row done in this step except mapping documentation.

| # | Action | Acceptance criterion | Status now |
|---|---|---|---|
| F1 | Mapping decision recorded | This folder; author retain-trained-map | **Met** |
| F2 | Comment 10 (a)–(d) appendix + thesis text | `appendix_comment10_tables.md`, `thesis_comment10_clauses.md`; trained counts; biological removal; EXP-008 ratios; semantic limitation | **Met as documents** (Word thesis not edited) |
| F3 | Comment 14 resolved | EXP-005 comparison stands; EXP-011 not required to train two arms | **Met as documents** |
| F4 | 35-comment audit reused, not repeated | `committee_readiness_audit_2026_11_27/` untouched | **Met** |
| F5 | Held-out qualified close-out preserved | Flags False; detector files not overwritten | **Met** |
| F6 | Versioned 16,538 CSV written in a **new** directory | n=16,538; sources 2016/3652/5657/5213; class counts match; SHA recorded; 16,578 CSV unchanged | **Not done** |
| F7 | Live EXP-011 protocol retargeted off 16,578 | TRAIN_N=16538; Garbage=5213; steps=517; new SHA; parent still `93d33179…`; EXECUTION_AUTHORIZED False | **Not done** |
| F8 | Train.py rejects contaminated ckpt and 16,578 | Abort strings name INVALID `655af589…` and 16,578 | **Not done** (still 16,578-oriented revoke) |
| F9 | Freeze preflight on the new CSV | Protocol §6 inspect/verify/dry-run/evidence; overlap 0 vs 492; 0 `/biological/`; 0 `real_test_dataset` markers; parent bytes match | **Not done** |
| F10 | `proposed_membership.json` / summary `frozen: true` only after grant | Explicit freeze grant **after** F6–F9 | **Not done** |
| F11 | Official acceptance of EXP-005/007/008 | Separate author grant; reconstructed EXP-005 envelope stays labeled | **Not done** |
| F12 | Training authorization | Separate grant **after** freeze; seed 42; no 600; new run directory | **Not done** |

**Freeze now: NO-GO** because F6–F10 are open. **Train now: NO-GO.**

## 9. Still unauthorized

- Retraining EXP-005/007/008
- Promoting proposed checkpoints
- Scoring the 600 or the 78
- Reopening `HELD_OUT_600_AUTHORIZED` / `EXECUTE_HELD_OUT_GLOB`
- Editing Word Table 19
- Resuming the contaminated EXP-011 directory
- Repeating Garbage v2, 35-comment, or held-out detector audits without new evidence
