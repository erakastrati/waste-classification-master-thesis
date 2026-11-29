# EXP-005 reconstructed run envelope

**Label: RECONSTRUCTED, 27 November 2026.** This file is not an original training artifact. It was assembled from files that already existed. It was **not** written into `experiments/EXP-005-proposed-2026_11_26/`. Missing original files were not fabricated there.

**Current state.** Both EXP-005-proposed arms completed on seed 42. The run directories contain `best.keras`, `evaluation.json`, `history.json`, `class_weight.json`, and `val_predictions.csv`. They do **not** contain `run_config.json`, `status.json`, `selection.json`, or `environment.json`.

**Relevant requirements.** Comment 13 (hyperparameter table). Protocol §4 evidence list. Do not invent historical environment records.

**Risk assessment.** Copying a reconstructed `run_config.json` into the experiment directory would look like an original run file. That is why reconstruction stays in this audit folder.

**Evidence.** Paths and SHA-256 values below; `src/exp005_proposed_2026_11_26/protocol.py`; freeze EXP-004 `selection.json`; EXP-005 manifest summary.

**Decision.** Reconstruction **GO** as labeled audit metadata. Treating it as an original EXP-005 `run_config.json` **NO-GO**.

**Next action.** Use this envelope for the thesis hyperparameter table. Official chain acceptance remains a separate author grant.

**Retraining impact.** None.

---

## Verified from existing artifacts

| Item | Value | Source |
|---|---|---|
| Parent | `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras` | protocol.py |
| Parent SHA-256 | `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` | freeze `selection.json`; live bytes previously matched |
| Split | `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21` | protocol.py |
| Train / val SHA-256 | `bc768a67…` / `4b82f0a6…` | protocol.py |
| Training n | 5,668 = 2,016 + 3,652 | manifest summary |
| Manifest SHA-256 | `c28dce98b40b405ea0c86420884bc06ceefb44926dbc184658f3821808fb2e6c` | summary.json |
| Seed | 42 (single seed) | protocol.py; evaluation.json `single_seed: true` |
| Image size / batch | 224×224 / 32 | protocol.py |
| Loss | `sparse_categorical_crossentropy` | protocol.py |
| LR / max epochs / patience | 1e-5 / 15 / 5 | protocol.py |
| Optimizer | Adam (β1=0.9, β2=0.999, ε=1e-7, amsgrad=false) | protocol.py |
| Selection rule | highest `val_accuracy` within 15 epochs; equal value does not replace `best.keras` | evaluation.json |
| Validation | unweighted; same 492 images used for selection and reporting | evaluation.json |
| Held-out 600 | not scored | evaluation note |

Class counts: cardboard 595, glass 566, metal 789, paper 677, plastic 2,405, trash 636.

Weighted-arm weights `N/(6 n_c)`: cardboard 1.5876750700280111, glass 1.6690223792697292, metal 1.1972961554710604, paper 1.395371738060069, plastic 0.3927927927927928, trash 1.4853249475890986. Applied to training loss only. Unweighted arm `class_weight.json` records `"record": null`.

## Reconstructed selection (from history, labeled)

Weighted `history.json` `val_accuracy`: epoch 1 = 0.9024389982223511, epoch 2 = 0.9024389982223511, then lower. Under the equal-does-not-replace rule the selected epoch is **1**. `evaluation.json` accuracy 0.9024390243902439, macro-F1 0.8963844906395663. Checkpoint SHA-256 `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534`. Six epochs completed (patience 5 after the first maximum).

Unweighted `val_accuracy` epoch 1 = 0.8983739614486694, then lower. Selected epoch **1**. Evaluation accuracy 0.8983739837398373, macro-F1 0.8952093242479283. Checkpoint SHA-256 `53805cd79c3f2622e02d508214ef332374504fdd8e43b844fd728afacaff6836`.

Both prediction CSVs have 492 rows.

## Not recorded — do not fabricate

| Missing original file | Handling |
|---|---|
| `run_config.json` | Reconstructed hyperparameters from `protocol.py` in this audit folder only |
| `selection.json` | Epoch reconstructed from `history.json` as above |
| `status.json` | Completion inferred from evaluation + six-epoch history; no original timestamp |
| `environment.json` | **Absent.** Sibling EXP-007-proposed `run_config.json` recorded TensorFlow 2.16.2, Keras 3.10.0, Python 3.9.21, macOS 15.7.9. That is **not** an EXP-005 environment record |

Machine-readable copy: `exp005_reconstructed_run_envelope.json`.
