# Frozen-split retarget preflight — 21 November 2026

Decision for readiness to **request** training authorization: **GO for EXP-001 through EXP-004 only**.

This is not permission to train. EXP-005 through EXP-012 remain **NO-GO**. No training, inference, checkpoint selection, or held-out evaluation was run.

## 1. Frozen manifests

| Role | Path | Count | SHA-256 |
| --- | --- | --- | --- |
| Training | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/train.txt` | 2016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Validation | `results/retraining_2026/manifests/trashnet_seed42_2016_492_photolevel_freeze_2026_11_21/val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| Freeze record | `.../freeze_record.json` | — | `ae852345cc23f70013328c033733f916dc88ef60e8fb63f47c9396563eab5c85` |

Identifier: `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21`. Freeze files are mode `0444`. Validation class counts: cardboard 80, glass 100, metal 78, paper 112, plastic 96, trash 26. Training counts are unchanged. Path overlap is 0. The nine omitted validation files are absent. P038 stays in training. No held-out path is present.

## 2. Files changed

Active configuration, new:

- `src/retraining/frozen_split_2026_11_21.py`
- `src/retraining/frozen_split_preflight.py`

Active EXP-001–EXP-004 loader and writers:

- `src/retraining/data.py`
- `src/retraining/train.py`
- `src/retraining/preflight.py`
- `src/retraining/protocol.py` (historical 501-image constants kept; active loader does not use them)
- `src/corrected_baselines/protocol.py`
- `src/corrected_baselines/evidence.py`
- `src/corrected_baselines/evidence_audit.py`
- `src/corrected_baselines/preflight.py`
- `src/corrected_baselines/report.py`
- `src/corrected_baselines/train.py`

Clean-parent refusals, without executing the experiments:

- `src/exp005/model.py`, `train.py`, `evidence.py`, `preflight.py`, `weighted_preflight.py`
- `src/exp006/evaluate.py`, `evaluate_weighted.py`
- `src/exp007/model.py`, `train.py`, `evidence.py`, `preflight.py`
- `src/exp008/model.py`, `train.py`, `household.py`
- `src/exp009/infer.py`
- `src/exp010/compute.py`
- `src/evaluation/evaluate_final_model.py`

Not modified: frozen and historical manifests, dataset images, checkpoints, prediction tables, `registry.json`, `table19_readiness.md`, EXP-012 / seed-study constants, and `src/exp008/registry.py`.

## 3. Before / after

| Setting | Historical record, kept | Active clean rerun |
| --- | --- | --- |
| Validation manifest | `trashnet_seed42_dedup/val.txt`, 501, `b4b344db…22cb5` | frozen `val.txt`, 492, `4b82f0a6…11cc` |
| Training manifest | same bytes as the freeze, 2016, `bc768a67…e549` | same file bytes, frozen path |
| `src/retraining/protocol.py` `EXPECTED_VAL_N` | 501 | still 501, so completed-run provenance is not rewritten |
| Corrected-baseline `EXPECTED_VAL_N` | was 501 | 492 |
| Comparison name | `corrected_trashnet_seed42_dedup` | `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21` |
| Output directory | `experiments/EXP-00N/runs/seed_{42,123,456}` | `.../seed_{seed}_freeze_2026_11_21` (does not exist yet) |
| Learning rate, epochs, augmentation, seeds, class weights, BatchNormalization, TTA | unchanged | unchanged |

Adam stays `1e-3` then `1e-5`. Phase lengths stay 10 and 15 epochs. The unfrozen tail stays 30 layers. Batch size stays 32. EXP-001–EXP-004 class weight stays null. EXP-004 augmentation stays horizontal flip, rotation factor 0.15, zoom height 0.15, contrast `[0.0, 0.2]`, training only.

## 4. Tests

`PYTHONPATH=. ./venv/bin/python -m src.retraining.frozen_split_preflight`

Result: **45/45 passed**. Exit code 0.

The test hashed manifests and checkpoint files, checked path counts, and imported configuration records. It did not import TensorFlow, call `fit`, call `predict`, select a checkpoint, or open `data/real_test_dataset`.

The older `src/corrected_baselines/preflight.py` and `src/retraining/preflight.py` still contain forward-pass code. They were not executed.

## 5. The 501-image split is rejected

`reject_manifest` on `trashnet_seed42_dedup/val.txt` raises:

`Refusing the historical 501-image validation manifest ... b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`

The active provenance writer records the frozen validation hash and 492 images. An unexpected manifest path or hash is also refused.

## 6. Historical artifacts preserved

| File | SHA-256 after the edit |
| --- | --- |
| Historical validation manifest | `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5` (501 lines) |
| Historical and frozen training manifests | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| Provisional 492 validation manifest | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| `registry.json` | `3f2bee932362ef5998fecc725b044e994716fa1fe14ec50a47b511114559303c` |
| `table19_readiness.md` | `8e29453609438af2974ada6809b42185c3d3ac6708825c0b9c92743587638e34` |
| Freeze record | `ae852345cc23f70013328c033733f916dc88ef60e8fb63f47c9396563eab5c85` |

## 7. Checkpoint lineage

A clean parent must be a new file under `seed_*_freeze_2026_11_21`. None of those files exist. The historical files were hashed and refused, not loaded:

| Clean experiment | Refused historical checkpoint | SHA-256 |
| --- | --- | --- |
| EXP-005 seeds 42, 123, 456 | `experiments/EXP-004/runs/seed_*/published.keras` | `112501f2…`, `9454eca9…`, `95c4ba97…` |
| EXP-007 | `experiments/EXP-005-weighted/runs/seed_42/best.keras` | `2d1868f6…` |
| EXP-008 | `experiments/EXP-007-corrected/runs/seed_42/best.keras` | `cfde3798…` |
| EXP-009 | `experiments/EXP-008-corrected/runs/seed_42/best.keras` | `45be14d9…` |
| EXP-010 | the EXP-005-weighted, EXP-007, and EXP-008 checkpoints above | the three hashes above |
| EXP-006 | historical EXP-004 seed 42 | `112501f2…` |
| EXP-011 | `results/efficientnet_garbage/efficientnet_garbage.keras` | `cc2cbcd8…` |

`evaluate_final_model.py` raises `SystemExit` before importing the loader, so it cannot open the 600-image set.

## 8. Remaining blockers

| Experiment | Status | Blocker |
| --- | --- | --- |
| EXP-001–EXP-004 | GO to request authorization | Clean output directories are empty. Training is still unauthorized. |
| EXP-005 | NO-GO | No clean EXP-004 parent. Comment 10 is unresolved. |
| EXP-006 | NO-GO | Inference would load the historical EXP-004 checkpoint. That load is refused. |
| EXP-007 | NO-GO | No clean EXP-005-weighted parent. Comment 10 and RealWaste coverage remain open. |
| EXP-008 | NO-GO | No clean EXP-007 parent. `integrity_audit` in `src/exp008/evidence.py` still expects 501 prediction rows for the historical fixture. Household weight interpretation remains a separate design issue. |
| EXP-009 | NO-GO | No clean EXP-008 parent. TTA execution is refused. |
| EXP-010 | NO-GO | All three historical members are refused. |
| EXP-011 | NO-GO | Blocked. Garbage exact-duplicate exclusions in `prepare_comment10.py` are still pinned to the 501-image hash. They must be rebuilt against `4b82f0a6…` before any fine-tune. |
| EXP-012 | Separate historical study | `EXPECTED_VAL_N` remains 505. It must not retune the clean baselines. |

## 9. Committee comments that still apply

- Comments 9 and 25: the clean rerun keeps seeds 42, 123, and 456. Means from the 501-image runs are historical.
- Comment 10: class mapping is not resolved. It blocks fine-tunes. It does not require EXP-001 to be redesigned.
- Comment 12: the TrashNet photograph-level freeze is the active split. External perceptual coverage and the 492-image Garbage exclusion file are not finished.
- Comments 13 and 14: hyperparameters were not changed. Baseline class weight remains null.
- Comment 15: EXP-012 stays on the historical 505-image split.
- Comment 18: a CNN trash-recall claim needs a clean EXP-001 run, which has not been trained.
- Comment 19: the 78-image set stays excluded.
- Comments 21, 24, 28, and 35: the 600-image set was not opened. It is evaluated once, after a published model is chosen.
- Comment 22: McNemar results on 501 images stay historical.
- Comment 23: the five TTA views stay pre-specified. They were not rerun.
- Comment 29: learning curves come from a future clean history file.

The older GO in `results/retraining_2026/audit/evidence_coverage_checklist.md` authorized the 501-image plan. It is not authorization for this split.

## 10. Decision

**Current state:** The frozen 2016/492 split matches the required hashes. The active EXP-001–EXP-004 loader requires that split and rejects the 501-image manifest. Historical counts, registry, Table 19, manifests, and checkpoints were not rewritten. Downstream clean entry points refuse the historical parents.

**Relevant requirements:** Protocol sections 2.A–C and 6, plus the committee comments in section 9.

**Risk assessment:** Starting EXP-001–EXP-004 into the new `seed_*_freeze_2026_11_21` directories does not overwrite the historical runs. Starting EXP-005 or later from a historical checkpoint would contaminate the clean line. Those entry points now stop before loading the historical weights. Comment 10 and the Garbage exclusion rebuild can wait until after EXP-004, and a later change to either one retrains from the affected fine-tune, not from EXP-001.

**Evidence:** This file and the 45/45 result of `src.retraining.frozen_split_preflight`.

**Decision:** **GO** to request training authorization for EXP-001, EXP-002, EXP-003, and EXP-004 on the frozen split. **NO-GO** for EXP-005 through EXP-012. **This preflight is not permission to train.**

**Next action:** Stop. Wait for a separate authorization that names the experiments and seeds to train.

**Retraining impact:** EXP-001–EXP-004 have not been trained on this split. Their historical checkpoints remain the 501-image runs and are not clean parents.
