# Minimum remaining requirements for official acceptance of EXP-005/007/008

These runs are completed proposed seed-42 experiments on the freeze split. They are preserved. Mapping retraining is not authorized. This note does **not** promote them.

**Current state.** Checkpoints exist and live bytes matched the recorded hashes in the 27 November readiness audit. EXP-005 lacks original `run_config.json` / `status.json` / `selection.json` / `environment.json`. EXP-007 and EXP-008 have those files. `downstream_activated` is false. Historical `experiments/EXP-005/` (501-image) is a different lineage and must stay untouched.

**Relevant requirements.** Protocol: never silently replace a historical checkpoint; record lineage. Comment 13 hyperparameter table. Comment 9(b) selection-vs-reporting limitation. Comment 14 weight table.

**Risk assessment.** Calling the proposed directories “official” without a grant mixes them with 501-image historical files in the thesis. Fabricating EXP-005 `run_config.json` inside the run directory would look like a contemporaneous record.

**Evidence.** Readiness audit `verification.json`; reconstructed EXP-005 envelope in this folder; EXP-007/008 `run_config.json` and `selection.json`.

**Decision.** Official acceptance **NEEDS VERIFICATION** until the author issues an explicit grant. Administrative reconstruction **GO** (this folder). Promotion of files into `experiments/EXP-005/` or renaming proposed dirs **NO-GO** in this step.

**Next action.** Await an official-acceptance grant. Do not copy reconstructed JSON into the EXP-005 run directory.

**Retraining impact.** None if the trained map is kept (author decision already recorded). Retraining would be required only if `comment10_corrected` were later adopted, which this mapping decision forbids as the experimental design.

---

## What is already sufficient as scientific evidence

| Check | EXP-005-proposed | EXP-007-proposed | EXP-008-proposed |
|---|---|---|---|
| Completed `best.keras` | yes, both arms | yes, weighted | yes, weighted |
| SHA-256 of selected checkpoint | `0e12dcaa…` weighted; `53805cd7…` unweighted | `e2bdff0b…` (parent of EXP-008, **not** EXP-011 parent) | `93d33179…` (**intended EXP-011 parent**) |
| Parent | freeze EXP-004 `1520ad90…` | EXP-005 weighted `0e12dcaa…` | EXP-007 `e2bdff0b…` |
| Split | 2,016 / 492 freeze | same | same |
| Mapping | TACO 3,652 | RealWaste 3,587 | TACO 3,652 + Household 5,657 |
| `history.json` / `evaluation.json` / `val_predictions.csv` | yes | yes | yes |
| `class_weight.json` | yes | yes | yes |
| Original `run_config.json` | **missing** | yes | yes |
| Original `selection.json` | **missing** (reconstructed epoch 1) | epoch 2 of 7 | epoch 1 of 6 |
| 600 accessed | no | no | no |

## Minimum remaining administrative items

1. **Explicit author grant** that the `*-proposed-2026_11_26` directories are the official thesis chain for EXP-005, EXP-007, and EXP-008, distinct from historical 501-image `experiments/EXP-00x/` directories.
2. **Keep the reconstructed EXP-005 envelope in this audit folder.** Do not write it into the run directory as if it were original.
3. **Thesis disclosures (documentation, not retraining):**
   - single seed 42;
   - EXP-005 and EXP-008 selected epoch 1;
   - 492 validation used for EarlyStopping/ModelCheckpoint and for reported accuracy;
   - weighted arm precommitted for downstream;
   - McNemar on EXP-005 is exploratory (p = 0.6875).
4. **Thesis tables:** Comment 13 hyperparameters (EXP-005 from the reconstructed envelope; 007/008 from original `run_config.json`); Comment 14 weights (table in `comment14_resolution.md`).
5. **Do not overwrite** `experiments/EXP-005/`, `experiments/EXP-007/`, `experiments/EXP-008/` historical trees, `results/duplicate_check`, or `results/final_dataset_audit`.
6. **Do not treat** `downstream_activated: false` as a training license for EXP-011.

No additional training run is required for mapping. No unweighted EXP-007 or EXP-008 arm is required for Comment 14.
