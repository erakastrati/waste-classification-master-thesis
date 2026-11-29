# Remaining research-integrity blockers — EXP-001 through EXP-012

**Date:** 27 November 2026  
**Recorded at:** 2026-11-27T19:31:12.958518+00:00  
**Context:** After qualified close-out of the held-out 600-image integrity audit. This document does not freeze EXP-011, does not train, does not score the 600-image set, and does not edit Table 19.

## Current state

The held-out integrity audit is **qualified-closed**. Confirmed held-out overlap is zero among reviewed pairs. That finding does **not** close experiment-level requirements: frozen-split lineage, class maps, class weights, checkpoint selection, reproducibility, and a separate authorization for any 600-image score.

The sequential training chain in the protocol remains EXP-004 (frozen-split parent) → EXP-005 → EXP-007 → EXP-008 → EXP-011. EXP-006, EXP-009, and EXP-010 are inference or combination stages on that chain. EXP-012 is a historical 505-image learning-rate/batch study and is not a parent of EXP-001–EXP-011.

## Experiment-by-experiment status

### EXP-001 — CNN from scratch

**Decision: GO as frozen-split validation record; NO-GO for 600-image scoring; NO-GO for treating historical 501-image cells as current.**

Three seeds (`42`, `123`, `456`) exist under `seed_*_freeze_2026_11_21` on split `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21` (train SHA `bc768a67…e549`, val SHA `4b82f0a6…c111cc`). Validation mean accuracy 0.5467 ± 0.0035; mean macro-F1 0.4663 ± 0.0027. `class_weight` is null. The 600-image set was not used to train or select. Proposed Table 19 cells exist in `results/retraining_2026/audit/exp001_004_frozen_split_results_2026_11_25/proposed_table19_exp001_004.md` and have **not** been written into the thesis Word table.

**Blockers:** thesis wording of the shared-validation limitation (comment 118); trash-class explanation (comment 145); held-out column remains “Not evaluated”.

### EXP-002 — MobileNetV2 ImageNet

**Decision: GO as frozen-split validation record; NO-GO for 600-image scoring.**

Three freeze seeds. Validation mean accuracy 0.8659 ± 0.0020; mean macro-F1 0.8569 ± 0.0036. Checkpoints selected on the same 492-image validation set. `class_weight` null.

**Blockers:** same shared-validation and held-out-column items as EXP-001. Architecture ranking wording (comment 183) remains open.

### EXP-003 — EfficientNetB0, no augmentation

**Decision: GO as frozen-split validation record; NO-GO for 600-image scoring.**

Three freeze seeds. Seed 123 completed 9 phase-1 epochs; seeds 42 and 456 completed 10. Validation mean accuracy 0.9058 ± 0.0062; mean macro-F1 0.9013 ± 0.0059. Exact McNemar tests versus EXP-002 and EXP-004 exist in `exp001_004_mcnemar_2026_11_25/` (comment 176 for these three experiments is recorded there; the earlier frozen-split narrative that “no McNemar was run” is superseded by that 25 November analysis).

**Blockers:** held-out column; ranking wording.

### EXP-004 — EfficientNetB0, training-only augmentation

**Decision: GO as frozen-split validation record and as the designated parent of the proposed TACO fine-tune; NO-GO for 600-image scoring; NO-GO for using historical 501-selected checkpoints as parents.**

Three freeze seeds. Validation mean accuracy 0.9072 ± 0.0012; mean macro-F1 0.9008 ± 0.0030. Seed-42 published checkpoint SHA-256 `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` (`experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras`) is the recorded parent of the proposed EXP-005 preflight.

McNemar EXP-003 vs EXP-004 does not reject the null at Holm-adjusted α = 0.05 on any seed. That is a paired-validation result on the same 492 images that selected the checkpoints. It is not an independent test.

**Blockers:** held-out column; any later parent must remain this freeze checkpoint, not a historical 501-image file.

### EXP-005 — TACO fine-tune (proposed)

**Decision: NEEDS VERIFICATION as official thesis chain; GO as proposed seed-42 frozen-split runs; NO-GO for 600-image scoring; NO-GO for additional TACO training without a new authorization.**

Weighted and unweighted seed-42 runs exist under `experiments/EXP-005-proposed-2026_11_26/`. Validation (492): weighted accuracy 0.9024, macro-F1 0.8964; unweighted accuracy 0.8984, macro-F1 0.8952. Preflight named parent `EXP-004/.../published.keras` SHA `1520ad90…`. Combined training count in that preflight was 5,668 on frozen 492 validation. Comparison and exploratory McNemar exist in `exp005_weighted_vs_unweighted_2026_11_26/`. One seed does not estimate seed variability. Directories are named `proposed`; they are not a freeze of EXP-011 membership.

**Blockers:** official-registry decision (proposed vs current); single seed; comment 131 weighted comparison exists here but not for EXP-001–004; 600-image scoring still separate.

### EXP-006 — rembg inference (proposed)

**Decision: GO as validation-only inference on the proposed EXP-005 weighted seed-42 checkpoint; NO-GO for 600-image rembg scoring.**

`experiments/EXP-006-proposed-2026_11_26/validation_exp005_weighted_seed42/status.json` records completed inference recovered from saved predictions, `integrity: PASS`. Comment 24’s 600-image rembg evaluation remains unauthorized.

**Blockers:** 600-image evaluation authorization; dependence on EXP-005 remaining the accepted parent.

### EXP-007 — RealWaste fine-tune (proposed)

**Decision: NEEDS VERIFICATION as official thesis chain; GO as proposed seed-42 frozen-split run; NO-GO for 600-image scoring.**

Parent: `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras` SHA-256 `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534`. Validation accuracy 0.9045, macro-F1 0.9011. Single seed. Status completed. Exploratory comparison vs EXP-005 exists.

**Blockers:** same official-registry and single-seed items; inherited-pixel vs source-image distinction remains a dataset property, not closed by the held-out audit.

### EXP-008 — Household fine-tune (proposed)

**Decision: NEEDS VERIFICATION as official thesis chain; GO as proposed seed-42 frozen-split run; NO-GO for 600-image scoring; NO-GO as EXP-011 parent until EXP-011 membership is frozen.**

Parent: `experiments/EXP-007-proposed-2026_11_26/weighted/seed_42/best.keras` SHA-256 `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513`. Validation accuracy 0.8923, macro-F1 0.8870. `held_out_600_accessed: false`. `downstream_activated: false`. Single seed.

**Blockers:** official-registry; single seed; must not activate EXP-011 training until membership freeze and a new training authorization.

### EXP-009 — five-view TTA (proposed)

**Decision: GO as validation-only inference on proposed EXP-008 seed 42; NO-GO for 600-image TTA.**

Validation accuracy 0.8841, macro-F1 0.8687. `training_performed: false`. `held_out_600_accessed: false`. Paired McNemar vs EXP-008 is recorded in the experiment registry readiness note (p ≈ 0.33 on 492 validation images). That test is not independent confirmation.

**Blockers:** 600-image evaluation; dependence on EXP-008 remaining accepted.

### EXP-010 — ensemble (proposed)

**Decision: GO as validation-only combination of proposed EXP-005/007/008 (and TTA variant); NO-GO for 600-image ensemble scoring; NO-GO as a training parent.**

`experiments/EXP-010-proposed-2026_11_27/validation_ensemble_seed42/` completed, `held_out_600_accessed: false`. Metric set is validation. An earlier status-check failure exists under `results/retraining_2026/audit/EXP-010_status_check_failure/` and is a historical failed probe, not a replacement result.

**Blockers:** 600-image evaluation; official-registry of the three member checkpoints.

### EXP-011 — combined-source fine-tune

**Decision: NO-GO for freeze; NO-GO for training; NO-GO for using the contaminated interrupted run; NEEDS VERIFICATION of the 16,538 proposed membership before any freeze authorization.**

Proposed unfrozen membership `results/retraining_2026/audit/exp011_corrected_integrity_2026_11_27/proposed_membership.json`: `frozen: false`, `training_authorized: false`, `held_out_600_authorized: false`, proposed train 16,538 (TrashNet 2,016, TACO 3,652, Household 5,657, Garbage v2 5,213), val 492. Class weights follow `N / (6 * n_c)`. Forty distinct exclusions from a contaminated 16,578-file attempt are recorded. The interrupted contaminated run is **INVALID** (`experiments/EXP-011-proposed-2026_11_27/weighted/CONTAMINATED_RUNS.md` and `exp011_contaminated_interrupted_2026_11_27`).

The held-out qualified close-out does **not** add or remove training files. It also does **not** freeze 16,538.

**Blockers (still open):**

1. Membership not frozen.
2. Training not authorized.
3. Contaminated run must remain unused.
4. Parent must be an accepted EXP-008 checkpoint (currently the proposed seed-42 file), not a contaminated EXP-011 weight.
5. Class-weight JSON must be regenerated from the frozen membership at freeze time, not copied from a contaminated run.
6. Three-seed protocol vs single-seed proposed chain is unresolved for EXP-005–011.
7. 600-image scoring remains a later, separate grant.

### EXP-012 — historical LR/batch study

**Decision: NO-GO as a parent of EXP-001–011; NEEDS VERIFICATION only if the thesis still reports the historical 505-image cells.**

No `experiments/EXP-012` tree exists in the current package as a freeze-split rerun. The study used a 505-image validation construction that the frozen 492-image split superseded. It must not select checkpoints for EXP-001–011 and must not be described as a parent.

**Blockers:** committee wording if historical 505-image numbers remain in the thesis; they are not current frozen-split results.

## Cross-cutting blockers (all experiments)

| Item | Status | Decision |
|---|---|---|
| Frozen 492-image split | In force for EXP-001–004 and for proposed EXP-005–010 validation | GO as the only current validation split |
| Historical 501-image / 78-image sets | Rejected for current reporting | NO-GO |
| Held-out 600 integrity audit | Qualified-closed 27 November 2026 | GO as qualified close-out |
| Absolute photograph-level independence of the 600 | Not established | NO-GO to claim |
| 600-image classifier scoring | Not authorized | NO-GO |
| Table 19 Word file | Unchanged; proposed EXP-001–004 cells exist beside it | NO-GO to edit in this step |
| EXP-011 membership freeze | Unfrozen 16,538 proposal | NO-GO until explicit freeze authorization after preflight |
| Contaminated EXP-011 | Invalid | NO-GO to resume or publish |
| Dataset membership / remediation maps | Unchanged by held-out close-out | NO-GO to modify from this audit |
| Operation determinism | Off in EXP-001–004 records | Disclose; not a freeze blocker |
| Comment 10 external class maps | Outside EXP-001–004; corrected maps used in later proposed preflights | NEEDS VERIFICATION at EXP-011 freeze |
| Reproducibility (Git dirty worktree on freeze runs) | Recorded | Disclose |

## Dependencies

```
EXP-001 (scratch CNN) ── validation only ── no child in the fine-tune chain
EXP-002 (MobileNetV2) ── validation only ── no child in the fine-tune chain
EXP-003 (EfficientNetB0, no aug) ── McNemar vs EXP-004; not the TACO parent
EXP-004 freeze seed 42 published.keras (1520ad90…)
    └── EXP-005-proposed weighted seed 42 (0e12dcaa…)
            ├── EXP-006-proposed rembg (validation inference)
            └── EXP-007-proposed weighted seed 42 (e2bdff0b…)
                    └── EXP-008-proposed weighted seed 42
                            ├── EXP-009-proposed TTA (validation inference)
                            ├── EXP-010-proposed ensemble (validation combination with EXP-005/007)
                            └── EXP-011  [BLOCKED: membership unfrozen; contaminated run invalid]
EXP-012 historical 505 ── not a parent
Held-out 600 ── qualified integrity close-out; scoring blocked
```

## Next scientifically valid action

**Read-only EXP-011 freeze preflight** of the existing 16,538-image proposal: verify membership hashes, the 40 exclusions, class-count and `N/(6 n_c)` weights, frozen 492-image validation SHA, parent EXP-008 proposed seed-42 SHA `e2bdff0b…`, absence of the 600 held-out files, and isolation from the contaminated run. Produce a freeze-readiness record. **Do not freeze. Do not train. Do not score the 600.**

Rationale: EXP-001–004 are complete on the frozen split. The proposed EXP-005→007→008 seed-42 chain already used that split and the freeze EXP-004 parent. The held-out audit no longer generates a membership change. The remaining training-chain gate is EXP-011 membership freeze. Freeze itself still requires a later, explicit author grant.

Actions that are **not** next: scoring the 600; editing Table 19; rerunning detectors; reopening held-out files; resuming the contaminated EXP-011; training a new EXP-005; claiming independence of the 600.

## Protocol decision (this record)

- **Current state.** Held-out integrity audit qualified-closed. EXP-001–004 frozen-split validation complete. EXP-005–010 exist as proposed seed-42 (or validation-inference) artifacts. EXP-011 membership unfrozen. Contaminated EXP-011 invalid. 600-image scoring unauthorized.
- **Relevant requirements.** Protocol sequential chain; freeze-before-train for EXP-011; no 600 in training or selection; disclose residual held-out uncertainty; do not overwrite historical results.
- **Risk assessment.** Highest remaining training risk is an EXP-011 run on unfrozen or contaminated membership. Highest remaining reporting risk is treating 492-image validation as independent test, or treating qualified held-out close-out as a 600-image score.
- **Evidence.** This file; qualified close-out JSON/MD; proposed membership JSON (`frozen: false`); EXP-004 freeze parent SHA; proposed run `status.json` / `evaluation.json` files cited above.
- **Decision.** Held-out close-out **GO**. EXP-011 freeze **NO-GO**. Training **NO-GO**. 600-image scoring **NO-GO**. Table 19 edit **NO-GO**. Next action (EXP-011 freeze preflight, read-only) **NEEDS VERIFICATION** and **awaits author approval**.
- **Retraining impact.** None from the held-out close-out. A future clean EXP-011, if authorized after freeze, is a new run and must not resume contaminated weights.
- **Next action.** Stop. Await author approval before implementing the freeze preflight or any other experiment-related action.
