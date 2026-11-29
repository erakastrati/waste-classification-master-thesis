# Official acceptance of EXP-005/007/008 (492-split proposed chain)

**Date.** 27 November 2026  
**Status.** **ACCEPTED_WITH_DISCLOSURES**

The author granted official acceptance conditional on the documented criteria. Live checkpoint bytes were re-hashed before this record. No criterion failed. Historical 501-image directories were not overwritten. Reconstructed EXP-005 metadata was not copied into the run directory.

## Protocol decision

- **Current state.** EXP-005-proposed, EXP-007-proposed, and EXP-008-proposed seed-42 runs on the freeze split are the official thesis chain for those experiment IDs. Historical `experiments/EXP-005/`, `EXP-007/`, `EXP-008/` (501-image) remain historical evidence only.
- **Relevant requirements.** Protocol checkpoint lineage; Comments 9(b), 13, 14; reconstructed-metadata labeling.
- **Risk assessment.** Mixing 492-split official results with 501-image historical files in the thesis would misreport the split. That is prevented by this record naming proposed directories as official and leaving historical trees in place.
- **Evidence.** Live SHA-256 matches below; `exp005_reconstructed_run_envelope.json` labeled RECONSTRUCTED.
- **Decision.** Official acceptance **GO** with the disclosures listed. Directory rename/promotion **NO-GO**. EXP-011 freeze **NO-GO** (F10 not granted).
- **Next action.** Await F10 freeze authorization for EXP-011.
- **Retraining impact.** None.

## Lineage (verified live bytes)

| Role | Path | SHA-256 |
|---|---|---|
| EXP-004 freeze parent | `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras` | `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` |
| EXP-005 official weighted | `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras` | `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534` |
| EXP-005 unweighted ablation | `…/unweighted/seed_42/best.keras` | `53805cd79c3f2622e02d508214ef332374504fdd8e43b844fd728afacaff6836` |
| EXP-007 official | `experiments/EXP-007-proposed-2026_11_26/weighted/seed_42/best.keras` | `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513` |
| EXP-008 official / EXP-011 parent | `experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/best.keras` | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` |

EXP-007 `e2bdff0b…` is **not** the EXP-011 parent.

## Mandatory disclosures (preserved)

1. Single training seed 42.
2. EXP-005 selected epoch **1** (reconstructed from `history.json`; original `selection.json` absent).
3. EXP-008 selected epoch **1**.
4. The same 492 validation images are used for checkpoint selection and reported accuracy (`independent_test_set: false`).
5. EXP-005 `run_config.json`, `status.json`, `selection.json`, and `environment.json` were never original run files. Use `results/retraining_2026/audit/comment10_mapping_decision_2026_11_27/exp005_reconstructed_run_envelope.json`, labeled **RECONSTRUCTED**. Do not treat that envelope as contemporaneous `run_config.json`.
6. Comment 14 comparison exists (weighted vs unweighted EXP-005). McNemar p = 0.6875 is exploratory.

Machine copy: `../experiment_registry/official_thesis_chain_492_2026_11_27.json`.
