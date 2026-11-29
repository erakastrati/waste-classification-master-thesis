# Mapping decision, Comment 14, and EXP-011 plan (27 November 2026)

**Mode.** Documentation and reconstruction only. No training, freeze, promotion, 600 scoring, gate reopen, or Table 19 edit. The 35-comment audit was not repeated. Held-out detector files were not overwritten.

Recorded at `decision.json`. Appendix: `appendix_comment10_tables.md`.

---

## Protocol decision (this step)

- **Current state.** Author retained the trained material mapping, including 18 TACO quality exclusions and Household conflict/exact-duplicate exclusions. `comment10_corrected` is historical evidence only. EXP-001–004 freeze runs and proposed EXP-005/007/008 checkpoints are preserved. EXP-011 remains unfrozen at 16,538. Live EXP-011 protocol still names 16,578. Missing EXP-005 run-envelope files were reconstructed in this audit folder and labeled reconstructed.
- **Relevant requirements.** Comment 10 (119) clauses (a)–(d); Comment 14 (131); protocol freeze-before-train; no 600; no fabricated historical records.
- **Risk assessment.** Mapping-driven retraining of EXP-005/007/008 is closed. Remaining freeze risk is the missing 16,538 CSV and the live 16,578 protocol constants.
- **Evidence.** This directory; membership JSON SHA-256 `7d4c08f4deaa7590dc4d1a97c429f398859477ae8990ba5d17daa8dba6cee007`; EXP-008 list SHA-256 `4c45ad1a434eca0e4d7f68d8b2a0e22fd2ced29dd9d63c5e0787a68176c2826a`; EXP-008 parent of EXP-011 `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4`.
- **Decision.** Mapping **GO**. Retrain 005/007/008 for mapping **NO-GO**. Official acceptance of 005/007/008 **NEEDS VERIFICATION**. EXP-011 freeze **NO-GO**. Training **NO-GO**. 600 scoring **NO-GO**.
- **Retraining impact.** None now. EXP-011 still needs a future clean run after freeze.
- **Next action.** Stop. Await approval to write the 16,538 CSV and retarget the live protocol, and/or to grant official acceptance of the proposed chain.

---

## 1. Approved mapping

Material rule from `comment10_category_policy_2026_11_26`:

- TACO 3,670 → **3,652** after 18 quality exclusions.
- Household 6,000 → 5,983 after 17 label conflicts → **5,657** after 326 exact redundancies.
- Garbage v2 identity for six folders; **exclude** biological, battery, clothes, shoes; then copy filters; EXP-011 remainder **5,213**.
- RealWaste identity for six folders; exclude Textile Trash; EXP-007 uses **3,587**.

`comment10_corrected` (TACO 2,827 / Household 4,750 / Garbage 5,238 / val 501) stays on disk and is not the experimental design.

**Semantic limitation.** TrashNet `trash` is residual; external maps are material. Film/wrappers/cups can disagree across sources. Disclosed; not treated as a Comment 10 violation.

**Biological.** Removal branch of clause (c). 0 `/biological/` paths in 16,538. Impact: trash is not inflated with 699 organic Garbage images.

**EXP-008.** TrashNet 2,016 (17.80%) + TACO 3,652 (32.25%) + Household 5,657 (49.95%) = 11,325. No over/undersampling. Weights on training loss only. TrashNet val 492 excluded; overlap 0.

Full tables: `appendix_comment10_tables.md`. Thesis wording: `thesis_comment10_clauses.md`. Register: `decision.md`.

---

## 2. Preserved experiments and EXP-005 reconstruction

EXP-001–004 freeze records untouched. Proposed checkpoints untouched:

- EXP-005 weighted `0e12dcaa…` (reconstructed selected epoch **1**, val acc 0.9024390243902439)
- EXP-005 unweighted `53805cd7…` (reconstructed selected epoch **1**, val acc 0.8983739837398373)
- EXP-007 `e2bdff0b…` (selected epoch 2; parent of EXP-008, not of EXP-011)
- EXP-008 `93d33179…` (selected epoch 1; **EXP-011 parent**)
- Contaminated EXP-011 `655af589…` INVALID

EXP-005 original `run_config.json` / `selection.json` / `status.json` / `environment.json` were never present. Reconstruction is `exp005_reconstructed_run_envelope.md` / `.json` in **this folder only**. TensorFlow/Keras versions were not invented.

Official acceptance still needs an explicit grant: `official_acceptance_005_007_008.md`.

---

## 3. Comment 14

Exact requirement: concrete weights per experiment, **and** at least one with/without comparison **or** a per-class discussion.

- EXP-005 weighted vs unweighted **satisfies** the comparison. McNemar p = 0.6875 (exploratory, 492 is also the selection set).
- EXP-011 does **not** require a second unweighted training arm.
- During EXP-011 training, **do** save `N/(6 n_c)` from the frozen 16,538 labels and keep validation unweighted.
- Other during-training mandates: Comments 13 and 29 evidence files; protocol §4; no 600; parent `93d33179…`. Optional: extra unweighted arm, three seeds.

Details: `comment14_resolution.md`.

---

## 4. EXP-011 plan (not executed)

Membership **16,538**. Exclusions **40** (`exclusions_40.csv`). Weights as in `decision.md`. Parent **`93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4`**. Seed 42, LR 1e-5, batch 32, max 15, patience 5, Adam, BN frozen, selection = first maximum `val_accuracy`. TRAIN_STEPS after freeze: **517**.

Corrections still required, not made:

1. New versioned 16,538 CSV; leave 16,578 CSV SHA `d855879f…` in place.
2. Retarget `src/exp011_proposed_2026_11_27/protocol.py` from 16,578 / Garbage 5,253 / steps 519 to 16,538 / 5,213 / 517.
3. Freeze preflight, then explicit freeze grant, then explicit training grant.

Checklist: `exp011_execution_plan.md`. Freeze **NO-GO** until F6–F10 complete.

---

## 5. Invariants this step did not touch

- `HELD_OUT_600_AUTHORIZED = False`, `EXECUTE_HELD_OUT_GLOB = False`
- Held-out `report.json` / `candidates.csv` / `adjudication.csv` not overwritten
- `proposed_membership.json` `frozen: false`
- Word Table 19 not edited
- `results/duplicate_check` and `results/final_dataset_audit` not overwritten
- `comment10_class_mapping_audit.md` historical OPEN file not overwritten
- 35-comment audit directory not overwritten

---

## 6. Minimum remaining actions before EXP-011 freeze

1. Author grant to **write** the versioned 16,538 CSV (new directory; do not overwrite 16,578).
2. Author grant to **retarget** live EXP-011 protocol constants off 16,578.
3. Freeze preflight on that CSV (overlap 0, hashes, parent bytes, no 600, no biological).
4. Explicit **freeze** grant (`frozen: true` only after that).
5. Separate explicit **training** grant.

Optional parallel grant: official acceptance of proposed EXP-005/007/008 (does not by itself freeze EXP-011).

Stop. Await approval.
