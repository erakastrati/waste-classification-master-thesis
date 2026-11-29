# F6–F9 EXP-011 pre-freeze report (27 November 2026)

**Mode.** Implement F6–F9 only. F10 freeze is **not** authorized. Training is **not** authorized. The 600-image set was not opened. Table 19 was not edited. The 16,578 CSV was not overwritten.

---

## Protocol decision

- **Current state.** Official EXP-005/007/008 chain accepted with disclosures. Versioned 16,538 CSV exists. Live EXP-011 protocol names 16,538 / Garbage 5,213 / steps 517 / parent `93d33179…`. Safeguards reject 16,578, `655af589…`, wrong parents, held-out access, and training before freeze+grant. Preflight status `PASS_PREFLIGHT_NOT_FROZEN`. `MANIFEST_FROZEN = False`.
- **Relevant requirements.** Protocol §§2–6; Comments 10, 13, 14, 29; F6–F9 of the 27 November execution plan.
- **Risk assessment.** Calling this a freeze would skip F10. `train.run()` was executed only as a non-training abort test and stopped on freeze/authorization guards before any `model.fit`.
- **Evidence.** This directory `preflight.json`; manifest dir `results/retraining_2026/manifests/exp011_proposed_16538_2026_11_27/`; `src/exp011_proposed_2026_11_27/{protocol,safeguards,train,preflight}.py`.
- **Decision.** F6–F9 **GO**. F10 freeze **NO-GO**. Training **NO-GO**. 600 scoring **NO-GO**.
- **Next action.** Stop. Await explicit F10 freeze authorization.
- **Retraining impact.** None now. A clean EXP-011 run is still required after freeze and a training grant.

---

## Official acceptance of EXP-005/007/008

**ACCEPTED_WITH_DISCLOSURES.** Criteria were verified against live bytes before registry update. Historical 501-image records were not overwritten. Reconstructed EXP-005 metadata remains labeled reconstructed.

Record: `results/retraining_2026/audit/official_acceptance_exp005_007_008_2026_11_27/acceptance.md`.

---

## F6 — Versioned 16,538 manifest

| Item | Value |
|---|---|
| Path | `results/retraining_2026/manifests/exp011_proposed_16538_2026_11_27/training_manifest.csv` |
| SHA-256 | `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437` |
| Frozen | **false** |
| 16,578 CSV | preserved, SHA-256 `d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce` |

Source counts: TrashNet 2,016; TACO 3,652; Household 5,657; Garbage v2 **5,213**.

Class counts: cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038.

40 exclusions applied and absent from the CSV. Missing files: 0. Biological paths: 0.

## Exact class weights (`N / (6 × n_c)` from the 16,538 CSV)

| Class | n_c | Weight |
|---|---:|---:|
| cardboard | 2,061 | 1.3373766779880316 |
| glass | 2,615 | 1.0540471637985978 |
| metal | 2,219 | 1.242151119122728 |
| paper | 2,416 | 1.1408664459161149 |
| plastic | 6,189 | 0.4453600473959175 |
| trash | 1,038 | 2.655427103403982 |

`class_weights.json` SHA-256 `49e8c3922afd7beebc92074aec6c93341edef6d58c72ceecf8e23ff3ae0485e8`. Validation remains unweighted.

## F7 — Protocol changes

`src/exp011_proposed_2026_11_27/protocol.py` now points at the 16,538 CSV.

| Constant | Previous (invalid) | Current |
|---|---|---|
| TRAIN_N | 16,578 | **16,538** |
| Garbage v2 | 5,253 | **5,213** |
| glass / metal / paper | 2,646 / 2,223 / 2,421 | **2,615 / 2,219 / 2,416** |
| TRAIN_STEPS | 519 | **517** |
| VAL_N | 492 | 492 (unchanged) |
| MANIFEST_SHA256 | `d855879f…` | `bfad441b…` |
| PARENT_SHA256 | `93d33179…` | `93d33179…` (unchanged) |
| MANIFEST_FROZEN | n/a (revoked 16,578 freeze) | **False** |
| EXECUTION_AUTHORIZED | False | **False** |
| HELD_OUT_600_AUTHORIZED | False | **False** |
| Mapping | material policy | material policy (unchanged) |

LR 1e-5, batch 32, Adam, max 15, patience 5, BN frozen, seed 42, no over/undersampling: unchanged.

## F8 — Safeguard tests

`src/exp011_proposed_2026_11_27/test_safeguards.py`: 10 tests, all passed.

`train.run()` abort test: RuntimeError listing not frozen / not authorized; no `model.fit`.

Rejected by construction: 16,578 membership and hash `d855879f…`; checkpoint `655af589…`; EXP-007 parent `e2bdff0b…`; wrong manifest hash; held-out 600 flag; training before freeze.

Existing corrected-integrity verifier tests: 11 passed (16,578 still rejected).

## F9 — Preflight

`preflight.json` status **PASS_PREFLIGHT_NOT_FROZEN**. Verifier **PASS**. Unresolved strong Garbage train candidates: 0. Candidate-based uniqueness is still disclosed (not claimed exhaustive).

Comments 10, 13, 14, 29: mapping closed; trainer source contains `run_config.json`, `class_weight.json`, `history.json`, `selection.json`, six-class probabilities via `val_predictions.csv`, EarlyStopping on `val_accuracy`.

## F1–F10 checklist

| ID | Item | Status |
|---|---|---|
| F1 | Mapping decision recorded | Met (prior) |
| F2 | Comment 10 appendix | Met (prior) |
| F3 | Comment 14 resolution | Met (prior) |
| F4 | 35-comment audit reused | Met |
| F5 | Held-out close-out preserved | Met; flags False |
| F6 | Versioned 16,538 CSV | **Met** |
| F7 | Protocol retarget | **Met** |
| F8 | Contamination safeguards | **Met** |
| F9 | Freeze preflight | **Met** (`PASS_PREFLIGHT_NOT_FROZEN`) |
| F10 | Explicit freeze grant | **Not done** — awaiting authorization |

## Remaining blockers

1. **F10** explicit freeze authorization (`frozen: true` is still false).
2. Separate **training** grant after freeze.
3. 600-image scoring remains unauthorized.
4. Word Table 19 remains unedited.

Stop. Do not freeze or train until F10 is granted.
