# Comment 10 mapping decision (27 November 2026)

**Current state.** The author approved retaining the trained mapping `comment10_category_policy_2026_11_26`, including 18 TACO quality exclusions and Household label-conflict plus exact-duplicate exclusions. The stricter `comment10_corrected` map is not the final experimental design. EXP-005/007/008 are not authorized for mapping retraining. EXP-011 membership remains proposed and unfrozen at 16,538. The 35-comment committee audit of 27 November 2026 is reused, not repeated. Held-out 600-image integrity close-out remains qualified-closed.

**Relevant requirements.** Committee Comment 10 (seq 10, Word ID 119), four clauses (a)–(d). Protocol §§2–6. Freeze-before-train for EXP-011. No scoring of the 600. No Table 19 edit. No fabrication of missing EXP-005 run files.

**Risk assessment.** Adopting `comment10_corrected` after EXP-005/008 trained on TACO 3,652 / Household 5,657 would invalidate that chain. That risk is closed by this decision. Remaining training risk is freezing or launching EXP-011 while live `src/exp011_proposed_2026_11_27/protocol.py` still encodes the contaminated 16,578-image list.

**Evidence.** This directory; `src/data/build_comment10_category_candidates.py`; TACO included 3,652 and quality-excluded 18; EXP-008 frozen list SHA-256 `4c45ad1a434eca0e4d7f68d8b2a0e22fd2ced29dd9d63c5e0787a68176c2826a`; proposed EXP-011 membership JSON SHA-256 `7d4c08f4deaa7590dc4d1a97c429f398859477ae8990ba5d17daa8dba6cee007`; committee extraction `committee_comments_extracted.json`; original Word file `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx`.

**Decision.** Mapping for experimental design **GO**. `comment10_corrected` as final design **NO-GO**. Retrain EXP-005/007/008 for mapping **NO-GO**. Official acceptance of those proposed runs **NEEDS VERIFICATION** (separate grant). EXP-011 freeze **NO-GO**. EXP-011 training **NO-GO**. 600 scoring **NO-GO**. Table 19 **NO-GO**. Checkpoint promotion **NO-GO**.

**Next action.** Stop. Await an explicit grant to (1) write the versioned 16,538 CSV and retarget the live EXP-011 protocol off 16,578, and/or (2) officially accept the proposed EXP-005/007/008 chain. Do not freeze or train in this step.

**Retraining impact.** None from this record. EXP-001–004 freeze runs stay. Proposed EXP-005/007/008 checkpoints stay. EXP-011 still requires a future clean run after freeze. Contaminated 16,578 interrupted checkpoint `655af589…` remains INVALID.

---

## Author authorization recorded

| Item | Decision |
|---|---|
| Retain trained mapping `comment10_category_policy_2026_11_26` | Yes |
| Include 18 TACO quality exclusions (3,670 → 3,652) | Yes |
| Include Household label conflicts (17) and exact-duplicate redundancies (326) → 5,657 | Yes |
| Adopt `comment10_corrected` as the experimental design | No; preserve as historical evidence |
| Retrain EXP-005, EXP-007, or EXP-008 for class mapping | Not authorized |
| Freeze EXP-011, train EXP-011, score the 600, edit Table 19, promote checkpoints | Not authorized |

## Scientific justification

External datasets are mapped by **material** onto the six TrashNet names. That is the map already used by the completed proposed EXP-005/007/008 runs.

Comment 10 does not require the residual-TrashNet rule (film, wrappers, and cups forced into `trash`). The four clauses require appendix tables, exact post-filter counts, a biological justify-or-remove choice, and an EXP-008 composition statement. All four are met by the trained map plus the documentation in this folder.

Biological waste is **removed**, which is the allowed second branch of clause (c). Garbage v2 `biological` (699) is absent from the 16,538 proposal.

## Semantic limitation (mandatory thesis disclosure)

TrashNet `trash` is a **residual** class: objects the TrashNet annotators did not place in cardboard, glass, metal, paper, or plastic. TACO, Household, RealWaste, and Garbage v2 are mapped by **material**. A plastic wrapper can therefore be `trash` in TrashNet and `plastic` in TACO. This taxonomy mismatch is disclosed. It is not treated as a Comment 10 violation. `comment10_corrected` would move toward the residual rule; it is not adopted.

## Exact trained membership

| Source | Trained n | Notes |
|---|---:|---|
| TrashNet train | 2,016 | Frozen split; val 492 held for selection/reporting |
| TACO | 3,652 | Policy 3,670 minus 18 quality |
| Household | 5,657 | Policy 6,000 minus 17 conflicts minus 326 exact copies |
| RealWaste (EXP-007 only) | 3,587 | Textile Trash 318 excluded |
| Garbage v2 (EXP-011 proposed) | 5,213 | 5,253 contaminated-list remainder minus 40 |

| Experiment | Training n | Validation n |
|---|---:|---:|
| EXP-005 | 5,668 | 492 |
| EXP-007 | 5,603 | 492 |
| EXP-008 | 11,325 | 492 |
| EXP-011 proposed, unfrozen | **16,538** | 492 |

EXP-011 class counts: cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038.

Class weights `N / (6 * n_c)` on 16,538:

| Class | Count | Weight |
|---|---:|---:|
| cardboard | 2,061 | 1.3373766779880316 |
| glass | 2,615 | 1.0540471637985978 |
| metal | 2,219 | 1.242151119122728 |
| paper | 2,416 | 1.1408664459161149 |
| plastic | 6,189 | 0.4453600473959175 |
| trash | 1,038 | 2.655427103403982 |

## Historical map preserved, not used

`src/data/prepare_comment10.py`, `data/comment10_corrected/`, and `results/retraining_2026/audit/comment10_implementation/` remain on disk (TACO 2,827; Household 4,750; Garbage 5,238; 501-image val hash `b4b344db…`). The 21 November draft `comment10_class_mapping_audit.md` is not overwritten; it is not the approved experimental map.

## What this record does not do

It does not freeze 16,538, write the versioned training CSV, retarget live EXP-011 protocol constants, train, score the 600, reopen held-out gates, edit Table 19, or write fabricated `run_config.json` into `experiments/EXP-005-proposed-2026_11_26/`.
