# Committee requirements and experiment readiness audit

**Date:** 27 November 2026  
**Recorded at:** 2026-11-27T19:40:41.989029+00:00  
**Mode:** read-only verification. No training, freeze, scoring, Table 19 edit, gate reopening, detector rerun, adjudication change, or promotion of proposed checkpoints.

Original committee text was extracted from `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx` (35 comments, author `Reviewer`, 25 October 2026). Machine copy: `committee_comments_extracted.json`. Checkpoint and membership hashes: `verification.json`.

Held-out 600-image integrity audit remains **qualified-closed**. Live flags: `HELD_OUT_600_AUTHORIZED = False`, `EXECUTE_HELD_OUT_GLOB = False`, `held_out_access_permitted() = False`, Path B `gate_closed: true`. `adjudication.csv` SHA-256 `366e2aadaf15deb62ef697ebdde0b8c64c4193826963a25adf687e743a62fb0b`: 133 `DIFFERENT_PHOTOGRAPHS`, 0 confirmed, **45,851 pending**. Frozen detector files were not overwritten.

No professor email or meeting note is in the repository. The 35 Word comments are the committee text on file. They do not, by themselves, approve the proposed EXP-005/007/008/011 designs.

---

## Protocol decision (this audit)

- **Current state.** EXP-001–004 exist as completed frozen-split (2,016/492) records. EXP-005/007/008 exist as completed *proposed* seed-42 runs on that split with a verified freeze EXP-004 parent. EXP-011 has no valid completed run. Comment 10 mapping is not closed. The 600-image set is not scored.
- **Relevant requirements.** All 35 Word comments; protocol §§2–6; freeze-before-train for EXP-011; no 600 in training or selection.
- **Risk assessment.** Highest remaining *training* risk is freezing or training EXP-011 before the Comment 10 mapping fork is decided, or resuming the contaminated 16,578-image run. Highest remaining *reporting* risk is treating 492-image validation as an independent test, or treating qualified held-out close-out as a 600-image score.
- **Evidence.** This directory; original Word comments; live checkpoint bytes; frozen 492 manifests; proposed membership JSON SHA-256 `7d4c08f4deaa7590dc4d1a97c429f398859477ae8990ba5d17daa8dba6cee007`.
- **Decision.** This audit **GO**. EXP-011 freeze **NO-GO**. Training **NO-GO**. 600-image scoring **NO-GO**. Official promotion of proposed checkpoints **NO-GO**. Comment 10 **NO-GO** (not closed). Next action **NEEDS VERIFICATION** and awaits author approval.
- **Retraining impact.** None from this audit. EXP-011 still requires a future clean run. EXP-005/007/008 require retraining only if the stricter `comment10_corrected` maps are adopted.
- **Next action.** Stop. Await an explicit Comment 10 mapping decision before any freeze or training.

---

## 1. SHA-256 ambiguity (`e2bdff0b`)

The abbreviated identifier `e2bdff0b` is **the EXP-007 checkpoint**, which is the **parent of EXP-008**. It is **not** the EXP-008 checkpoint and must not be used as the EXP-011 parent.

| Role | Path | Full SHA-256 | Byte match to selection/run_config |
|---|---|---|---|
| EXP-004 freeze seed 42 parent of proposed EXP-005 | `experiments/EXP-004/runs/seed_42_freeze_2026_11_21/published.keras` | `1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926` | yes |
| Historical 501-image EXP-004 (not a current parent) | `experiments/EXP-004/runs/seed_42/published.keras` | `112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2` | different file |
| EXP-005-proposed weighted | `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras` | `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534` | parent of EXP-007 and EXP-006 |
| EXP-005-proposed unweighted | `…/unweighted/seed_42/best.keras` | `53805cd79c3f2622e02d508214ef332374504fdd8e43b844fd728afacaff6836` | ablation only |
| EXP-007-proposed weighted | `experiments/EXP-007-proposed-2026_11_26/weighted/seed_42/best.keras` | `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513` | parent of EXP-008 |
| EXP-008-proposed weighted | `experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/best.keras` | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` | **intended EXP-011 parent**; also EXP-009 checkpoint |
| EXP-011 contaminated interrupted (INVALID) | `…/seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27/best.keras` | `655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c` | must not be a parent |

Live bytes matched the recorded `selection.json` / `run_config.json` hashes for every row above.

---

## 2. Why EXP-005, EXP-007 and EXP-008 remain “proposed”

They remain proposed because they were **never officially accepted as the current thesis chain**, not because the runs failed.

Verified reasons:

1. They live under `experiments/EXP-00X-proposed-2026_11_26/`. Historical 501-image runs still occupy `experiments/EXP-005/` (parent SHA `112501f2…`, rejected 501-image val hash `b4b344db…`).
2. `registry.json` `experiments` array still describes the 501-image layer. The frozen-split key covers EXP-001–004 only.
3. `downstream_activated` is false on EXP-007 and EXP-008 status files. EXP-011 was not authorized as a continuation after the contaminated run was revoked.
4. There is no author grant that promotes these checkpoints from proposed to official.
5. Each is a **single seed (42)**. Word comment 118/183 required three seeds for EXP-001–003; they do not explicitly require three seeds for sequential fine-tunes, but a one-seed chain cannot estimate seed variability.
6. EXP-005-proposed is missing `run_config.json`, `status.json`, and `selection.json` (both arms). History, evaluation, predictions, class weights, and `best.keras` exist. That is completed *training evidence* with an incomplete *run envelope*.
7. Two Comment 10 maps exist (section 7). The proposed runs used TACO 3,652 / Household 5,657, not `comment10_corrected` TACO 2,827 / Household 4,750.

**Can they be officially accepted without retraining?**  
**NEEDS VERIFICATION / author decision.** Internally, the lineage from freeze EXP-004 → proposed EXP-005 weighted → EXP-007 → EXP-008 is byte-consistent on the frozen 492-image validation split. Retraining is **not** required solely because the directories are named proposed. Retraining **is** required if the stricter `comment10_corrected` maps are adopted. Official acceptance still requires an explicit author grant and must not overwrite historical 501-image artifacts.

---

## 3. Complete committee-comment coverage

Numbering: **Seq** is 1–35 as used in `evidence_coverage_checklist.md` (“Comment 9”). **Word ID** is the `w:id` in the reviewed thesis. Exact requirement is the Reviewer text.

When: **T** thesis documentation; **B** before any further training; **D** during training (must be in the trainer); **E** during evaluation (including 600-image scoring). Retrain risk is the cost of overlooking the item *now*.

| Seq | Word ID | Exact requirement (Reviewer) | Experiments | Status | Evidence | Remaining | When | Retrain if overlooked? | Decision |
|---:|---:|---|---|---|---|---|---|---|---|
| 1 | 1 | `'NEVORE' duhet te jete 'NERVORE'.` | Thesis text | Open in Word | Reviewed docx | Spelling | T | No | **GO** as non-blocking |
| 2 | 3 | `Edhe ketu duhet te shkruhet 'NERVORE'.` | Thesis text | Open in Word | Reviewed docx | Spelling | T | No | **GO** as non-blocking |
| 3 | 12 | F1 is the harmonic mean, not the arithmetic mean; match Ch. 2.6 | Metrics text | Formula in code is standard F1; thesis sentence not re-read here | `src/corrected_baselines/metrics.py` | Thesis wording | T | No | **NEEDS VERIFICATION** (thesis sentence) |
| 4 | 16 | English terms in parentheses after Albanian | Thesis text | Not a training item | — | Wording | T | No | **GO** as non-blocking |
| 5 | 54 | Remove augmentation/TTA parameters from the Introduction; keep in Ch. 4 | Thesis text | Not a training item | — | Wording | T | No | **GO** as non-blocking |
| 6 | 91 | ≥8–10 waste-classification papers 2019–2026; comparative table; research gap | Literature | Not verified in this audit | — | Literature table | T | No | **NEEDS VERIFICATION** |
| 7 | 92 | Cite the class-weighting / oversampling sentence | Literature / EXP-005 | Weighted arm exists; citation is textual | EXP-005-proposed class_weight.json | Citation | T | No | **NEEDS VERIFICATION** |
| 8 | 94 | TTA paragraph needs a reference (also Ch. 6.10) | EXP-009 | Five-view TTA implemented; literature citation not verified | EXP-009 config | Citation or author-choice wording | T | No | **NEEDS VERIFICATION** |
| 9 | 118 | (a) State whether 80/20 was stratified, especially trash n=137. (b) Same val used for EarlyStopping/ModelCheckpoint and reported accuracy is optimistic; disclose or use 70/15/15. (c) Run EXP-001–003 with ≥3 seeds; report mean ± SD | EXP-001–004 | (a) Freeze split is class-stratified parent minus 9 copied frames. (b) Shared 492 val still selects checkpoints. (c) Three freeze seeds exist; mean ± sample SD in proposed Table 19 | freeze manifests; `exp001_004_frozen_split_results_2026_11_25/` | Thesis limitation wording; 70/15/15 was not used | T (split already frozen) | High if a new split were created after later training | **GO** for completed 001–004 runs; **NEEDS VERIFICATION** for thesis wording |
| 10 | 119 | Appendix maps for every source class (TACO 60, Garbage 10); exact post-filter counts (not “~12,259”); justify or remove Garbage `biological`→trash; document EXP-008 mix, balancing, and whether TrashNet val was excluded from training | EXP-005, 007, 008, 011 | Draft maps exist. Two incompatible “corrected” maps exist (section 7). Biological folder is absent from the 16,538 proposal (0 `/biological/` paths). EXP-008 composition is recorded (TrashNet 2016 + TACO 3652 + Household 5657; no sampler; TrashNet val excluded). Thesis appendix not updated | `comment10_class_mapping_audit.md` (OPEN); `comment10_implementation/`; candidate_datasets; EXP-008 summary | Author mapping choice; appendix tables | **B** before EXP-011 freeze | **High** if maps change after freeze/train | **NO-GO** (not closed) |
| 11 | 120 | For the final test set: how many photos are the author’s vs internet, per class, with sources; relation of v1 (78) to v2 (600) | 600-image set; Table 4 | Author now declares all 600 were personally captured. v1/v2 relation and internet split remain a thesis description. 600 not scored | `author_residual_uncertainty_acceptance_2026_11_27.md` | v1/v2 text; per-class provenance table | T / E | No for training | **NEEDS VERIFICATION** (thesis table) |
| 12 | 122 | Duplicates must be checked *across* subsets, especially final test vs training/fine-tuning; describe the method | All; held-out 600; EXP-011 | TrashNet freeze removed 8 copied frames + trash130. Garbage val copies 432 exact + confirmed same-source. Train-side 6 SHA + 25 visual. Held-out: 0 exact SHA vs 22,100; 133 reviewed DIFFERENT; 45,851 pending; not exhaustive independence | freeze audits; `exp011_corrected_integrity`; held-out close-out | Disclose pending 45,851 and detector limits; do not auto-clear | B (membership); E (600 already audited) | High if 600 or val copies enter training | **GO** as qualified for held-out; **NEEDS VERIFICATION** for residual pending pairs (accepted in writing) |
| 13 | 130 | Hyperparameter table EXP-001–011: optimizer, loss, epochs/LR per phase, unfrozen layers, BN frozen?, EarlyStopping metric and val set, CNN rescale/epochs/LR/aug | EXP-001–011 | Freeze run `config.json` files exist for 001–004. Proposed 007/008 `run_config.json` exist. Proposed EXP-005 lacks `run_config.json`. EXP-011 has no clean run config to report | freeze configs; proposed run_configs | Copy into thesis table; EXP-005 envelope; EXP-011 after a clean run | T; D for any new run | Medium if a new run uses different undocumented settings | **NEEDS VERIFICATION** |
| 14 | 131 | Concrete class-weight values per experiment; at least one with/without comparison or per-class discussion | EXP-001–011 | 001–004: `class_weight` null. EXP-005: unweighted and weighted seed 42, formula `N/(6 n_c)`. EXP-007/008 weighted, validation unweighted. EXP-011 weights computed for 16,538, not applied (unfrozen) | class_weight.json files; exp005 comparison audit | Thesis table of values; 001–004 have no weighted arm (disclose) | D for EXP-011; T for table | Medium if EXP-011 trains without recorded weights | **GO** for EXP-005 comparison; **NEEDS VERIFICATION** for thesis table |
| 15 | 134 | Identify EXP-012 model; fair LR/batch comparison (same LR or 3×3); epoch-count analysis or EarlyStopping explanation | EXP-012 | Six historical 505-image configs in `results/exp012_comment15/full_runs/`. No 492-image rerun. Not a parent | registry.json EXP-012 block | Disclose 505 vs 492; 3×3 completeness; no val_predictions | T; optional rerun is a separate grant | Only if committee requires a 492 rerun | **NEEDS VERIFICATION** |
| 16 | 140 | Move “table results” paragraph after Table 3 and cite the number | Thesis text | Not a training item | — | Wording | T | No | **GO** as non-blocking |
| 17 | 142 | Name Real Test Dataset v2 before Table 4; grammar; author/internet split per class | 600-image set | Author-capture declaration recorded; table not edited | acceptance record | Thesis Table 4 | T | No | **NEEDS VERIFICATION** |
| 18 | 145 | CNN 56.44% conditions (aug, weights, epochs); Fig. 12 trash recall 0; v1 11.54% vs chance 16.7%; CNN training curves | EXP-001 | Freeze three-seed mean acc. 54.67% ± 0.35 on 492; `class_weight` null; no aug; 10 epochs; per-class metrics and curves exist. Historical 56.44% is the old single-run note. v1 78-image CNN remains excluded from the current record | freeze report; histories | Thesis explanation; v1 investigation if v1 is reported | T; E if v1 is scored | No for 001 freeze | **GO** for freeze evidence; **NEEDS VERIFICATION** for thesis/v1 text |
| 19 | 149 | Unexplained 39.74% v1 vs 78.33% v2 for EXP-003; analyse v1 vs v2; report final model (EXP-011+TTA) on v1; domain shift as an interval | EXP-003, 011, Table 19 | 600 and 78 not scored for current checkpoints. Historical percentages are not current freeze results | notes.md (historical) | 78-image policy; 600 eval later | E / T | No for training | **NEEDS VERIFICATION** |
| 20 | 153 | Cite sources for figures not created by the author | Thesis figures | Not a training item | — | Citations | T | No | **GO** as non-blocking |
| 21 | 174 | Score saved EXP-005 and EXP-007 on v2 without retraining; fill Tables 8 and 19 | EXP-005, 007 | Checkpoints exist. 600 scoring is separately unauthorized. Comment asks for evaluation, not retraining | proposed best.keras files | Separate 600 authorization after the final-model decision | E | No if scored later; do not use 600 to choose | **NO-GO** until evaluation authorization |
| 22 | 176 | McNemar on paired predictions; do not call tiny gaps “improvements” | EXP-003 vs 004; EXP-008 vs 011; TTA | Exact McNemar for EXP-002/003/004 on 492 exists (one Holm-significant pair: EXP-002 vs EXP-003 seed 456). Exploratory McNemar for proposed 005/007/008/009/010 on 492. No 600 McNemar | `exp001_004_mcnemar_2026_11_25/`; proposed paired JSON | 600 paired tests after scoring; do not overclaim 492 tests | E | No | **GO** for 001–004 492 tests; **NO-GO** for 600 tests (not run) |
| 23 | 178 | If TTA was kept because it helped on v2, v2 entered design; rename EXP-009 (it is EXP-008+TTA); v1 +5.13 pp is 4/78 images | EXP-009 | Proposed EXP-009 is five-view TTA of EXP-008 on 492 val, not 600. Naming still a thesis issue | EXP-009 config | Do not select TTA on 600 (comment 508) | E / T | High if 600 is used to keep/drop TTA | **GO** for current 492-only TTA; **NO-GO** for 600-based TTA selection |
| 24 | 180 | EXP-006 and EXP-010 were only on v1 (n=78); inconclusive, not “negative”; score on v2 if models exist | EXP-006, 010 | Proposed rembg and ensemble exist on 492 val. 600 rembg/ensemble not run | EXP-006/010 status | 600 inference after authorization | E | No | **NO-GO** until 600 authorization |
| 25 | 183 | 86.08% EXP-012 vs 89.90% EXP-003 (3.8 pp) exceeds some architecture gaps; explain seed/epochs/code; 3 seeds for CNN, MobileNet, EfficientNet; rank EfficientNet>MobileNet cautiously | EXP-001–004, 012 | Three freeze seeds exist; McNemar EXP-002 vs EXP-003 seed 456 is significant, other architecture pairs are not uniformly so. EXP-012 remains 505-image | freeze report; McNemar | Thesis ranking wording | T | No for 001–004 | **GO** for three-seed evidence; **NEEDS VERIFICATION** for ranking wording |
| 26 | 191 | Error-pair frequencies must match across chapters | Confusion matrices | Freeze matrices exist; thesis consistency not re-read | freeze confusion tables | Thesis consistency | T | No | **NEEDS VERIFICATION** |
| 27 | 193 | `diagonae`→`diagonale`; duplicate Fig. 14 / Fig. 3 | Thesis figures | Not a training item | — | Wording/figures | T | No | **GO** as non-blocking |
| 28 | 272 | Fill RW v2 for EXP-001, 002, 005, 006, 007, 010 and RW v1 for EXP-011; models are saved | Table 19 | 600 column is “Not evaluated” for current checkpoints. Proposed Table 19 001–004 not written into Word | `proposed_table19_exp001_004.md`; registry | Separate 600 (and optional 78) evaluation | E | No | **NO-GO** until evaluation authorization |
| 29 | 458 | Training curves for progressive fine-tuning (at least EXP-008 and EXP-011) and CNN | EXP-001, 008, 011 | CNN freeze curves exist. EXP-008 `history.json` exists (6 epochs, selected epoch 1). EXP-011 has no valid history to publish | histories | Plot EXP-008; EXP-011 after a clean run | T; D for EXP-011 | No if curves are drawn from saved history | **GO** for 001/008 files; **NO-GO** for EXP-011 curves |
| 30 | 473 | Discussion must compare to literature (TrashNet 90–98%, RealWaste, TACO), not only repeat Ch. 5 | Discussion | Not a training item | — | Discussion rewrite | T | No | **NEEDS VERIFICATION** |
| 31 | 479 | Recheck error pairs for consistency | Same as 26 | Same | — | Thesis consistency | T | No | **NEEDS VERIFICATION** |
| 32 | 487 | Add hypothesis table H1–H3 accepted / partial / rejected | Discussion | Requires final 600/v1 numbers | — | After evaluation | T / E | No | **NEEDS VERIFICATION** |
| 33 | 502 | Cite literature for TTA or call it an author choice | EXP-009 | Not verified | — | Citation | T | No | **NEEDS VERIFICATION** |
| 34 | 507 | State the contribution relative to TrashNet/RealWaste literature | Conclusions | Not a training item | — | Wording | T | No | **NEEDS VERIFICATION** |
| 35 | 508 | Claim of an independent dataset separated from development contradicts using v2 for model/TTA selection | 600-image set; EXP-009 | Current freeze and proposed runs record `held_out_600_accessed: false`. Qualified integrity audit did not score classifiers. Historical 600 figures in notes.md are not current | status.json files; held-out close-out | Keep 600 out of selection; evaluate once under a predefined protocol | E | High if 600 is used to pick the model | **GO** for current non-use; **NO-GO** for any 600-based selection |

---

## 4. EXP-001–012 readiness matrix

Distinction used below: **completed training** = artifacts exist; **officially accepted** = author/registry promotion as the current thesis record. None of the proposed fine-tunes are officially accepted.

Frozen split in force: train SHA `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` (2,016), val SHA `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` (492).

| Exp | Completed training? | Officially accepted? | Membership / maps | Leakage | Parent SHA-256 | Seeds | Class weights | Results remain valid? | Blockers | Retrain? | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 001 | Yes, 3 freeze seeds | Yes as frozen-split validation record; Word Table 19 not updated | TrashNet freeze only | Split copied-frames removed | n/a (from scratch) | 42, 123, 456 | null | Yes as 492 val, not test | Thesis wording; 600 column | No | **GO** (492 val) |
| 002 | Yes, 3 freeze seeds | Same | Same | Same | ImageNet + freeze run | 42, 123, 456 | null | Yes as 492 val | Ranking wording; 600 | No | **GO** (492 val) |
| 003 | Yes, 3 freeze seeds | Same | Same | Same | ImageNet + freeze run | 42, 123, 456 | null | Yes as 492 val | Ranking; 600 | No | **GO** (492 val) |
| 004 | Yes, 3 freeze seeds | Same; designated TACO parent | Same | Same | freeze published `1520ad90…` | 42, 123, 456 | null | Yes as 492 val | Do not use historical `112501f2…` | No | **GO** (492 val + parent) |
| 005 | Yes, proposed seed 42 weighted+unweighted | **No** | 5,668 = 2,016+3,652 TACO quality-excluded; manifest `c28dce98…` frozen as a list | No confirmed TACO×val copy in the 26 Nov audit | `1520ad90…` | 42 only | Unweighted null; weighted `N/(6 n_c)` (cardboard 1.5876750700280111 … trash 1.4853249475890986) | Valid as proposed 492 val if maps kept | Official grant; missing run_config; Comment 10 map fork; 600 | Only if maps change | **NEEDS VERIFICATION** |
| 006 | Inference only on 492 | **No** | n/a | n/a | `0e12dcaa…` | 42 | n/a | Valid as 492 rembg if EXP-005 kept | 600 rembg (C24) | Re-infer if EXP-005 retrained | **GO** as 492 inference; **NO-GO** for 600 |
| 007 | Yes, proposed seed 42 | **No** | 5,603 = 2,016+3,587 RealWaste; manifest `275a1861…` frozen as a list | No confirmed RealWaste×val copy | `0e12dcaa…` | 42 | Weighted, val unweighted | Valid as proposed 492 val if parent/maps kept | Official grant; one seed; 600 | If parent/maps change | **NEEDS VERIFICATION** |
| 008 | Yes, proposed seed 42; selected epoch 1 of 6 | **No** | 11,325 = 2,016+3,652+5,657; 326 Household exact redundancies dropped; manifest `4c45ad1a…` frozen as a list | No confirmed Household×val copy; cross-class Household copies remain a documented residual | `e2bdff0b…` (EXP-007) | 42 | cardboard 1.8201542912246866 … trash 2.967767295597484 | Valid as proposed 492 val if maps kept | Official grant; epoch-1 selection; Comment 10; 600 | If parent/maps change | **NEEDS VERIFICATION** |
| 009 | Inference only | **No** | n/a | n/a | `93d33179…` (EXP-008) | 42 | inference unweighted | 492 TTA only | 600 TTA; comment 508 | Re-infer if EXP-008 retrained | **GO** as 492 TTA; **NO-GO** for 600 |
| 010 | Inference only | **No** | Members 005/007/008 equal weight | Nested members | three SHAs above | 42 | n/a | 492 ensemble only | 600 ensemble | Re-infer if members change | **GO** as 492 ensemble; **NO-GO** for 600 |
| 011 | **No valid run** | **No** | Proposed 16,538 unfrozen; contaminated 16,578 INVALID | 40 confirmed exclusions from 16,578; residual perceptual risk documented | Intended `93d33179…` | 42 planned | Computed, not applied | Contaminated metrics invalid | Freeze NO-GO; Comment 10; no 16,538 CSV; live protocol still 16,578 | **Yes — a clean run** | **NO-GO** |
| 012 | Historical 6 configs on 505 | Historical only | 505-image split | Not retargeted | n/a | configs, not 42/123/456 freeze | not the freeze protocol | Not current 492 results | Disclose; optional 492 rerun | Only if committee requires | **NO-GO** as parent |

---

## 5. Verified checkpoint dependency graph

```
EXP-004 freeze seed 42 published.keras
  1520ad909e42024c00dfd6d2ee64c1ec83a40bf88f13f778be4c8924fd959926
        │
        ▼
EXP-005-proposed weighted seed 42 best.keras
  0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534
        │
        ├────────► EXP-006-proposed rembg (492 inference)
        │
        ▼
EXP-007-proposed weighted seed 42 best.keras
  e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513
        │
        ▼
EXP-008-proposed weighted seed 42 best.keras
  93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4
        │
        ├────────► EXP-009-proposed TTA (492)
        ├────────► EXP-010-proposed ensemble with EXP-005 and EXP-007 (492)
        ▼
EXP-011  [NO valid child]
        intended parent = 93d33179… 
        contaminated child 655af589… is INVALID
```

EXP-001, EXP-002, EXP-003, and EXP-012 are not parents of this chain.

---

## 6. EXP-011 read-only freeze preflight

**Decision: NO-GO to freeze.** The 16,538-image proposal is internally arithmetic-consistent and isolated from the contaminated run, but it is not freeze-ready.

| Check | Result | Decision |
|---|---|---|
| Proposed n | 16,538 = 16,578 − 40 unique paths | Verified |
| Source counts | TrashNet 2,016; TACO 3,652; Household 5,657; Garbage v2 5,213 | Verified; all 16,538 files exist |
| Class counts | cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038 | Match JSON |
| Weights `N/(6 n_c)` | cardboard 1.3373766779880316; glass 1.0540471637985978; metal 1.242151119122728; paper 1.1408664459161149; plastic 0.4453600473959175; trash 2.655427103403982 | Match JSON |
| 40 exclusions | 9 val-side same-source leaks still in 16,578 + 6 SHA train-side + 25 author-visual train-side; unique 40 | Match JSON and registers |
| Frozen val | SHA `4b82f0a6…`, n=492 | Match |
| Intended parent | EXP-008 `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` | Match live bytes |
| Held-out membership | 0 path overlap with 600 query paths from existing `queries_meta.json`; 0 `real_test_dataset` markers in proposed rows; photographs not reopened | Pass on path evidence |
| Biological | 0 `/biological/` paths in the 16,538 | Pass as folder absence; Comment 10 justification still required in the thesis |
| Contaminated isolation | 16,578 CSV SHA `d855879f…` preserved; contaminated ckpt `655af589…`; live `src/exp011_proposed_2026_11_27/protocol.py` still encodes 16,578 / Garbage 5,253 / `AUTHORIZATION_REVOKED` | Isolated as INVALID, but **code still names the leaky manifest** |
| Versioned 16,538 training CSV | **Absent.** Membership is JSON counts + a derivable row list | Missing freeze artifact |
| `frozen` / `training_authorized` | both false | Not frozen |
| Comment 10 maps | Proposal uses TACO 3,652 / Household 5,657 / Garbage 5,213, not `comment10_corrected` 2,827 / 4,750 / 5,238 | Unresolved fork |
| Exhaustive uniqueness | Explicitly **not** claimed (`candidate_based_not_exhaustive_uniqueness`) | Disclose |
| Two `.jpg` paths that are WebP bytes | `paper_1227.jpg`, `paper_1272.jpg` retained | Decoder risk; not a freeze by itself |
| Committee 118/183 three-seed | One seed planned | Disclose; not a freeze-file issue |
| Committee 508 / 600 | `held_out_600_authorized: false` | Pass |

Garbage 5,253 (no TrashNet copies) − 40 = 5,213. Household 5,983 − 326 exact redundancies = 5,657 (already inside frozen EXP-008 list). TACO 3,670 − 18 quality exclusions = 3,652.

---

## 7. Comment 10 mapping fork (blocking for freeze)

Three successive maps exist. They are not the same experiment.

| Map | TACO | Household | Garbage | TrashNet val | Used by |
|---|---:|---:|---:|---|---|
| Historical prepared | 3,601 | 7,500 | 12,259 | 505 | Historical EXP-008 script |
| `comment10_corrected` (`prepare_comment10.py`) | 2,827 | 4,750 | 5,238 | **501** hash `b4b344db…` | Written under `data/comment10_corrected/`; **not** the proposed trainers; report status OPEN |
| Proposed chain (quality-excluded TACO + single-label Household + no-copy Garbage) | 3,652 | 5,657 | 5,213 after the 40 | **492** hash `4b82f0a6…` | EXP-005/007/008 proposed and the 16,538 JSON |

`comment10_corrected` excludes unlabeled litter, cigarettes, “other plastic”, drink cartons, and others from TACO. The 3,652 list does not. Adopting 2,827/4,750 after EXP-005/008 have already trained on 3,652/5,657 would invalidate those checkpoints and force the chain to be retrained.

Keeping 3,652/5,657/5,213 is consistent with the proposed chain and still requires appendix maps, exact counts, and a written biological justification (folder already absent). That is documentation plus author choice, not silent freeze.

---

## 8. Remaining blockers by severity

1. **Critical — Comment 10 mapping fork.** Freeze or train EXP-011 before this choice risks another full fine-tune cycle. **NO-GO** until the author picks a map.
2. **Critical — EXP-011 has no valid completed run.** Contaminated 16,578 interrupted epoch 3 is INVALID. **NO-GO** to resume or publish it.
3. **High — No versioned 16,538 CSV; live EXP-011 protocol still 16,578.** Freeze would be unsafe even after a mapping decision. **NO-GO** to freeze now.
4. **High — 600-image scoring and Table 19 RW column.** Comments 21, 24, 28, 19, 508. **NO-GO** until a separate evaluation authorization and a predefined protocol that does not use 600 for selection.
5. **High — Proposed chain not officially accepted.** Using 005/007/008 as thesis results without a grant mixes them with 501-image historical files. **NO-GO** to promote in this step.
6. **Medium — Single seed for 005–011; EXP-008 selected epoch 1; EXP-005 missing run envelope files.** Disclose or, if the committee requires three seeds for fine-tunes, retrain later. Not a reason to discard freeze EXP-001–004.
7. **Medium — Residual perceptual duplication** (held-out 45,851 pending; Household cross-class copies; non-exhaustive SIFT). Already accepted in writing for the 600; must stay disclosed.
8. **Low — Thesis-only comments** (1–8, 16, 20, 26–27, 30–34). Do not block training. Overlooking them does not force retraining.

---

## 9. What can be retained without retraining

- EXP-001–004 frozen-split three-seed records and the 25 November McNemar family on 492 images.
- Proposed EXP-005 weighted/unweighted, EXP-007, EXP-008, and the 492-only EXP-006/009/010 inferences **if and only if** the author accepts the 3,652/5,657/5,213 maps and an official-acceptance grant later. They do not need retraining merely because they are named proposed.
- Held-out integrity audit (qualified-closed).
- Contaminated EXP-011 artifacts as an invalid archive only.

## 10. What genuinely requires retraining

- **EXP-011:** yes. There is no clean completed run.
- **EXP-005/007/008:** yes **only if** `comment10_corrected` TACO 2,827 / Household 4,750 is adopted.
- **EXP-006/009/010:** re-inference, not training, if their parents change.
- **EXP-012:** only if the committee requires the LR/batch study on the 492-image split.
- **EXP-001–004 freeze:** no.

---

## 11. Recommended execution order (not implemented)

1. **Author mapping decision (Comment 10).** Keep 3,652/5,657/5,213, or adopt 2,827/4,750 (which implies retraining 005→007→008→011).
2. If maps are kept: write a versioned 16,538 CSV; retarget `src/exp011_proposed` away from 16,578; freeze preflight; **then** an explicit freeze grant; **then** EXP-011 training from `93d33179…`.
3. Official-acceptance grant for proposed EXP-005/007/008 (does not overwrite `experiments/EXP-005/` historical files).
4. Thesis documentation of comments 9, 10, 13, 14, 118, 130, 131 (tables, limitation wording).
5. **Separate** 600-image evaluation authorization under a protocol that forbids using 600 for checkpoint or TTA selection; then comments 21, 24, 28, 176 on v2, and the v1 policy for comments 19 and 28.
6. Hypothesis table (comment 32) after those scores exist.

---

## 12. Requirements before any 600-image evaluation

- Separate final-evaluation authorization (not this audit).
- Do not open 600 for training, EarlyStopping, checkpoint selection, seed picking, or TTA retention (comments 23, 35/508; protocol §5).
- Experiment-level lineage of whichever checkpoint is declared final (if EXP-011 is the final model, it must be a clean post-freeze run).
- Predefined metrics: accuracy, macro-F1, per-class, confusion, per-image probabilities.
- McNemar on paired 600 predictions for the comparisons the committee named (008 vs 011, 011 ± TTA, and others only if those models are scored).
- Distinguish 492 validation from 600 test.
- Disclose qualified held-out integrity limits (45,851 pending; not absolute independence).
- Optional 78-image v1 scoring is a policy choice (comments 19, 24, 28), not a training prerequisite.

---

## 13. Explicit GO / NO-GO / NEEDS VERIFICATION

| Item | Decision |
|---|---|
| This read-only audit | **GO** |
| Preserve held-out qualified close-out, 45,851 pending, closed gates | **GO** |
| EXP-001–004 frozen-split records as current 492 validation | **GO** |
| Use historical 501-image / 505-image cells as current | **NO-GO** |
| Official acceptance of proposed EXP-005/007/008 | **NEEDS VERIFICATION** (author grant + mapping choice) |
| Retrain EXP-005/007/008 solely because they are “proposed” | **NO-GO** (not required) |
| Retrain EXP-005/007/008 if `comment10_corrected` 2827/4750 is adopted | **GO** (would be required) |
| EXP-011 freeze now | **NO-GO** |
| EXP-011 training now | **NO-GO** |
| Resume contaminated EXP-011 | **NO-GO** |
| Comment 10 closed | **NO-GO** |
| 600-image scoring now | **NO-GO** |
| Edit Table 19 / historical results | **NO-GO** |
| Promote proposed checkpoints in this step | **NO-GO** |
| Next action (Comment 10 mapping decision) | **NEEDS VERIFICATION**; await author approval |

No experiment-related implementation was performed after this report.
