# Comment 14 resolution (Word ID 131)

Original reviewer text, seq 14, `w:id` 131, from `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx`:

> Jepni vlerat konkrete te class weights per secilin eksperiment. Propozimi premtonte analizen e 'ndikimit te dataset imbalance', por kjo mungon. Shtoni te pakten nje krahasim me dhe pa class weighting, ose diskutoni ndikimin bazuar ne metrikat per klase.

English: give the concrete class-weight values for each experiment; the proposal promised an analysis of dataset-imbalance impact and it is missing; add **at least one** comparison with and without class weighting, **or** discuss the impact using per-class metrics.

The 35-comment audit is not repeated. This note uses that extraction and the existing EXP-005 comparison.

---

**Current state.** EXP-001–004 freeze runs stored `class_weight` as unused/null. EXP-005-proposed trained both a weighted and an unweighted seed-42 arm on the same 5,668/492 membership. EXP-007 and EXP-008 proposed runs used weighting on training loss only. EXP-011 weights for 16,538 are computed in the unfrozen proposal and have not been applied.

**Relevant requirements.** Comment 14 as quoted. Protocol §3 class-weights: compute from training data only; save values; record enabled/disabled; do not silently change design to chase metrics.

**Risk assessment.** Requiring a second unweighted EXP-011 arm as if Comment 14 demanded it would add a full fine-tune without a committee mandate. Failing to **record** the six EXP-011 numbers if the weighted arm is used would leave clause 1 incomplete in the thesis table.

**Evidence.** `experiments/EXP-005-proposed-2026_11_26/{weighted,unweighted}/seed_42/`; `results/retraining_2026/audit/exp005_weighted_vs_unweighted_2026_11_26/comparison.json`; EXP-007/008 `class_weight.json`; proposed membership JSON.

**Decision.**

| Question | Decision |
|---|---|
| Does the existing EXP-005 weighted/unweighted comparison satisfy Comment 14’s comparison clause? | **GO** — yes. The comment asks for at least one with/without comparison **or** a per-class discussion. EXP-005 provides both. |
| Does EXP-011 actually require both weighted and unweighted training? | **NO-GO** as a mandate. Comment 14 does not say every later experiment must duplicate the ablation. Historical fine-tunes used weights; protocol forbids a silent design change. |
| Must anything else from Comment 14 be implemented *during* EXP-011 training? | Record and apply the six `N/(6 n_c)` values from the frozen 16,538 training labels only; save `class_weight.json`; keep validation unweighted. Thesis table of values can be written after the run. |

**Next action.** Keep EXP-011 as a single weighted seed-42 arm unless the author later authorizes an extra unweighted arm as an optional study. Do not train now.

**Retraining impact.** None. No EXP-011 unweighted arm is required for Comment 14.

---

## 1. Concrete values (thesis table source)

| Experiment | Weighting | cardboard | glass | metal | paper | plastic | trash |
|---|---|---:|---:|---:|---:|---:|---:|
| EXP-001–004 freeze | disabled (`null`) | — | — | — | — | — | — |
| EXP-005 unweighted | disabled | — | — | — | — | — | — |
| EXP-005 weighted | `N/(6 n_c)` on 5,668 | 1.5876750700280111 | 1.6690223792697292 | 1.1972961554710604 | 1.395371738060069 | 0.3927927927927928 | 1.4853249475890986 |
| EXP-007 weighted | `N/(6 n_c)` on 5,603 | 1.1911139455782314 | 1.1388211382113822 | 0.8360190987764846 | 0.9617233093031239 | 0.7150331801939765 | 1.543526170798898 |
| EXP-008 weighted | `N/(6 n_c)` on 11,325 | 1.8201542912246866 | 1.485051140833989 | 1.1181872037914693 | 1.143939393939394 | 0.3742811818362086 | 2.967767295597484 |
| EXP-011 proposed | computed, **not applied** | 1.3373766779880316 | 1.0540471637985978 | 1.242151119122728 | 1.1408664459161149 | 0.4453600473959175 | 2.655427103403982 |

Formula is always `N / (6 * n_c)` from training labels only. Validation is unweighted.

## 2. EXP-005 comparison (already executed)

Primary 492-image validation (`comparison.json`):

| Arm | Accuracy | Macro-F1 | Trash F1 | Plastic F1 |
|---|---:|---:|---:|---:|
| Unweighted | 0.8983739837398373 | 0.8952093242479283 | 0.8679245283018868 | 0.865979381443299 |
| Weighted | 0.9024390243902439 | 0.8963844906395663 | 0.8518518518518519 | 0.8864864864864865 |

McNemar on 492: both correct 440, unweighted-only 2, weighted-only 4, both wrong 46, discordant 6, exact two-sided p = 0.6875, not significant at 0.05. Flagged `exploratory` in the comparison file. Weighted overall accuracy is slightly higher; trash F1 is slightly lower. This is the imbalance discussion Comment 14 asked for. It must not be described as a confirmatory test on an independent set: the 492 images also selected the checkpoints.

Downstream arm remains precommitted **weighted**, so EXP-007/008/011 do not get a second look at the same 492 to pick the better ablation.

## 3. Other committee items that must be in the EXP-011 trainer, versus later

Reused from the 27 November 35-comment audit. Not a new census.

**Mandatory during EXP-011 training (once freeze and training are authorized):**

| Seq | Word ID | Requirement | Why during training |
|---|---|---|---|
| 13 | 130 | Save optimizer, loss, LR, epochs, BN frozen, EarlyStopping metric and val set | `run_config.json` / environment; cannot be invented later |
| 14 | 131 | Save the six weight values; record enabled | `class_weight.json` from frozen training labels |
| 29 | 458 | Training curves for progressive fine-tuning | `history.json` must exist after a clean run |
| Protocol §4 | — | Full evidence list (manifest hashes, predictions, six probabilities, confusion, status, lineage) | Trainer must write them |
| Protocol §2/§5 | — | No 600 in training, selection, or TTA search; disjoint 492 val; parent `93d33179…`; ignore contaminated `655af589…` | Guards in the trainer |

**Mandatory before training, not “during”:** freeze the 16,538 CSV; retarget protocol off 16,578; preflight; explicit freeze grant then explicit training grant.

**Mandatory after training (not during):** thesis hyperparameter table (Comment 13); thesis weight table (Comment 14); EXP-008/011 curve figures from saved history (Comment 29); McNemar versus parent if the statistical plan is approved (Comment 22); 600-image scoring (Comments 21/24/28/508) — still unauthorized.

**Optional, not required by the 35 comments for EXP-011 training:**

- A second unweighted EXP-011 arm.
- Three training seeds on EXP-011 (Comment 9(c) recommends ≥3 seeds for EXP-001–003; it does not mandate three seeds for fine-tunes).
- Switching to `comment10_corrected`.
- Oversampling / undersampling / TTA during training.
- Scoring the 78-image v1 set.

**Disclose, do not retrain to “fix”:** single seed on the proposed chain; EXP-008 selected epoch 1; EXP-005 missing original envelope files (now reconstructed and labeled); 492 used for both selection and reported accuracy (Comment 9(b)).
