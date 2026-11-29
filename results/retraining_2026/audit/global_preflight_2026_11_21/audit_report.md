# Global preflight — EXP-001 through EXP-012

Status: **read-only. NO-GO for starting any training or inference.**

No dataset, manifest, checkpoint, prediction, or registry file was modified. No split was frozen. No model was trained or run. The 600-image set was not opened. The older statement in `audit/evidence_coverage_checklist.md` that training is GO is superseded. That file authorized runs on the 501-image manifest.

Provisional TrashNet files, checked and not frozen:

| File | Count | SHA-256 |
|---|---:|---|
| `manifests/trashnet_seed42_provisional_492/train.txt` | 2,016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| `manifests/trashnet_seed42_provisional_492/val.txt` | 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |

Every corrected trainer still requires the older validation file `manifests/trashnet_seed42_dedup/val.txt`, SHA-256 `b4b344db8ac6e2cc99199ac12754b8fe951ff8c2cf0d36e14e88bb567a022cb5`, 501 images. That pin is in `src/retraining/protocol.py` (`EXPECTED_VAL_N = 501`) and in the EXP-005, EXP-007, EXP-008, EXP-009, and EXP-010 protocol modules.

## Decision

**NO-GO** for training.

The photograph-level TrashNet screen can support a later freeze. It does not authorize a run. Launching the current code would reload the 501-image validation list, including the eight copied frames and the split that still contained `trash130.jpg` when those checkpoints were selected.

---

## 1. Dependency graph

Class order everywhere checked: cardboard, glass, metal, paper, plastic, trash.

Training-list hash `bc768a67…e549` is shared by the 501 split and the provisional 492 split. Validation is the part that changed. Historical runs below used the 501 validation hash unless noted.

| ID | Role | Data used for the saved run | Activity | Seeds | Parent SHA-256 | Class weight | Saved validation rows |
|---|---|---|---|---|---|---|---:|
| EXP-001 | CNN from scratch | TrashNet 2,016 / 501 | training | 42, 123, 456 | none | null | 501 |
| EXP-002 | MobileNetV2, ImageNet | same | training | 42, 123, 456 | none | null | 501 |
| EXP-003 | EfficientNetB0, no augmentation | same | training | 42, 123, 456 | none | null | 501 |
| EXP-004 | EfficientNetB0 with augmentation | same | training | 42, 123, 456 | none | null | 501 |
| EXP-005 historical directory | TACO fine-tune, 3,601 crops | 2,016 + 3,601, validated on 501 | training | 42 | EXP-004 `112501f2…aa2` | null | 501 |
| EXP-005-control | TrashNet-only control | 2,016, validated on 501 | training | 42 | same EXP-004 | null | 501 |
| EXP-005-corrected | Unweighted TACO arm, 2,827 crops | 2,016 + 2,827, validated on 501 | training | 42 | same EXP-004 | null | 501 |
| EXP-005-weighted | Weighted TACO arm and EXP-007 parent | same 2,827 | training | 42 | same EXP-004 | training labels only | 501 |
| EXP-006 | rembg versus original | validation 501 only | inference | parent seeds | EXP-004 and EXP-005-weighted | not applied | 501 + 501 |
| EXP-007-corrected | RealWaste fine-tune, textile removed, 3,587 images | 2,016 + 3,587 | training | 42 | EXP-005-weighted `2d1868f6…621e` | recomputed | 501 |
| EXP-008-corrected | Household Design A, 4,459 kept + 2,016 | 6,475 | training | 42 | EXP-007 `cfde3798…f087` | recomputed, trash weight 9.8106 | 501 |
| EXP-009 | five-view TTA | validation 501 | inference | — | EXP-008 `45be14d9…5e90` | not applied | 501 |
| EXP-010 | equal-weight ensemble of three softmax vectors | validation 501 | inference | — | EXP-005-weighted, EXP-007, EXP-008 | not applied | 501 |
| EXP-011 | Garbage v2 fine-tune | not started | training | — | would need a new EXP-008 | not set | none |
| EXP-012 | six learning-rate and batch-size runs | historical 505-image validation | study | not the corrected seeds | not a parent of EXP-001–011 | not the baseline design | no prediction table |

Checkpoint lineage that actually produced the later runs:

`EXP-004 seed 42 published.keras` `112501f2a549b2699e754a46677cee2fed67d304cbdd4da0a93e8ce71da32aa2`
→ `EXP-005-weighted best.keras` `2d1868f6db2ceca8cb53c35b94f58b1635499e733acb01e4059f274596ee621e`
→ `EXP-007-corrected best.keras` `cfde3798536c35626951da71d3fd5fb22b0de94a5e0fa74f2521f3239e39f087`
→ `EXP-008-corrected best.keras` `45be14d912d1f603b694990896a936ad01dddfc98c04b9e918a6b238e2675e90`
→ EXP-009, EXP-010, and the unstarted EXP-011.

`experiments/EXP-005/` is not that parent. Its registry entry is `historical_contaminated`, checkpoint `e9004155…9d10`, and `use_as_corrected_parent` is false. Number order is not the dependency order.

Shared training settings for the fine-tunes: Adam 1e-5, batch 32, maximum 15 epochs, patience 5, base frozen, all 49 EfficientNet batch-norm layers frozen, augmentation copied from EXP-004 and active only in training. Baselines use Adam 1e-3 and batch 32. EXP-001 has no batch-norm and a 10-epoch phase. EXP-002 unfreezes the last 30 layers and can update batch-norm in that tail. EXP-003 and EXP-004 unfreeze the last 30 layers and then force base batch-norm off. Operation determinism is off. A seed does not promise bit-identical GPU results.

All of these saved runs selected checkpoints on the 501-image validation list. They are historical once the split changes. They are not clean parents.

## 2. Datasets

| Dataset | What is verified | What is not |
|---|---|---|
| TrashNet | 2,016 / 501 manifests and the provisional 2,016 / 492 manifests. Six-class folders. Photograph-level screen of the 492 boundary. P038 stays in training. | The 492 list is not frozen. `cardboard110` is an undifferentiated field. Green-bottle object identity is unresolved and is not a P038 action. |
| TACO | `prepare_taco.py`, 4,784 annotations, 3,601 crops after the 48-pixel filter. Exact SHA-256 overlap with the 501 manifests: none. dHash ≤ 6 and correlation ≥ 0.90: none reported. Corrected EXP-005 used 2,827 crops. The full 3,601-crop run is the historical EXP-005 directory. | Distances above 6 were not all reviewed. Comment 10 REVIEW and EXCLUDE rows are not an approved map. License text was not in the preparation script. |
| RealWaste | Seven folders mapped by folder name. Corrected EXP-007 used 3,587 images, which is the prepared set without 318 Textile Trash images. Exact SHA-256 overlap with the 501 manifests: none. 247 perceptual candidates were rejected visually, 0 confirmed. | Miscellaneous Trash, 495 images, was not reviewed image by image. The candidate screen compared the 501 validation list, not a regenerated 492 list. |
| Household | Kaggle `alistairking`; the script says to check the Kaggle license. Prepared real-world half: 7,500, then a corrected disk set of 4,750. Design A kept 4,459 after 291 internal-duplicate exclusions. TrashNet training 2,016 plus 4,459 is the saved 6,475. Exact SHA-256 overlap with the 501 manifests: none. 353 internal duplicate groups, 386 redundant files, were identified. | Bags, foam, and paper cups were removed in the corrected folder even though Comment 10 still marks bags and foam as REVIEW. That disagreement is unresolved. Perceptual review was a candidate review against the 501 list. |
| Garbage v2 | Script names Kaggle `sumn2u`. `docs/notes.md` names `mostafaabla`. Local count used by the audit is 12,259. Exact duplicate record is tied to validation SHA `b4b344db…` and 501 images: 1,776 training copies, 438 validation copies, plus 11 same-source validation records. The older table’s 449 is 438 + 11, not a second measurement. | Not rebuilt on `4b82f0a6…`. `biological` → trash is unapproved. Perceptual copies beyond the exact hashes are not closed. `paper68.jpg`, `paper89.jpg`, and `trash130.jpg` are not in the exact validation-copy file. `metal11`, `metal141`, `metal394`, `paper53`, `paper306`, and `paper349` are. |

No external dataset is clean merely because file hashes differ. Because the 492 validation list is a subset of the 501 list, an exact copy of a remaining validation image would already have been a copy of a 501-image-list file. That does not extend to perceptual copies, and it does not make the old exclusion file the exclusion file for the new hash.

## 3. Downstream compatibility

EXP-005’s published comparison is three seed-42 arms: control, unweighted 2,827-crop, and weighted 2,827-crop. The weighted arm is the only parent. Changing the TACO map after a new EXP-005 would force that arm, EXP-007, and EXP-008 to be trained again. It would not force a new EXP-001 if EXP-001 remains TrashNet-only.

EXP-006 scores the original and a white rembg composite. It creates no checkpoint. Comment 24, the 600-image rembg evaluation, is open and was not run.

EXP-007 and EXP-008 recompute class weights from their own training labels. EXP-008’s trash count stays 110, so its trash weight is 9.8106 and about 18.7 times the plastic weight. The EXP-005 weighted-versus-unweighted result does not estimate that effect. Validation loss and F1 stay unweighted.

EXP-009 averages five views. On the 501 images it scored 443/501 against EXP-008’s 448/501. McNemar p was 0.332. EXP-010 averages the three parent softmax vectors with weight 1/3, no TTA, and scored 450/501 against 448/501, p 0.687. Both are validation results on the contaminated list. The registry note that says EXP-009 and EXP-010 were not started is stale; their result files exist.

EXP-011 `leakage_audit_complete` is false. The historical file `results/efficientnet_garbage/efficientnet_garbage.keras` is marked not a corrected parent. Starting EXP-011 from it, or from the current EXP-008 checkpoint, would repeat the lineage error.

EXP-012’s six runs report validation totals of 505 and have no `evaluation.json` or `val_predictions.csv`. They must not be used to choose the learning rate or batch size of a clean EXP-001. Doing so after EXP-001 has been trained would discard that training.

The baseline design does not have to change to satisfy a later fine-tune. The later fine-tune does have to wait for a new EXP-004 seed-42 checkpoint and for an approved class map.

## 4. Evidence the clean runs can already preserve

The baseline evidence audit covers config, manifest hashes, epoch history, selected checkpoint, per-image probabilities, confusion matrix, accuracy, macro-F1, environment, and failed status. McNemar’s exact test is implemented. Three-seed summaries can be computed for EXP-001 through EXP-004. GPU bit-identity is not claimed.

What those writers cannot do until the protocol pin changes: refuse the 501-image manifest and require the frozen 492-image hash. A run started now would preserve evidence of the wrong split.

Registry updates must append a new record. `registry.json` and `table19_readiness.md` stay historical. Table 19’s 501-image cells are not 492-image cells. The 600-image column is empty for every row, on purpose.

## 5. Committee comments

| Comment | Requirement | Experiments | Evidence | Missing | Status | Action | Depends on |
|---|---|---|---|---|---|---|---|
| 9, 25 | Stratified split and three-seed means | EXP-001–004 | Three seeds exist on the 501 list | Clean means on a frozen list | Blocking for publication | Retrain every published seed after the freeze | Freeze |
| 10 | Approved maps; biological not silently trash | EXP-005, 007, 008, 011 | Draft maps and corrected folders | Written approval | Blocking before those experiments | Approve or revise the map before the first fine-tune | Not EXP-001 |
| 12 | Duplicates across subsets | all | TrashNet photograph screen; exact external hashes; partial perceptual reviews | Perceptual coverage is not exhaustive; 492 exclusion file not regenerated | Blocking before each external training set | Rebuild the Garbage list after the freeze; keep partial perceptual limits disclosed | Freeze for EXP-011 |
| 13 | Hyperparameter table | EXP-001–012 | Configs exist | Table text | Documentation | Fill from configs after the design is frozen | None |
| 14 | Class weights stated, not slipped in | EXP-001–004 null; EXP-005 has both arms; EXP-007 and EXP-008 weighted only | Weights saved | A claim that later weights are the EXP-005 comparison | Blocking before interpreting EXP-007/008 | State the separate formulas | Not EXP-001 |
| 15 | EXP-012 | EXP-012 | Six historical 505-image runs | Corrected rerun, if required | Non-blocking if it does not retune baselines | Leave historical unless a new study is authorized | Must not precede and alter EXP-001 |
| 18 | CNN conditions and trash recall | EXP-001 | History and per-class metrics on 501 | Clean-split metrics | Blocking for the clean table | Comes from the EXP-001 rerun | Freeze |
| 19 | v1 versus v2 | — | 78-image set excluded | — | Documentation | Do not revive the 78-image column | None |
| 21, 24, 28, 35 | 600-image evaluation, once, after selection | EXP-005, 006, 007, 010, final table | Column deliberately empty | The evaluation itself | Blocking only for that final evaluation | One predeclared protocol after the model is chosen | Clean parents |
| 22 | McNemar where paired predictions exist | EXP-006, 008, 009, 010 | Exact p values on 501 | Clean-split repeats | Blocking for publication of those p values | Rescore after new parents | Those parents |
| 23 | TTA not chosen on the 600-image set | EXP-009 | Five views were prespecified; the 600-image set was not opened | — | Satisfied for that constraint | Keep the set closed | None |
| 29 | Curves | EXP-001–008 | `history.json` on the 501 runs | Clean curves | Blocking for the clean figure | From the reruns | Freeze |

## 6. GO / NO-GO matrix

| Experiment | Integrity risk | Ready for a future preflight? | Decision |
|---|---|---|---|
| EXP-001 | Code and evidence will load the 501-image list. Existing seeds were selected on copied validation frames. | After the freeze and a hash-pin change, yes. | **NO-GO** |
| EXP-002 | Same split pin. Batch-norm in the unfrozen tail differs from EXP-003/004. | Same gate as EXP-001. | **NO-GO** |
| EXP-003 | Same split pin. | Same gate. | **NO-GO** |
| EXP-004 | Same split pin. Seed 42 is the parent of every later clean checkpoint. | Same gate, and it must finish before any child. | **NO-GO** |
| EXP-005-control, corrected, weighted | Parent is a contaminated EXP-004. TACO map is unapproved. Perceptual TACO screen is partial. | After a new EXP-004 and an explicit map decision. | **NO-GO** |
| EXP-006 | Inference on the 501 list. Comment 24 remains open. | After replacement parents. | **NO-GO** |
| EXP-007 | Parent contaminated. Miscellaneous Trash is not image-reviewed. Screen target was the 501 list. | After EXP-005-weighted is replaced and the map is explicit. | **NO-GO** |
| EXP-008 | Parent contaminated. Trash weight 9.8106 is a different comparison from EXP-005. Bags and foam disagree between the audit and the corrected folder. | After EXP-007 and that weight/map decision. | **NO-GO** |
| EXP-009 | TTA on a contaminated parent. Accuracy fell on the 501 list. | Rescore only. | **NO-GO** |
| EXP-010 | Ensemble of three contaminated parents. | Rescore only. | **NO-GO** |
| EXP-011 | Leakage audit false. Exclusions hashed to the 501 list. Biological mapping unapproved. Historical Garbage checkpoint is not a parent. | Separate preflight after the chain and a rebuilt exclusion file. | **NO-GO** |
| EXP-012 | 505-image historical study. No per-image predictions. | Only if a new study is authorized. It is not a baseline tuner. | **NO-GO** |

### A. Resolve before any EXP-001 run

1. Freeze the 2,016/492 manifests by an explicit instruction. This audit does not freeze them.
2. Point the baseline protocol, preflight, and hash check at that frozen validation hash. Until that change, the current code trains and selects on 501 images.
3. Ignore the GO in `evidence_coverage_checklist.md`. It belongs to the 501-image plan.

Delaying the freeze and then training is not safe. The run would be selected on known copied frames, and every later parent would inherit it.

### B. Resolve before the named later experiment

| Issue | Before | Why it can wait | Cost of waiting too long |
|---|---|---|---|
| Comment 10 map, including biological, bags, foam, and cups | EXP-005 | EXP-001–004 do not load those images | A map change after EXP-005 retrains EXP-005, EXP-007, and EXP-008 |
| Rebuild Garbage exact exclusions on the frozen validation hash | EXP-011 | The 492 list is a subset of the screened 501 list, so this does not change EXP-001 | Training EXP-011 on the 501 exclusion file would use the wrong validation identity |
| RealWaste and Household perceptual limits, and Miscellaneous Trash | EXP-007 and EXP-008 | No confirmed cross-split copy was found in the reviewed candidates | A later confirmed copy removes training images and retrains from EXP-004 only if the TrashNet training list changes. It retrains from the affected fine-tune if only the external list changes |
| EXP-008 trash weight and the missing unweighted twin | EXP-008 | EXP-001–004 stay unweighted. EXP-005 already has both arms | Interpreting EXP-008 as the EXP-005 weight result would be a false comparison, not a reason to repeat EXP-001 |
| 600-image protocol | the single final evaluation | Selection must not see that set | Opening it early can force the whole chain to be discarded |

### C. Documentation only

- Fill the hyperparameter table from the saved configs.
- Keep the 78-image column out.
- Record that EXP-009 and EXP-010 did run on the 501 list, despite the stale registry sentence.
- Record that GPU determinism is off.
- Keep Table 19’s current cells labeled as 501-image historical validation.

## 7. Smallest safe sequence

1. Authorize the freeze, or state that it is still withheld. Do not train in that step.
2. After the freeze, authorize a code change that retargets the manifest hash, then run a non-training preflight.
3. Train EXP-001, EXP-002, EXP-003, and EXP-004 for seeds 42, 123, and 456 on the frozen lists. Keep them unweighted. Do not import EXP-012 settings.
4. Before any fine-tune, accept or revise the Comment 10 map in writing.
5. Train a new EXP-004 seed-42 child only after step 3: EXP-005-weighted, and the control and unweighted arms only if they remain in the published comparison. Then EXP-007, then EXP-008.
6. Rescore EXP-006, EXP-009, and EXP-010 from the new parents.
7. Rebuild the Garbage exclusion record on the frozen validation hash. Run a separate EXP-011 preflight. Do not start from the historical Garbage checkpoint.
8. Leave EXP-012 historical unless a new study is authorized.
9. Evaluate the 600-image set once, after the published model is chosen.

**Retraining impact of this audit:** none. It does not start the sequence.
