# Final evaluation protocol (draft, 27 November 2026)

**Mode.** Planning and registry close-out only. The 600-image files were not opened, listed, scored, or used to select anything. `HELD_OUT_600_AUTHORIZED = False`. `EXECUTE_HELD_OUT_GLOB = False`. Table 19 was not edited. No experiment was retrained. EXP-012 was not started.

**Current state.** Clean EXP-011 is complete. Live checkpoint SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. Official EXP-005/007/008 chain is already accepted with disclosures. EXP-001–004 freeze three-seed records exist on the 492-image split. Held-out integrity is qualified-closed (133 `DIFFERENT_PHOTOGRAPHS`, 0 confirmed, 45,851 pending).

**Relevant requirements.** Protocol §§3–5. Committee comments 15, 18, 19, 21, 22, 23, 24, 25, 28, 35 (original Word text below). Comments 10, 13, 14, 29 already recorded for the trained chain.

**Risk assessment.** Scoring the 600 images before this protocol is approved, or using those scores to keep TTA, pick a seed, pick an ensemble, or choose a “final” model, would repeat the Comment 35 contradiction. Rerunning EXP-012 on 492 would start a new experiment without a committee mandate.

**Evidence.** Live checkpoint hashes verified 27 November 2026. Official chain `official_thesis_chain_492_2026_11_27.json`. Freeze registry key `frozen_split_exp001_004_2026_11_25`. EXP-006/009/010 492-only configs. EXP-012 `results/exp012_comment15/full_runs/`. Held-out acceptance `author_residual_uncertainty_acceptance_2026_11_27.md`. 35-comment extract `committee_comments_extracted.json`.

**Decision.** EXP-011 close-out **GO**. This evaluation protocol **GO as a draft awaiting author approval**. Held-out access **NO-GO**. EXP-012 492 rerun **NO-GO**. Retraining **NO-GO**. Table 19 edit **NO-GO**.

**Next action.** Stop. Await explicit approval of this protocol, then a separate held-out scoring grant.

**Retraining impact.** None from this document. EXP-012 does not need a 492 rerun to satisfy Comment 15.

---

## 1. EXP-011 close-out

| Field | Value |
|---|---|
| Scientific validity | Valid as official 492-image **validation** for the frozen 16,538-image Garbage v2 fine-tune. Not an independent test. |
| Path | `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras` |
| SHA-256 | `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2` |
| Parent | Official EXP-008 `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` |
| Membership | 16,538; CSV `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437` |
| Selected epoch | 1 of 6; EarlyStopping patience 5; first maximum `val_accuracy` |
| Validation | accuracy 0.8943089430894309; macro-F1 0.8895657138223894; n=492 |
| Seed | 42 only |
| Held-out accessed | false |
| Execution authorization | closed |

Contaminated 16,578-image run remains **INVALID_FOR_OFFICIAL_RESULTS**:

- Directory `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42_CONTAMINATED_INTERRUPTED_epoch3_2026_11_27/`
- Checkpoint SHA-256 `655af589cd76c89165184a8a01b44f30ffc46d8ad1409a505769af4990a2399c`
- CSV SHA-256 `d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce`

Do not resume it, load it as a parent, or copy its metrics into Table 19.

The `registry.json` `experiments` array EXP-011 object is the older 501-image layer (parent SHA `45be14d9…`). It is preserved. Official EXP-011 is recorded under `official_exp011_closeout_2026_11_27` and in `official_thesis_chain_492_2026_11_27.json`.

---

## 2. Dataset terminology conflict (unresolved for thesis text; locked for 600 scoring)

| Name in files | What it actually is | Role under this protocol |
|---|---|---|
| Frozen 492-image TrashNet split | `TRASHNET_SEED42_2016_492_PHOTOLEVEL_FREEZE_2026_11_21`, val SHA `4b82f0a6…` | Checkpoint selection and 492 validation reporting. **Not** the independent test. |
| Historical 501-image / 505-image validation | Older TrashNet lists, including EXP-012 `n_validation=505` | Historical only. **Not** scored here. **Not** mixed into 600 cells. |
| Real Test Dataset v1 / RW v1 / 78-image set | Historical 78-image real-world folder (`historical_78` / `old_real_test_dataset`) | Registry currently **excludes** it from the final thesis. Comments 18(c), 19 and 28 still ask for some v1 numbers. **Not opened in this protocol.** |
| Real Test Dataset v2 / RW v2 / Real World Dataset / “final test set” / 600-image set | Author-declared personally captured 600 images, 100 per class, under `data/real_test_dataset` | The **only** independent test set for current checkpoints, after a later scoring grant. |

Comment 19 assumed v2 may be easier because of internet images. The author’s 27 November 2026 written statement is that **all 600 photographs were personally captured**. That is author-declared provenance, not a detector result. The 600-image evaluation must not be described as an internet-sourced test.

This protocol scores **only the 600-image set** once authorized. Scoring v1 (78) is a **separate** author decision and a remaining blocker. It is not bundled into held-out 600 authorization.

---

## 3. Original committee wording that this protocol must satisfy

Quoted from `committee_comments_extracted.json` (Reviewer, 25 October 2026).

**Comment 18 (Word ID 145).** `(a) Rezultati 56.44% per CNN baseline eshte i ulet. Diskutoni nese modeli u testua ne kushte te drejta: a u perdor augmentation (shtimi artificial i te dhenave), class weights (pesha te ndryshme per klasat) dhe sa epoka zgjati trajnimi?(b) Ne Fig. 12, recall per klasen trash eshte 0. Shpjegoni pse modeli nuk arriti te identifikonte asnje moster te kesaj klase.(c) Ne versionin v1, CNN arriti vetem 11.54% saktesi, nen nivelin e rastesise prej 16.7% per 6 klasa. Hetoni dhe shpjegoni arsyen. A parashikon modeli gjithmone te njejten klase? A ka gabime ne preprocessing (perpunimin paraprak) te imazheve reale, si p.sh. mungesa e rescale (normalizimit te vlerave te pikselave)?(d) Shtoni grafiket e kurbave te trajnimit per CNN baseline, duke perfshire saktesine dhe humbjen (accuracy dhe loss) per trajnim dhe validim.`

Locked response: freeze EXP-001 three-seed 492 evidence already records no augmentation, `class_weight` null, 10 epochs, `/255` rescale, per-class metrics, and training curves. 600 scoring of all three freeze CNN checkpoints is required so the RW v2 cell is not the historical 56.44% note. v1 11.54% remains a thesis/v1 item, not a 600 item.

**Comment 19 (Word ID 149).** `Diference kritike e pashpjeguar: i njejti model EXP-003 arrin 39.74% ne v1 dhe 78.33% ne v2 (Tabela 19). ... Kerkohet: (a) analizoni dhe shpjegoni dallimet ndermjet v1 dhe v2 ... (b) raportoni modelin final (EXP-011 + TTA) edhe mbi v1, dhe shtojeni ne Tabelen 19 ... (c) diskutoni domain shift si interval ... jo si nje vlere e vetme.`

Locked response: historical 39.74% / 78.33% are **not** current freeze or EXP-011 numbers and must not be copied. 600 scoring of freeze EXP-003 (three seeds) and of EXP-011 and EXP-011+TTA is required. v1 scoring of EXP-011+TTA is **not** authorized here (terminology conflict in §2). Domain-shift wording waits until 600 (and any later v1) numbers exist.

**Comment 21 (Word ID 174).** `Modelet EXP-005 dhe EXP-007 jane te ruajtura, keshtu qe mund te vleresohen ne v2 pa ritrajnim. Vlereso dhe ploteson Tabelen 8 dhe 19, qe te shihet ndikimi i secilit dataset (TACO, RealWaste) ne te njejtin test.`

Locked response: score official weighted EXP-005 `0e12dcaa…` and official EXP-007 `e2bdff0b…` on the 600-image set. Do not retrain. Do not score the EXP-005 unweighted ablation on 600 (Comment 14 is already satisfied on 492).

**Comment 22 (Word ID 176).** `... Ndryshimet ndermjet modeleve ne te njejtin test duhen testuar me testin McNemar mbi parashikimet e çiftuara (p.sh. EXP-008 kundrejt EXP-011, EXP-011 me dhe pa TTA, EXP-003 kundrejt EXP-004). Raportoni p-vlerat dhe mos e quani permiresim ndryshimin qe nuk eshte statistikisht i rendesishem.`

Locked response: predefined 600 McNemar family in §7. Tiny gaps are not “improvements” unless that family rejects the null after Holm.

**Comment 23 (Word ID 178).** `(a) Nese TTA u mbajt sepse permiresoi rezultatin ne v2, atehere v2 eshte perdorur per te marre vendime dizajni.(b) Ne Tabelen 19, EXP-009 quhet 'EfficientNetB0 + TTA', por ne fakt eshte Household FT (EXP-008) + TTA; riemertojeni. (c) Ne v1 diferenca +5.13 pp jane vetem 4 imazhe nga 78; theksojeni.`

Locked response: TTA is precommitted from the existing five-view EXP-009 recipe. It is **not** kept or dropped using 600. On 492, EXP-009 accuracy 0.8841 is **below** EXP-008 0.8923, so current TTA was not retained because it helped validation. Table 19 must name EXP-009 as EXP-008+TTA, not as generic EfficientNetB0+TTA. v1 +5.13 pp is a v1-text item.

**Comment 24 (Word ID 180).** `EXP-006 dhe EXP-010 u vleresuan vetem ne v1 (78 imazhe): ... Nese modelet ekzistojne, vleresojini ne v2.`

Locked response: score EXP-006 rembg and EXP-010 ensemble (both locked variants) on 600. Historical v1 −2.56 / −3.85 pp are not current results.

**Comment 25 (Word ID 183).** `I njejti konfigurim (LR=1e-3, BS=32, baza e ngrire) jep 86.08% ne EXP-012 dhe 89.90% ne EXP-003. ... Kerkohet:(a) shpjegoni cili eshte ndryshimi konkret ... (b) ekzekutoni modelet kryesore (CNN, MobileNetV2, EfficientNetB0) me te pakten 3 seeds dhe raportoni mesataren ± devijimin standard;(c) perfundimi qe EfficientNetB0 > MobileNetV2 duhet formuluar me kujdes ...`

Locked response: (b) is already met by freeze EXP-001–003. 600 reporting for those three is mean ± sample SD across seeds, never a best-seed pick. (a) and (c) are thesis wording plus the EXP-012 limitation in §8. Do not rerun EXP-012 to manufacture a 492 number for that 3.8 pp historical comparison.

**Comment 28 (Word ID 272).** `Plotesoni kolonen RW v2 per te gjitha modelet (EXP-001, 002, 005, 006, 007, 010) dhe kolonen RW v1 per EXP-011.`

Locked response: RW v2 cells for EXP-001, 002, 005, 006, 007, 010 are in the required 600 set. EXP-003, 004, 008, 009, 011 and EXP-011+TTA are also required so Comment 22 pairs and a complete current Table 19 RW v2 column can be filled without mixing historical 600 percentages. RW v1 for EXP-011 is **not** opened here.

**Comment 35 (Word ID 508).** `Ky pretendim ('dataset i pavarur ... te ndara nga procesi i zhvillimit') bie ndesh me perdorimin e v2 per perzgjedhjen e modelit dhe TTA.`

Locked response: 600 is used once, after this protocol is approved, for reporting only. No model, seed, threshold, TTA recipe, rembg setting, or ensemble combination is chosen from 600. No training follows 600 evaluation.

---

## 4. Predefined checkpoint and seed policy

Selection is already finished on the 492-image validation split. Nothing below is chosen on 600.

| Experiment | Seeds scored on 600 | How the checkpoint was selected | 600 seed rule |
|---|---|---|---|
| EXP-001 | 42, 123, 456 | weights after epoch 10; no EarlyStopping | Report all three and mean ± sample SD (ddof=1). Do not pick a seed. |
| EXP-002 | 42, 123, 456 | `best.keras`, monitor `val_accuracy`, first strict maximum | Same. |
| EXP-003 | 42, 123, 456 | published higher of phase checkpoints on 492 | Same. |
| EXP-004 | 42, 123, 456 | published higher of phase checkpoints on 492; seed 42 is also the EXP-005 parent | Same. |
| EXP-005–011 | 42 only | official chain; EXP-005/008/011 selected epoch 1 | Disclose one seed. There is no second seed to pick. |

Forbidden: choosing the EXP-001–004 seed with the highest 600 accuracy as “the” reported model.

---

## 5. Predefined preprocessing, rembg, TTA and ensemble

These settings are copied from existing 492 configs. They are not tuned on 600.

**EXP-001.** Decode, bilinear resize 224, pixel `/255`. No EfficientNet preprocess. No rembg. No TTA.

**EXP-002.** MobileNetV2 `preprocess_input` (TensorFlow mode).

**EXP-003, EXP-004, EXP-005, EXP-007, EXP-008, EXP-011.** Decode, bilinear resize 224, Keras EfficientNet `preprocess_input` (stem rescale + ImageNet normalization). EXP-011 keeps the two Garbage v2 `.jpg` WebP exceptions already in `decoder.py` for training membership; those files are training files, not 600 files.

**EXP-006 rembg (inference only).** Parent EXP-005 weighted `0e12dcaa…`. `rembg` 2.0.59, `u2net` SHA-256 `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491`, alpha matting off, post-process mask off, background RGB (255,255,255), then the EXP-005 EfficientNet preprocess. Do not change the U2-Net model after seeing 600.

**EXP-009 / EXP-011+TTA.** Five views, equal arithmetic mean of softmax, crop-before-resize, bilinear 224:

1. original
2. horizontal_flip
3. center_crop_0.85
4. center_crop_0.70
5. horizontal_flip_of_center_crop_0.85

EXP-009 applies that recipe to EXP-008 `93d33179…`. EXP-011+TTA applies the **same** recipe to EXP-011 `cc5400fc…`. Neither recipe is accepted or rejected using 600.

**EXP-010 ensemble.** Members locked as EXP-005 + EXP-007 + EXP-008, equal model weights 1/3. Two named variants already in the 492 config, both reported, neither chosen on 600:

- `ensemble_original` (secondary)
- `ensemble_tta` (primary in the 492 config; five views as EXP-009)

Do **not** add EXP-011 into the ensemble. That would be a new design.

No new thresholds. Argmax of six class probabilities.

---

## 6. Experiments that require 600-image evaluation

Required (current official / freeze checkpoints only):

EXP-001 (3 seeds), EXP-002 (3), EXP-003 (3), EXP-004 (3), EXP-005 weighted, EXP-006, EXP-007, EXP-008, EXP-009, EXP-010 both variants, EXP-011, EXP-011+TTA.

Not scored on 600:

- EXP-005 unweighted ablation
- EXP-012 any configuration
- Contaminated EXP-011 `655af589…`
- Historical 501-image `experiments/EXP-00X/runs/seed_*` trees (non-freeze)
- Historical `experiments/EXP-008-corrected` parent `45be14d9…`
- The 78-image v1 set

Exact checkpoints are in `protocol.json` and in the matrix below.

---

## 7. Metrics, intervals and McNemar

For every 600 evaluation:

- Overall accuracy
- Macro precision, macro recall, macro F1 (unweighted mean of six classes)
- Per-class precision, recall, F1, support (support must be 100)
- 6×6 confusion matrix
- Per-image path, true class, predicted class, six probabilities
- Checkpoint SHA-256 and inference config hash
- `held_out_600_accessed: true` only inside that evaluation record after a later grant; live protocol flags stay false until that grant

**Confidence intervals (predefined).** For a single seed or single inference variant: 95% Wilson interval on overall accuracy (n=600) and on per-class recall (n=100). For EXP-001–004: primary reported interval is **mean ± sample SD** of the three seed accuracies and of the three seed macro-F1 values. Do not replace that with a Wilson interval on the luckiest seed.

**McNemar family on 600 (predefined, exact two-sided, Holm–Bonferroni α=0.05, one family):**

1. EXP-003 vs EXP-004, seed 42
2. EXP-003 vs EXP-004, seed 123
3. EXP-003 vs EXP-004, seed 456
4. EXP-008 vs EXP-011
5. EXP-011 vs EXP-011+TTA

Method matches `exp001_004_mcnemar_2026_11_25/`: discordant counts, exact binomial sum, SciPy `binomtest` as a check. Do not call a non-significant gap an improvement. 492 McNemar already on file stays exploratory relative to 600.

---

## 8. EXP-012 / Comment 15 — recommendation

**Comment 15 (Word ID 134), original.** `(a) Tregoni qarte se cili model u perdor ne eksperimentin EXP-012 (p.sh. EfficientNetB0, Faza 1) dhe sa epoka u perdoren.(b) Gjate testimit te learning rate ... u perdoren vlera te ndryshme te learning rate (1e-3 dhe 1e-4). ... testoni vlera te ndryshme te batch size duke perdorur te njejten vlere te learning rate (1e-3), ose testoni kombinime te ndryshme ... ne nje tabele me 3 × 3 kombinime.(c) ... analiza e numrit te epokave ... ose shpjegoni pse nuk u realizua, per shembull, nese u perdor EarlyStopping ...`

**What exists.** Six completed runs in `results/exp012_comment15/full_runs/`:

| Config | LR | BS | Best epoch | Stop | Correct/505 |
|---|---:|---:|---:|---|---:|
| lr1e-3_bs16 | 1e-3 | 16 | 8 | early stopping | 455 |
| lr1e-3_bs32 | 1e-3 | 32 | 6 | early stopping | 457 |
| lr1e-3_bs64 | 1e-3 | 64 | 15 | early stopping | 456 |
| lr1e-4_bs32 | 1e-4 | 32 | 12 | early stopping | 445 |
| lr1e-5_bs32 | 1e-5 | 32 | 15 | 15-epoch cap | 353 |
| lr1e-6_bs32 | 1e-6 | 32 | 15 | 15-epoch cap | 139 |

Model: EfficientNetB0, ImageNet, **backbone frozen**, no phase-2 unfreeze, no augmentation, Adam, seed 42, max 15 epochs, EarlyStopping patience 5 on `val_accuracy`, first strict maximum. Split: **2,022 / 505**, not 2,016 / 492. No `val_predictions.csv`. `selected_single_checkpoint` is null. EXP-012 is not a parent.

Comment 15(b) is already met by the **same-LR batch-size** arm (1e-3 × 16/32/64). The 3×3 grid is not filled. The comment allowed either. 15(c) is met by EarlyStopping plus `history.json` / `COMPLETE.json`. 15(a) is a thesis identification of this frozen-backbone phase-1 EfficientNetB0, not EXP-003.

**Recommendation: do not start a 492-image EXP-012 rerun.** Report the 505-image six-configuration study with these limitations: different split from the freeze; not comparable to freeze EXP-003 three-seed 90.58% ± 0.62%; not a 600 model; 3×3 incomplete by choice of the permitted alternative. Comment 25’s three-seed architecture request is already satisfied by freeze EXP-001–003.

Decision: **NO-GO** to retrain EXP-012. **NO-GO** to score EXP-012 on 600.

---

## 9. Predefined final-model policy (independent of 600)

Locked before any held-out access:

1. The official **trained** final model is EXP-011 seed 42, SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`, selected on 492 `val_accuracy`.
2. EXP-011+TTA is a **named inference variant** using the EXP-009 five-view recipe. It is reported. It is not accepted or rejected using 600.
3. EXP-009 remains EXP-008+TTA, not “EfficientNetB0+TTA”.
4. After 600 scores exist, the trained checkpoint does not change. TTA is not dropped. Ensemble members do not change. No further training or fine-tuning is allowed.

Historical thesis language that “the final model is EXP-011+TTA because it helped on v2” is incompatible with Comment 35 and is not reused.

---

## 10. Safeguards

- 600 is used only for final evaluation after a later grant.
- No selection of model, seed, threshold, TTA, rembg, or ensemble from 600.
- No training or fine-tuning after 600 evaluation.
- Qualified held-out close-out and 45,851 pending rows stay disclosed; detector files are not overwritten.
- This protocol is frozen as a draft until the author approves it. Approval of this document is **not** held-out access.
- `HELD_OUT_600_AUTHORIZED` and `EXECUTE_HELD_OUT_GLOB` remain False.
- Historical 501/505/78 percentages are not copied into current 600 cells.

---

## 11. Experiment-by-experiment 600 matrix

| Exp | 600 required? | Checkpoint | SHA-256 | Extra inference | 492 val (not test) | 600 cell after grant |
|---|---|---|---|---|---|---|
| 001 | Yes, 3 seeds | `experiments/EXP-001/runs/seed_{42,123,456}_freeze_2026_11_21/model.keras` | `18b9b0a0…` / `568d865e…` / `62972eff…` | none | 54.67% ± 0.35 | mean ± SD + Wilson per seed |
| 002 | Yes, 3 seeds | `…/seed_*_freeze_2026_11_21/best.keras` | `0110b661…` / `d843524d…` / `346253a3…` | none | 86.59% ± 0.20 | mean ± SD + Wilson per seed |
| 003 | Yes, 3 seeds | `…/published.keras` | `94336e6f…` / `f88bf107…` / `a47f8e63…` | none | 90.58% ± 0.62 | mean ± SD; McNemar vs 004 |
| 004 | Yes, 3 seeds | `…/published.keras` | `1520ad90…` / `79a63b8f…` / `8a9e7390…` | none | 90.72% ± 0.12 | mean ± SD; McNemar vs 003 |
| 005 | Yes, weighted only | `experiments/EXP-005-proposed-2026_11_26/weighted/seed_42/best.keras` | `0e12dcaa42d55ade0314a332703c69a0a03118388ee9c5c5ba74bbca20ae3534` | none | 0.9024 | Wilson; Comment 21 |
| 005-unweighted | No | `…/unweighted/…/53805cd7…` | ablation only | — | 0.8984 | leave as 492 ablation |
| 006 | Yes | same parent as EXP-005 weighted | rembg u2net as §5 | rembg | 492 rembg record | Comment 24 |
| 007 | Yes | `experiments/EXP-007-proposed-2026_11_26/weighted/seed_42/best.keras` | `e2bdff0b8cfce21423c9be0522d8c62e2a3fcc70d29f74a85ddfe442ebbd8513` | none | 0.9045 | Comment 21 |
| 008 | Yes | `experiments/EXP-008-proposed-2026_11_26/weighted/seed_42/best.keras` | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` | none | 0.8923 | McNemar vs 011 |
| 009 | Yes | same file as EXP-008 | five-view TTA | TTA | 0.8841 | named EXP-008+TTA |
| 010 | Yes | members 005+007+008 | equal 1/3; original + TTA variants | ensemble | 492 ensemble record | Comment 24; no 600 pick |
| 011 | Yes | `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras` | `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2` | none | 0.8943 | official trained final model |
| 011+TTA | Yes | same file as EXP-011 | five-view TTA | TTA | not yet inferred | report; do not select |
| 012 | No | six 505-image configs | see §8 | — | 505 historical | not a 600 row |
| 011 contaminated | No | interrupted epoch 3 | `655af589…` | — | invalid | never |

Full SHA-256 values for EXP-001–004 freeze seeds are in `protocol.json`.

---

## 12. Remaining blockers

1. **Author approval of this protocol.** Not yet given.
2. **Separate held-out scoring grant.** Flags remain False. Approval of this document is not that grant.
3. **Implementation of a 600 scorer that can only load the locked list above.** Not built in this step.
4. **v1 / 78-image policy.** Comments 18(c), 19(b) and 28 ask for v1 numbers; the registry excludes v1 from the final thesis. Unresolved. Do not open v1 under a 600 grant.
5. **Thesis Table 19 / Tables 8 and 10 wording.** Fill only after 600 scores exist. Do not edit the Word file now.
6. **Qualified independence disclosure.** 45,851 pending pairs; not exhaustive photograph-level independence.
7. **Single-seed fine-tunes (005–011) and shared 492 selection set.** Disclose; do not invent extra seeds.
8. **Comment 15 3×3 incompleteness.** Disclose; do not rerun EXP-012.
9. **No further training after 600.** Must remain true after any later grant.

This step does not remove blockers 1–4. It records them.
